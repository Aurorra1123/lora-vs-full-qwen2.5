"""Build an assistant-style SFT dataset from OpenAssistant OASST1.

OASST1 is a forest of message trees.  Each row is one message with a
`parent_id`; assistant replies to the same parent are ranked (rank 0 = best,
as judged by human reviewers).  We reconstruct conversation threads and keep
the best-ranked assistant turns, filtered to high-quality English messages.

Output: data/train.jsonl and data/val.jsonl, one JSON object per line:
    {"messages": [{"role": "user"/"assistant", "content": "..."}, ...]}
ending on an assistant turn.  The training loop applies Qwen's chat template
and masks the loss to assistant tokens only.

Run:  python src/prepare_data.py
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def load_split(path):
    df = pd.read_parquet(path)
    # Quality/English filter.  review_result==True marks messages that passed
    # human review; deleted messages are dropped.
    df = df[(df["lang"] == "en") & (df["deleted"] == False)]  # noqa: E712
    df = df[df["review_result"] == True]  # noqa: E712
    return df


def build_threads(df, max_turns=6):
    """Reconstruct root->assistant conversation threads.

    For each assistant message we walk up the parent chain to the root and
    emit the path as a chat.  To favour quality and avoid near-duplicate
    prefixes, we keep assistant turns that are the best-ranked reply to their
    parent (rank == 0) or that are unranked.
    """
    by_id = {r["message_id"]: r for _, r in df.iterrows()}
    threads = []
    for _, row in df.iterrows():
        if row["role"] != "assistant":
            continue
        rank = row["rank"]
        if not (pd.isna(rank) or rank == 0.0):
            continue  # keep only the top reply among siblings
        # Walk up to the root.
        chain = []
        cur = row
        ok = True
        while cur is not None:
            chain.append(cur)
            pid = cur["parent_id"]
            if pid is None or (isinstance(pid, float) and pd.isna(pid)):
                break
            if pid not in by_id:
                ok = False
                break
            cur = by_id[pid]
        if not ok:
            continue
        chain = list(reversed(chain))
        if len(chain) < 2:
            continue  # need at least a user prompt + assistant reply
        if len(chain) > max_turns:
            chain = chain[-max_turns:]
        if chain[0]["role"] != "prompter":
            continue  # a well-formed thread starts with a human prompt
        messages = []
        for m in chain:
            role = "user" if m["role"] == "prompter" else "assistant"
            text = (m["text"] or "").strip()
            if not text:
                messages = []
                break
            messages.append({"role": role, "content": text})
        if len(messages) >= 2 and messages[-1]["role"] == "assistant":
            threads.append({"messages": messages})
    return threads


def dedup(threads):
    seen, out = set(), []
    for t in threads:
        key = json.dumps(t["messages"], ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out


def token_len_stats(threads, sample=2000):
    """Report templated token-length distribution to justify seq_len choices."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.MODEL_PATH)
    lens = []
    for t in threads[:sample]:
        ids = tok.apply_chat_template(t["messages"], tokenize=True,
                                      return_dict=False,
                                      add_generation_prompt=False)
        lens.append(len(ids))
    lens.sort()
    n = len(lens)
    def pct(p):
        return lens[min(n - 1, int(p * n))]
    return {
        "n_sampled": n, "min": lens[0], "p50": pct(0.50), "p90": pct(0.90),
        "p95": pct(0.95), "p99": pct(0.99), "max": lens[-1],
        "frac_le_512": sum(l <= 512 for l in lens) / n,
        "frac_le_1024": sum(l <= 1024 for l in lens) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_train", type=int, default=10000,
                    help="cap #train examples for a fast, rerunnable slice")
    ap.add_argument("--max_val", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    common.set_seed(args.seed)

    print("Loading OASST1 parquet from", common.OASST1_DIR)
    train_df = load_split(os.path.join(common.OASST1_DIR, "train.parquet"))
    val_df = load_split(os.path.join(common.OASST1_DIR, "validation.parquet"))
    print(f"  filtered english/quality messages: train={len(train_df)} val={len(val_df)}")

    train_threads = dedup(build_threads(train_df))
    val_threads = dedup(build_threads(val_df))
    print(f"  reconstructed threads: train={len(train_threads)} val={len(val_threads)}")

    import random
    random.Random(args.seed).shuffle(train_threads)
    random.Random(args.seed + 1).shuffle(val_threads)
    train_threads = train_threads[: args.max_train]
    val_threads = val_threads[: args.max_val]

    with open(common.TRAIN_JSONL, "w") as f:
        for t in train_threads:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(common.VAL_JSONL, "w") as f:
        for t in val_threads:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"  wrote {len(train_threads)} -> {common.TRAIN_JSONL}")
    print(f"  wrote {len(val_threads)} -> {common.VAL_JSONL}")

    stats = token_len_stats(train_threads)
    print("  templated token-length stats (train sample):")
    for k, v in stats.items():
        print(f"    {k}: {v}")
    with open(os.path.join(common.DATA_DIR, "data_stats.json"), "w") as f:
        json.dump({"n_train": len(train_threads), "n_val": len(val_threads),
                   "token_len_stats": stats}, f, indent=2)


if __name__ == "__main__":
    main()
