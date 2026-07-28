"""Small task-quality evaluation of the adapted model (archetype 2.3).

The sweep's validation loss says the adapted models fit held-out data better;
this script checks that the *behaviour* changed in the way SFT is supposed to
change it.  It compares three models on the same held-out OASST1 validation
threads, with identical prompting and greedy decoding:

  * base : Qwen2.5-0.5B exactly as released (no adaptation)
  * lora : base + the rank-8 adapter trained by src/train.py (A_lora_r8_s512)
  * full : the fully fine-tuned checkpoint (A_full_s512/full_ckpt)

Evidence reported (all measured, no LLM judge):
  1. Masked validation loss / perplexity on the identical assistant-only
     val set the training harness uses.
  2. Greedy generations on N held-out prompts with fixed decoding settings,
     plus simple automatic statistics:
       - eos_rate: fraction of responses that emit an end-of-turn token within
         the token budget.  A raw pretrained LM does not know the chat format
         and tends to run on; learning to stop is the canonical SFT behaviour.
       - mean/median response length (tokens);
       - distinct-2: unique word-bigram ratio (repetition/degeneracy check).
  3. Side-by-side sample transcripts for qualitative inspection.

Outputs:
  results/quality/quality_eval.json   -- all metrics
  results/quality/generations.md      -- stats table + sample transcripts

Run (after the headline runs; see README section 4e):
  python src/eval_quality.py
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import data_utils  # noqa: E402

QUALITY_DIR = os.path.join(common.RESULTS_DIR, "quality")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_dir", default=os.path.join(
        common.RUNS_DIR, "A_lora_r8_s512"))
    ap.add_argument("--full_ckpt", default=os.path.join(
        common.RUNS_DIR, "A_full_s512", "full_ckpt"))
    ap.add_argument("--n_prompts", type=int, default=24)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--max_prompt_tokens", type=int, default=512)
    ap.add_argument("--val_batches", type=int, default=200)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--n_show", type=int, default=8,
                    help="transcripts included in generations.md")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


@torch.no_grad()
def masked_val_loss(model, loader, n_batches):
    """Token-weighted mean loss over assistant-masked val batches
    (same definition as the training harness)."""
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        batch = {k: v.cuda() for k, v in batch.items()}
        out = model(**batch)
        n = int((batch["labels"] != -100).sum().item())
        tot_loss += out.loss.item() * n
        tot_tok += n
    return tot_loss / max(1, tot_tok)


def pick_prompts(tok, n_prompts, max_prompt_tokens):
    """First N val threads whose templated prompt fits the budget.

    The prompt context is every turn up to (excluding) the final assistant
    reply; the held-out human reply is kept as a reference."""
    prompts = []
    with open(common.VAL_JSONL) as f:
        for line in f:
            ex = json.loads(line)
            msgs = ex["messages"]
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            ctx = msgs[:-1]
            ids = tok.apply_chat_template(ctx, tokenize=True,
                                          return_dict=False,
                                          add_generation_prompt=True)
            if len(ids) > max_prompt_tokens:
                continue
            prompts.append({"context": ctx, "reference": msgs[-1]["content"],
                            "prompt_ids": ids})
            if len(prompts) >= n_prompts:
                break
    return prompts


@torch.no_grad()
def generate_all(model, tok, prompts, max_new_tokens, eos_ids):
    """Greedy generations + automatic stats for one model."""
    model.eval()
    outs, gen_lens, stopped = [], [], []
    bigrams_unique, bigrams_total = 0, 0
    for p in prompts:
        ids = torch.tensor([p["prompt_ids"]], dtype=torch.long).cuda()
        attn = torch.ones_like(ids)
        gen = model.generate(
            input_ids=ids, attention_mask=attn, do_sample=False,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
            pad_token_id=tok.pad_token_id)
        new = gen[0, ids.shape[1]:]
        hit_eos = bool(len(new) and int(new[-1]) in eos_ids)
        new_list = [t for t in new.tolist() if t not in eos_ids]
        text = tok.decode(new_list, skip_special_tokens=True).strip()
        words = text.split()
        bg = list(zip(words, words[1:]))
        bigrams_unique += len(set(bg))
        bigrams_total += max(1, len(bg))
        gen_lens.append(len(new_list))
        stopped.append(hit_eos)
        outs.append(text)
    gl = sorted(gen_lens)
    stats = {
        "eos_rate": round(sum(stopped) / len(stopped), 3),
        "mean_gen_tokens": round(sum(gen_lens) / len(gen_lens), 1),
        "median_gen_tokens": gl[len(gl) // 2],
        "distinct2": round(bigrams_unique / max(1, bigrams_total), 3),
    }
    return outs, stats


def main():
    args = parse_args()
    common.set_seed(args.seed)
    os.makedirs(QUALITY_DIR, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(common.MODEL_PATH)
    tok.padding_side = "left"
    # <|im_end|> ends a chat turn; <|endoftext|> is the base model's EOS.
    # Both count as "the model chose to stop" for every model, so the
    # comparison does not favour the chat-tuned ones.
    eos_ids = sorted({tok.convert_tokens_to_ids("<|im_end|>"),
                      tok.eos_token_id})

    val_rows = data_utils.load_or_build(
        tok, common.VAL_JSONL, os.path.join(common.DATA_DIR, "tok_val.pt"))
    coll = data_utils.Collator(tok.pad_token_id, args.seq_len)
    from torch.utils.data import DataLoader
    val_loader = DataLoader(val_rows, batch_size=args.batch_size,
                            shuffle=False, collate_fn=coll)
    prompts = pick_prompts(tok, args.n_prompts, args.max_prompt_tokens)
    print(f"evaluating on {len(prompts)} held-out prompts, "
          f"{len(val_rows)} val threads")

    results = {"n_prompts": len(prompts),
               "decoding": {"strategy": "greedy",
                            "max_new_tokens": args.max_new_tokens,
                            "eos_token_ids": eos_ids},
               "models": {}}
    transcripts = {}

    def run_model(name, model, source):
        model.cuda()
        vl = masked_val_loss(model, val_loader, args.val_batches)
        outs, stats = generate_all(model, tok, prompts,
                                   args.max_new_tokens, eos_ids)
        results["models"][name] = {
            "source": source,
            "val_loss": round(vl, 5),
            "val_ppl": round(math.exp(vl), 3),
            **stats,
        }
        transcripts[name] = outs
        print(f"[{name}] val_loss={vl:.4f} " +
              " ".join(f"{k}={v}" for k, v in stats.items()))

    # base, then wrap the same weights with the adapter, then full (fresh).
    model = AutoModelForCausalLM.from_pretrained(
        common.MODEL_PATH, torch_dtype=torch.bfloat16)
    model.config.use_cache = True
    run_model("base", model, common.MODEL_PATH)

    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter_dir)
    run_model("lora_r8", model, args.adapter_dir)
    del model
    torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(
        args.full_ckpt, torch_dtype=torch.bfloat16)
    model.config.use_cache = True
    run_model("full_ft", model, args.full_ckpt)
    del model
    torch.cuda.empty_cache()

    with open(os.path.join(QUALITY_DIR, "quality_eval.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ---- generations.md: stats table + the first n_show transcripts ----
    names = ["base", "lora_r8", "full_ft"]
    lines = ["# Task-quality evaluation: base vs LoRA r=8 vs full FT\n",
             f"Greedy decoding, max {args.max_new_tokens} new tokens, "
             f"{len(prompts)} held-out OASST1 validation prompts. "
             "Metrics from `quality_eval.json`:\n",
             "| model | val loss | val ppl | eos rate | mean gen tokens | distinct-2 |",
             "|---|---|---|---|---|---|"]
    for n in names:
        m = results["models"][n]
        lines.append(f"| {n} | {m['val_loss']} | {m['val_ppl']} | "
                     f"{m['eos_rate']} | {m['mean_gen_tokens']} | "
                     f"{m['distinct2']} |")
    lines.append("\n---\n")
    for i in range(min(args.n_show, len(prompts))):
        p = prompts[i]
        user_last = p["context"][-1]["content"]
        lines.append(f"## Sample {i + 1}\n")
        lines.append(f"**Prompt (last user turn):** {user_last[:500]}\n")
        for n in names:
            t = transcripts[n][i]
            shown = t[:700] + (" *[...truncated]*" if len(t) > 700 else "")
            lines.append(f"**{n}:** {shown}\n")
        lines.append(f"**Reference (held-out human reply):** "
                     f"{p['reference'][:500]}\n")
    with open(os.path.join(QUALITY_DIR, "generations.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(QUALITY_DIR, "quality_eval.json"))
    print("wrote", os.path.join(QUALITY_DIR, "generations.md"))


if __name__ == "__main__":
    main()
