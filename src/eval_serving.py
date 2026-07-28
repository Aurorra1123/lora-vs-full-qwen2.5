"""Serving-side measurement: does LoRA cost anything at inference time?

The LoRA paper's deployment claim is that the adapter can be merged into the
base weights (W0 + BA), giving *zero* added inference latency.  The archetype
names serving as an optional extension, so we measure it:

  * base          : Qwen2.5-0.5B as released
  * lora_unmerged : base + rank-8 adapter kept as separate BA matmuls
                    (how PEFT serves it by default)
  * lora_merged   : adapter folded into W0 via merge_and_unload()

For each we measure single-stream greedy decode latency (ms/token) on the same
16 prompts -- CUDA-event timed, 3 warm-up generations excluded, then median and
p95 over per-token times -- plus peak allocated memory during decode.

This tests a falsifiable prediction: unmerged LoRA pays a per-token tax for
the extra adapter matmuls; merged LoRA must be indistinguishable from base.

Output: results/quality/serving_latency.json

Run:  python src/eval_serving.py    (after the A_lora_r8_s512 run exists)
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

QUALITY_DIR = os.path.join(common.RESULTS_DIR, "quality")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_dir", default=os.path.join(
        common.RUNS_DIR, "A_lora_r8_s512"))
    ap.add_argument("--n_prompts", type=int, default=16)
    ap.add_argument("--gen_tokens", type=int, default=128,
                    help="fixed decode length per prompt (no early stop), so "
                         "every model does identical work")
    ap.add_argument("--warmup_gens", type=int, default=3)
    ap.add_argument("--max_prompt_tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def pick_prompts(tok, n, max_prompt_tokens):
    prompts = []
    with open(common.VAL_JSONL) as f:
        for line in f:
            ex = json.loads(line)
            msgs = ex["messages"]
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            ids = tok.apply_chat_template(msgs[:-1], tokenize=True,
                                          return_dict=False,
                                          add_generation_prompt=True)
            if len(ids) > max_prompt_tokens:
                continue
            prompts.append(ids)
            if len(prompts) >= n:
                break
    return prompts


@torch.no_grad()
def bench(model, prompts, gen_tokens, warmup_gens):
    """Median/p95 per-token decode latency + peak memory, CUDA-event timed.

    We decode token by token with the KV cache (the serving-relevant path)
    and time each forward; the first `warmup_gens` prompts are excluded.
    """
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    per_tok_ms = []
    for pi, ids in enumerate(prompts):
        inp = torch.tensor([ids], dtype=torch.long).cuda()
        out = model(input_ids=inp, use_cache=True)
        past = out.past_key_values
        tok_id = out.logits[:, -1:].argmax(-1)
        for _ in range(gen_tokens):
            torch.cuda.synchronize()
            start.record()
            out = model(input_ids=tok_id, past_key_values=past,
                        use_cache=True)
            end.record()
            torch.cuda.synchronize()
            past = out.past_key_values
            tok_id = out.logits[:, -1:].argmax(-1)
            if pi >= warmup_gens:
                per_tok_ms.append(start.elapsed_time(end))
    per_tok_ms.sort()
    m = len(per_tok_ms)
    return {
        "median_ms_per_token": round(per_tok_ms[m // 2], 3),
        "p95_ms_per_token": round(per_tok_ms[int(0.95 * m)], 3),
        "timed_tokens": m,
        "peak_mem_alloc_gb": round(
            torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
    }


def main():
    args = parse_args()
    common.set_seed(args.seed)
    os.makedirs(QUALITY_DIR, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(common.MODEL_PATH)
    prompts = pick_prompts(tok, args.n_prompts, args.max_prompt_tokens)
    print(f"benchmarking single-stream decode on {len(prompts)} prompts x "
          f"{args.gen_tokens} tokens (first {args.warmup_gens} prompts = warm-up)")

    res = {"config": vars(args),
           "gpu": torch.cuda.get_device_name(0),
           "note": ("single-stream greedy decode with KV cache; absolute ms "
                    "is A800-specific, the base/unmerged/merged *relative* "
                    "comparison is the result"),
           "models": {}}

    def run(name, model):
        model.config.use_cache = True
        model.cuda()
        res["models"][name] = bench(model, prompts, args.gen_tokens,
                                    args.warmup_gens)
        print(f"[{name}] {res['models'][name]}")

    base = AutoModelForCausalLM.from_pretrained(
        common.MODEL_PATH, torch_dtype=torch.bfloat16)
    run("base", base)

    peft_model = PeftModel.from_pretrained(base, args.adapter_dir)
    run("lora_unmerged", peft_model)

    merged = peft_model.merge_and_unload()   # W0 + BA folded in place
    run("lora_merged", merged)

    b = res["models"]["base"]["median_ms_per_token"]
    for name in ("lora_unmerged", "lora_merged"):
        res["models"][name]["overhead_vs_base_pct"] = round(
            100 * (res["models"][name]["median_ms_per_token"] / b - 1), 1)

    path = os.path.join(QUALITY_DIR, "serving_latency.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
