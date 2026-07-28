"""Analytical training-memory and storage budget for Qwen2.5-0.5B.

This is the L3/L5 back-of-envelope the handout asks for: what does each byte of
GPU memory go to, for full fine-tuning vs LoRA, and how big is what we store?
It complements the *measured* numbers in the sweep and lets us state the full
fine-tune optimizer-state budget even for regimes we deliberately do not run.

We report two full-FT memory regimes:
  * "pure-bf16"  : bf16 weights + bf16 grads + AdamW bf16 moments (~8 B/param)
                   -- matches how our measured runs are configured.
  * "fp32-master": bf16 weights + bf16 grads + fp32 master weight + fp32 m,v
                   (16 B/param) -- the standard mixed-precision recipe and the
                   figure the ZeRO paper [12] uses.  Our *measured* LoRA saving
                   is therefore a conservative lower bound vs this recipe.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

# Qwen2.5-0.5B (from config.json): 24 layers, hidden 896, GQA 14 heads / 2 KV.
N_PARAMS = 494_032_768        # base-model params (tied embedding counted once)
                              # = trainable params for FULL fine-tune (measured)
LORA_TRAINABLE = {4: 2_199_552, 8: 4_399_104, 16: 8_798_208, 32: 17_596_416}


def wrapped_total(rank):
    """Param count of the PEFT-wrapped model (base + adapters), the
    denominator train.py uses for trainable_pct."""
    return N_PARAMS + LORA_TRAINABLE[rank]


def full_ft_budget(n=N_PARAMS):
    """Bytes of *persistent* state (weights+grads+optimizer), two regimes."""
    pure_bf16 = n * (2 + 2 + 4)      # w(bf16)+grad(bf16)+AdamW(m,v as fp32? no)
    # AdamW default keeps m,v in the param dtype -> bf16 here => 2+2 for moments
    pure_bf16 = n * (2 + 2 + 2 + 2)  # w + grad + m + v, all bf16  = 8 B/param
    fp32_master = n * (2 + 2 + 4 + 4 + 4)  # w_bf16+grad_bf16+w32+m32+v32 = 16 B
    return {"pure_bf16_bytes": pure_bf16, "fp32_master_bytes": fp32_master}


def lora_budget(rank, n_base=N_PARAMS):
    """LoRA: base frozen (weights only, no grad/opt), adapters trained."""
    tr = LORA_TRAINABLE[rank]
    base_frozen = n_base * 2                 # bf16 weights, no grad/opt
    adapter_state = tr * (2 + 2 + 2 + 2)     # w+grad+m+v (bf16) for adapters
    return {"base_frozen_bytes": base_frozen,
            "adapter_state_bytes": adapter_state,
            "trainable_params": tr}


def main():
    out = {"model": "Qwen2.5-0.5B", "n_base_params": N_PARAMS,
           "n_trainable_full": N_PARAMS}
    full = full_ft_budget()
    out["full_ft"] = {
        "pure_bf16_gb": round(full["pure_bf16_bytes"] / 1024 ** 3, 3),
        "fp32_master_gb": round(full["fp32_master_bytes"] / 1024 ** 3, 3),
        "note": "persistent weights+grad+optimizer only; add activations at run time",
    }
    out["lora"] = {}
    for r in sorted(LORA_TRAINABLE):
        lb = lora_budget(r)
        persistent = lb["base_frozen_bytes"] + lb["adapter_state_bytes"]
        out["lora"][f"r{r}"] = {
            "trainable_params": lb["trainable_params"],
            "trainable_pct": round(
                100 * lb["trainable_params"] / wrapped_total(r), 4),
            "base_frozen_gb": round(lb["base_frozen_bytes"] / 1024 ** 3, 3),
            "adapter_state_gb": round(lb["adapter_state_bytes"] / 1024 ** 3, 4),
            "persistent_gb": round(persistent / 1024 ** 3, 3),
            "vs_full_bf16_saving_gb": round(
                (full["pure_bf16_bytes"] - persistent) / 1024 ** 3, 3),
            "vs_full_fp32master_saving_gb": round(
                (full["fp32_master_bytes"] - persistent) / 1024 ** 3, 3),
        }
    # Storage: full checkpoint is bf16 safetensors (2 B/param).  PEFT saves
    # adapter weights in fp32 regardless of compute dtype (4 B/param) -- we
    # verified this against the measured file (16.8 MB for r8 = 4.0 B/param).
    out["storage_calc"] = {
        "full_checkpoint_gb": round(N_PARAMS * 2 / 1024 ** 3, 3),
        "adapter_mb_by_rank_fp32": {
            f"r{r}": round(LORA_TRAINABLE[r] * 4 / 1024 ** 2, 1)
            for r in sorted(LORA_TRAINABLE)},
    }
    # T4 feasibility one-liner (headline sizing argument).
    out["t4_sizing"] = (
        "0.5B params: bf16 weights 0.5B*2B~=1.0GB. Full FT persistent state "
        "0.5B*8B~=3.9GB (pure-bf16) or ~7.9GB (fp32-master). LoRA r8 persistent "
        "~1.0GB base + ~34MB adapter. Both fit 16GB T4 at seq512; the binding "
        "constraint is the 152k-vocab logits activation, not parameters.")

    path = os.path.join(common.METRICS_DIR, "analytical_budget.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("\nwrote", path)


if __name__ == "__main__":
    main()
