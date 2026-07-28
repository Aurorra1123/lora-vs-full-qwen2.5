"""LoRA vs full fine-tuning measurement harness for Qwen2.5-0.5B on OASST1.

Trains for a fixed number of steps under a hard 16 GB GPU memory cap (T4-class
emulation) and records the exact numbers the project grades:
  * peak GPU memory (allocated + reserved)
  * training throughput (tokens/sec, via CUDA events, warm-up excluded, median)
  * trainable-parameter count and adapter / checkpoint size on disk
  * validation loss / perplexity before and after adaptation

A config that exceeds the 16 GB cap raises a real OOM, which we record as
having exceeded our 16 GiB allocator cap; this is a capacity approximation,
not a physical T4 run -- and that is itself a systems result.

Example:
  python src/train.py --method lora --lora_rank 8 --seq_len 512 --tag lora_r8_s512
  python src/train.py --method full --seq_len 512 --tag full_s512
"""
import argparse
import contextlib
import json
import os
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import data_utils  # noqa: E402

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["lora", "full"], required=True)
    ap.add_argument("--lora_rank", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=-1,
                    help="default: 2*rank (keeps alpha/rank constant)")
    ap.add_argument("--lora_dropout", type=float, default=0.0)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--warmup_measure", type=int, default=10,
                    help="steps excluded from throughput timing")
    ap.add_argument("--lr", type=float, default=-1.0,
                    help="default: 2e-4 for lora, 1e-5 for full")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--amp", choices=["none", "bf16"], default="none",
                    help="standard mixed-precision ('fp32-master') regime. "
                         "none = current single-dtype behaviour. bf16 = full FT "
                         "keeps fp32 master weights + fp32 AdamW state and runs "
                         "the forward under bf16 autocast; LoRA keeps the frozen "
                         "base in bf16 but the trainable adapter + its AdamW "
                         "state in fp32, forward under bf16 autocast.")
    ap.add_argument("--mem_cap_gb", type=float, default=common.T4_MEM_CAP_GB)
    ap.add_argument("--grad_checkpoint", action="store_true")
    ap.add_argument("--val_batches", type=int, default=500,
                    help="max val batches; default covers the full 473-thread "
                         "val set at any batch size, so val loss is computed "
                         "on the identical subset across configurations")
    ap.add_argument("--save_ckpt", action="store_true",
                    help="also save FULL model to measure full-FT storage")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def evaluate(model, loader, n_batches, autocast_ctx=None):
    if autocast_ctx is None:
        autocast_ctx = contextlib.nullcontext
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= n_batches:
                break
            batch = {k: v.cuda() for k, v in batch.items()}
            with autocast_ctx():
                out = model(**batch)
            n = int((batch["labels"] != -100).sum().item())
            tot_loss += out.loss.item() * n
            tot_tok += n
    model.train()
    return tot_loss / max(1, tot_tok)


def main():
    args = parse_args()
    if args.lr < 0:
        args.lr = 2e-4 if args.method == "lora" else 1e-5
    common.set_seed(args.seed)
    dev = 0
    frac, total_gb = common.cap_gpu_memory(args.mem_cap_gb, dev)
    torch.cuda.reset_peak_memory_stats(dev)

    rec = {"status": "running", "config": vars(args),
           "gpu_name": torch.cuda.get_device_name(dev),
           "gpu_total_gb": round(total_gb, 2) if total_gb else None,
           "mem_cap_gb": args.mem_cap_gb, "mem_cap_fraction": frac}
    out_json = os.path.join(common.METRICS_DIR, f"{args.tag}.json")

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dtype = DTYPES[args.dtype]
        amp_enabled = args.amp == "bf16"
        # bf16 autocast needs no GradScaler; wrap forward/loss in autocast.
        autocast_ctx = ((lambda: torch.autocast(device_type="cuda",
                                                dtype=torch.bfloat16))
                        if amp_enabled else contextlib.nullcontext)
        # Standard fp32-master regime: full FT keeps fp32 master weights (so
        # AdamW carries fp32 grads + m,v); LoRA keeps the frozen base in bf16
        # and only the tiny trainable adapter is fp32.
        if amp_enabled:
            load_dtype = torch.float32 if args.method == "full" \
                else torch.bfloat16
        else:
            load_dtype = dtype
        tok = AutoTokenizer.from_pretrained(common.MODEL_PATH)
        tok.padding_side = "right"

        # ---- data (tokenise once, cached; seq-len applied in the collator) ----
        train_rows = data_utils.load_or_build(
            tok, common.TRAIN_JSONL,
            os.path.join(common.DATA_DIR, "tok_train.pt"))
        val_rows = data_utils.load_or_build(
            tok, common.VAL_JSONL,
            os.path.join(common.DATA_DIR, "tok_val.pt"))
        coll = data_utils.Collator(tok.pad_token_id, args.seq_len)
        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_rows, batch_size=args.batch_size,
                                  shuffle=True, collate_fn=coll, drop_last=True)
        val_loader = DataLoader(val_rows, batch_size=args.batch_size,
                                shuffle=False, collate_fn=coll)

        # ---- model ----
        model = AutoModelForCausalLM.from_pretrained(
            common.MODEL_PATH, torch_dtype=load_dtype)
        model.config.use_cache = False

        if args.method == "lora":
            from peft import LoraConfig, get_peft_model
            alpha = args.lora_alpha if args.lora_alpha > 0 else 2 * args.lora_rank
            lcfg = LoraConfig(r=args.lora_rank, lora_alpha=alpha,
                              lora_dropout=args.lora_dropout,
                              target_modules=TARGET_MODULES,
                              bias="none", task_type="CAUSAL_LM")
            model = get_peft_model(model, lcfg)
            rec["lora_alpha_used"] = alpha
            if amp_enabled:
                # Frozen base stays bf16; the trainable adapter (and thus its
                # AdamW state) is promoted to fp32 -- the fp32-master regime.
                for p in model.parameters():
                    if p.requires_grad:
                        p.data = p.data.float()
        if args.grad_checkpoint:
            # non-reentrant checkpointing, so gradients still reach the LoRA
            # adapters even though block inputs come from frozen layers
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            if args.method == "lora":
                model.enable_input_require_grads()
        model.cuda()

        total_p, train_p = common.count_params(model)
        rec["total_params"] = total_p
        rec["trainable_params"] = train_p
        rec["trainable_pct"] = round(100.0 * train_p / total_p, 4)
        torch.cuda.synchronize()
        model_mem_gb = torch.cuda.memory_allocated(dev) / 1024 ** 3
        rec["model_mem_gb"] = round(model_mem_gb, 3)

        optim = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=args.lr)

        # ---- baseline (pre-adaptation) val loss ----
        rec["val_loss_before"] = round(evaluate(model, val_loader,
                                                 args.val_batches,
                                                 autocast_ctx), 5)
        torch.cuda.reset_peak_memory_stats(dev)

        # ---- training loop with per-step CUDA-event timing ----
        model.train()
        step_ms = []
        # one optimizer step consumes batch*grad_accum sequences of seq_len
        tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
        it = iter(train_loader)
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        optim.zero_grad(set_to_none=True)
        done = 0
        wall0 = time.time()
        while done < args.max_steps:
            torch.cuda.synchronize()
            start_evt.record()
            loss_accum = 0.0
            for micro in range(args.grad_accum):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(train_loader)
                    batch = next(it)
                batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                with autocast_ctx():
                    out = model(**batch)
                    loss = out.loss / args.grad_accum
                loss.backward()
                loss_accum += loss.item()
            optim.step()
            optim.zero_grad(set_to_none=True)
            end_evt.record()
            torch.cuda.synchronize()
            ms = start_evt.elapsed_time(end_evt)
            if done >= args.warmup_measure:
                step_ms.append(ms)
            done += 1
            if done == 3:
                # steady-state = model + optimizer states.  Drop the last
                # micro-batch's logits/loss references first, so the sample
                # is not contaminated by the (batch-proportional) logits
                # buffer; grads are already freed by zero_grad(set_to_none).
                del out, loss
                torch.cuda.synchronize()
                steady_gb = torch.cuda.memory_allocated(dev) / 1024 ** 3
                rec["steady_state_mem_gb"] = round(steady_gb, 3)
        wall = time.time() - wall0

        # ---- throughput stats (median + p95 over timed steps) ----
        step_ms.sort()
        m = len(step_ms)
        med_ms = step_ms[m // 2]
        p95_ms = step_ms[min(m - 1, int(0.95 * m))]
        eff_bs = args.batch_size * args.grad_accum
        rec.update({
            "final_train_loss": round(loss_accum, 5),
            "wall_time_s": round(wall, 2),
            "median_step_ms": round(med_ms, 2),
            "p95_step_ms": round(p95_ms, 2),
            "tokens_per_step": tokens_per_step,
            "tokens_per_s": round(tokens_per_step / (med_ms / 1000.0), 1),
            "samples_per_s": round(eff_bs / (med_ms / 1000.0), 2),
            "effective_batch": eff_bs,
        })

        # ---- peak memory over the training loop + decomposition ----
        rec["peak_mem_alloc_gb"] = round(
            torch.cuda.max_memory_allocated(dev) / 1024 ** 3, 3)
        rec["peak_mem_reserved_gb"] = round(
            torch.cuda.max_memory_reserved(dev) / 1024 ** 3, 3)
        if "steady_state_mem_gb" in rec:
            rec["optimizer_state_gb"] = round(
                max(0.0, rec["steady_state_mem_gb"] - rec["model_mem_gb"]), 3)
            rec["activation_transient_gb"] = round(
                max(0.0, rec["peak_mem_alloc_gb"] - rec["steady_state_mem_gb"]),
                3)

        # ---- post-adaptation val loss ----
        rec["val_loss_after"] = round(evaluate(model, val_loader,
                                               args.val_batches,
                                               autocast_ctx), 5)
        import math
        rec["val_ppl_after"] = round(math.exp(rec["val_loss_after"]), 3)
        rec["val_loss_delta"] = round(
            rec["val_loss_after"] - rec["val_loss_before"], 5)

        # ---- storage: adapter (LoRA) or full checkpoint ----
        save_dir = os.path.join(common.RUNS_DIR, args.tag)
        os.makedirs(save_dir, exist_ok=True)
        if args.method == "lora":
            model.save_pretrained(save_dir)  # adapter only
            rec["adapter_bytes"] = common.dir_size_bytes(save_dir)
            rec["adapter_size"] = common.bytes_human(rec["adapter_bytes"])
        if args.method == "full" or args.save_ckpt:
            ck = os.path.join(save_dir, "full_ckpt")
            os.makedirs(ck, exist_ok=True)
            base = model.base_model.model if args.method == "lora" else model
            base.save_pretrained(ck, safe_serialization=True)
            rec["checkpoint_bytes"] = common.dir_size_bytes(ck)
            rec["checkpoint_size"] = common.bytes_human(rec["checkpoint_bytes"])

        rec["status"] = "ok"
        print(json.dumps({k: rec[k] for k in (
            "tag", "status") if k in rec} | {"tag": args.tag, **{
                k: rec[k] for k in ("peak_mem_reserved_gb", "tokens_per_s",
                                    "trainable_params", "val_loss_after")}},
            indent=2))
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        msg = str(e)
        if "out of memory" in msg.lower() or isinstance(
                e, torch.cuda.OutOfMemoryError):
            rec["status"] = "OOM"
            rec["error"] = msg[:300]
            try:
                rec["peak_mem_reserved_gb"] = round(
                    torch.cuda.max_memory_reserved(dev) / 1024 ** 3, 3)
            except Exception:
                pass
            print(f"[{args.tag}] OOM under {args.mem_cap_gb} GB cap -> "
                  "exceeded 16 GiB allocator cap "
                  "(T4-class approximation, not a physical T4)")
        else:
            rec["status"] = "error"
            rec["error"] = traceback.format_exc()[-1500:]
            print(rec["error"])
    finally:
        with open(out_json, "w") as f:
            json.dump(rec, f, indent=2)
        print(f"[{args.tag}] wrote {out_json} (status={rec['status']})")
        # OOM is an intentional "exceeded cap" result (exit 0); an unexpected
        # (non-OOM) error must fail loudly so reproduce.sh (set -e) stops.
        if rec.get("status") == "error":
            sys.exit(1)


if __name__ == "__main__":
    main()
