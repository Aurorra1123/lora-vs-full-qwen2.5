#!/usr/bin/env python
"""Orchestrate the LoRA-vs-full sweep across the available GPUs.

Experiment matrix (each run isolated in its own process, 16 GB T4 cap):
  A. Primary trade-off  : LoRA r in {4,8,16,32} x seq_len in {512,1024}, plus a
                          full fine-tune at each seq_len (batch 4).  Headline
                          plot: rank/seq vs peak-mem, tok/s, adapter size, val.
  B. Batch frontier     : LoRA r8 and full at batch in {1,2,4} (seq 512) to show
                          LoRA's saving is a fixed offset that dominates the
                          memory-light regime.
  C. T4 boundary        : b8 at both seq lengths, both methods -> real OOM
                          under the cap.
  D. Seq-1024 points    : ranks at b1 plus r8/full at b2 (b4 OOMs by design).

Runs are dispatched round-robin over CUDA devices, N_PARALLEL at a time, each
alone on its GPU so timing is clean (handout: "run within one session, GPU
idle while you time").
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import common  # noqa: E402

PY = sys.executable
TRAIN = os.path.join(HERE, "src", "train.py")


def build_matrix():
    runs = []
    # A. primary trade-off (batch 4, the largest that fits both at seq 512/1024)
    for seq in (512, 1024):
        for r in (4, 8, 16, 32):
            runs.append(dict(method="lora", lora_rank=r, seq_len=seq,
                             batch_size=4, tag=f"A_lora_r{r}_s{seq}"))
        runs.append(dict(method="full", seq_len=seq, batch_size=4,
                         tag=f"A_full_s{seq}", save_ckpt=True))
    # B. batch-scaling frontier at seq 512 (exposes fixed-offset saving)
    for bs in (1, 2, 4):
        runs.append(dict(method="lora", lora_rank=8, seq_len=512,
                         batch_size=bs, tag=f"B_lora_r8_s512_b{bs}"))
        runs.append(dict(method="full", seq_len=512, batch_size=bs,
                         tag=f"B_full_s512_b{bs}"))
    # C. T4 boundary stress (expected OOM under 16GB cap)
    for seq, bs in ((1024, 8), (512, 8)):
        runs.append(dict(method="lora", lora_rank=8, seq_len=seq, batch_size=bs,
                         tag=f"C_lora_r8_s{seq}_b{bs}"))
        runs.append(dict(method="full", seq_len=seq, batch_size=bs,
                         tag=f"C_full_s{seq}_b{bs}"))
    # D. real seq-1024 data points at batches that fit (b4 OOMs by design)
    for r in (4, 8, 16, 32):
        runs.append(dict(method="lora", lora_rank=r, seq_len=1024,
                         batch_size=1, tag=f"D_lora_r{r}_s1024_b1"))
    runs.append(dict(method="full", seq_len=1024, batch_size=1,
                     tag="D_full_s1024_b1"))
    runs.append(dict(method="lora", lora_rank=8, seq_len=1024, batch_size=2,
                     tag="D_lora_r8_s1024_b2"))
    runs.append(dict(method="full", seq_len=1024, batch_size=2,
                     tag="D_full_s1024_b2"))
    return runs


def cmd_for(run, max_steps):
    c = [PY, TRAIN, "--method", run["method"], "--seq_len",
         str(run["seq_len"]), "--batch_size", str(run["batch_size"]),
         "--max_steps", str(max_steps), "--tag", run["tag"]]
    if run["method"] == "lora":
        c += ["--lora_rank", str(run["lora_rank"])]
    if run.get("save_ckpt"):
        c += ["--save_ckpt"]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--n_parallel", type=int, default=8)
    ap.add_argument("--only", type=str, default="",
                    help="comma-substring filter on tags")
    args = ap.parse_args()

    runs = build_matrix()
    if args.only:
        subs = args.only.split(",")
        runs = [r for r in runs if any(s in r["tag"] for s in subs)]
    print(f"Dispatching {len(runs)} runs, {args.n_parallel}-way parallel, "
          f"{args.max_steps} steps each.")

    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")
    logdir = os.path.join(common.RESULTS_DIR, "logs")
    os.makedirs(logdir, exist_ok=True)

    # Respect an inherited CUDA_VISIBLE_DEVICES (e.g. `GPU=3 bash reproduce.sh`
    # exports it): dispatch over those physical ids, n_parallel at a time.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        gpu_ids = [g.strip() for g in visible.split(",") if g.strip()]
    else:
        gpu_ids = [str(i) for i in range(args.n_parallel)]
    gpu_ids = gpu_ids[: args.n_parallel]

    queue = list(enumerate(runs))
    active = {}  # gpu_id -> (proc, tag, logf)
    free = list(gpu_ids)
    t0 = time.time()

    def launch(gpu, idx, run):
        e = dict(env, CUDA_VISIBLE_DEVICES=str(gpu))
        logf = open(os.path.join(logdir, run["tag"] + ".log"), "w")
        p = subprocess.Popen(cmd_for(run, args.max_steps), env=e,
                             stdout=logf, stderr=subprocess.STDOUT, cwd=HERE)
        active[gpu] = (p, run["tag"], logf)
        print(f"  [gpu{gpu}] launched {run['tag']}")

    while queue or active:
        while free and queue:
            gpu = free.pop(0)
            idx, run = queue.pop(0)
            launch(gpu, idx, run)
        done_gpus = []
        for gpu, (p, tag, logf) in active.items():
            if p.poll() is not None:
                logf.close()
                jp = os.path.join(common.METRICS_DIR, tag + ".json")
                st = "?"
                if os.path.exists(jp):
                    st = json.load(open(jp)).get("status", "?")
                print(f"  [gpu{gpu}] finished {tag} (status={st}, "
                      f"rc={p.returncode})")
                done_gpus.append(gpu)
        for gpu in done_gpus:
            del active[gpu]
            free.append(gpu)
        time.sleep(2)

    print(f"All runs complete in {time.time() - t0:.0f}s.")


if __name__ == "__main__":
    main()
