#!/usr/bin/env bash
# One command to reproduce the headline numbers + all plots on GPU 0.
# Usage:  conda activate ML && bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"

export TOKENIZERS_PARALLELISM=false
GPU="${GPU:-0}"
STEPS="${STEPS:-300}"

echo "[0/8] ensuring assets (model + dataset) are present"
# Networking must be ENABLED here so a clean machine (no HF cache) can fetch
# the pinned snapshots. Offline mode is set afterwards for train/eval.
python download_assets.py

# From here on force offline so train/eval never hit the network. Allow the
# caller to override by pre-setting these vars.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

echo "[1/8] preparing OASST1 SFT data"
python src/prepare_data.py

echo "[2/8] analytical memory/storage budget"
python src/budget.py >/dev/null

echo "[3/8] headline runs: LoRA r=8 vs full FT (seq 512, batch 4)"
CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method lora --lora_rank 8 \
    --seq_len 512 --batch_size 4 --max_steps "$STEPS" --tag A_lora_r8_s512
CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method full \
    --seq_len 512 --batch_size 4 --max_steps "$STEPS" --save_ckpt --tag A_full_s512

echo "[4/8] full rank x seq x batch sweep (serial on GPU $GPU)"
# covers A (rank x seq), B (batch frontier), C (OOM boundary), D (seq-1024 points)
CUDA_VISIBLE_DEVICES=$GPU python run_sweep.py --max_steps "$STEPS" --n_parallel 1

echo "[5/8] aggregating metrics -> summary + plots"
python analyze.py

echo "[6/8] task-quality evaluation (base vs LoRA r8 vs full FT)"
# uses the adapter from A_lora_r8_s512 and the checkpoint A_full_s512 saved in step 3
CUDA_VISIBLE_DEVICES=$GPU python src/eval_quality.py

echo "[7/8] serving latency: base vs unmerged vs merged adapter"
CUDA_VISIBLE_DEVICES=$GPU python src/eval_serving.py

echo "[8/8] extension runs: gradient checkpointing + seed replicates"
CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method lora --lora_rank 8 --seq_len 1024 \
    --batch_size 4 --grad_checkpoint --max_steps "$STEPS" --tag E_lora_r8_s1024_b4_gc
CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method full --seq_len 1024 \
    --batch_size 4 --grad_checkpoint --max_steps "$STEPS" --tag E_full_s1024_b4_gc
CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method lora --lora_rank 8 --seq_len 512 \
    --batch_size 4 --grad_checkpoint --max_steps "$STEPS" --tag E_lora_r8_s512_b4_gc
for s in 43 44; do
  CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method lora --lora_rank 8 --seq_len 512 \
      --batch_size 4 --max_steps "$STEPS" --seed "$s" --tag "F_lora_r8_s512_seed${s}"
  CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method full --seq_len 512 \
      --batch_size 4 --max_steps "$STEPS" --seed "$s" --tag "F_full_s512_seed${s}"
done
python analyze.py   # refresh summary + seed_stats.json with E/F rows

echo "[8b] precision-regime (Result 8): fp32-master (--amp bf16) vs pure-bf16"
# These *_amp_* runs produce the standard fp32-master mixed-precision numbers
# behind Result 8 (the ~1.71x full-vs-LoRA peak-memory ratio). seq 512, batch 4.
CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method full --amp bf16 \
    --seq_len 512 --batch_size 4 --max_steps "$STEPS" --save_ckpt --tag full_amp_s512
CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method lora --lora_rank 4 --amp bf16 \
    --seq_len 512 --batch_size 4 --max_steps "$STEPS" --tag lora_r4_amp_s512
CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method lora --lora_rank 8 --amp bf16 \
    --seq_len 512 --batch_size 4 --max_steps "$STEPS" --tag lora_r8_amp_s512
CUDA_VISIBLE_DEVICES=$GPU python src/train.py --method lora --lora_rank 16 --amp bf16 \
    --seq_len 512 --batch_size 4 --max_steps "$STEPS" --tag lora_r16_amp_s512
# results/precision_regime.md summarizes these *_amp_* runs (Result 8); there is
# no separate regenerator script — it is hand-authored from the metrics above.

echo
echo "Done. See results/summary.md, results/plots/*.png and results/quality/"
