# LoRA vs. Full Fine-Tuning on a 16 GB GPU — Qwen2.5-0.5B on OASST1

**ML Systems (Summer 2026) · Course Project · Archetype 2.3 (Large-model adaptation slice / LoRA)**
Team: **Keyu Hu** and **Jianhao Ruan**

A working end-to-end supervised-fine-tuning (SFT) slice that measures **how much GPU
memory and disk storage LoRA saves over full fine-tuning under a single-GPU ~16 GiB
memory cap (T4-class capacity, emulated on an A800)**, and how LoRA **rank** and **sequence length** trade off against peak memory,
throughput, adapter size, and validation loss.

> **Headline number:** a rank-8 LoRA adapter is **16.8 MB** vs. a **0.92 GB** full
> checkpoint (**56× smaller**), for **near-equal** validation quality (1.598 vs. 1.580,
> from a 1.698 base) — a small, seed-stable gap plus a behavioural gap (EOS rate 0% vs 54%) —
> while removing a fixed **1.82 GB** of optimizer state (38× less).

---

## 1. What is real vs. stubbed

| Component | Status |
|---|---|
| OpenAssistant OASST1 data → chat threads → assistant-only masking | **Real** |
| Qwen2.5-0.5B base weights, real bf16 gradient updates (LoRA + full FT) | **Real** |
| Peak memory, tokens/sec (CUDA events), adapter/checkpoint size, val loss | **Real, measured** |
| Task-quality eval: greedy generations, eos-rate/length/distinct-2 (`results/quality/`) | **Real, measured** |
| 16 GiB cap (T4-class capacity approximation) via a hard per-process memory cap | **Real** (raises genuine OOM) |
| Full-fine-tune *memory budget* (also given analytically alongside the measured run) | Real run **+** analytical (§2.3 of handout permits this) |

Nothing in the slice is mocked. The card is an A800 capped to 16 GB, so **memory and
feasibility numbers are faithful under our 16 GiB cap (a T4-class capacity approximation, not a physical T4)**; **absolute throughput is not** and is reported
only as *relative* LoRA-vs-full deltas (see report §3).

---

## 2. Setup (conda env `ML`)

```bash
# Create/activate the environment (Python 3.11, torch 2.6 + cu124, transformers, peft)
conda activate ML          # env used for all results below
# If recreating from scratch:
#   conda create -n ML python=3.11 -y && conda activate ML
#   pip install -r requirements.txt      # exact pinned versions
```

## 3. Get the model + dataset (referenced, not committed)

The datasets/models are **not** stored in the submitted archive (the handout forbids
uploading large public datasets). Download them into `assets/`:

```bash
python download_assets.py        # fetches Qwen/Qwen2.5-0.5B + OpenAssistant/oasst1
```

To build the submission archive without the assets: `bash make_archive.sh`.

- On a networked machine (e.g. **Google Colab**), this pulls the exact assets from the
  Hugging Face Hub.
- The script is **idempotent** — it skips anything already present in `assets/`.
- Sizes: base model ≈ 0.92 GiB (`model.safetensors`, 988 MB); OASST1 ≈ 40 MB (two parquet files).

## 4. Reproduce the headline numbers

All training commands set offline flags (assets are local):

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
```

**(a) Build the SFT dataset** (OASST1 → 8,956 train / 473 val chat threads):

```bash
python src/prepare_data.py       # writes data/train.jsonl, data/val.jsonl, data/data_stats.json
```

**(b) The two headline runs** — LoRA r=8 vs. full fine-tune (seq 512, batch 4):

```bash
CUDA_VISIBLE_DEVICES=0 python src/train.py --method lora --lora_rank 8 \
    --seq_len 512 --batch_size 4 --max_steps 300 --tag A_lora_r8_s512
CUDA_VISIBLE_DEVICES=0 python src/train.py --method full \
    --seq_len 512 --batch_size 4 --max_steps 300 --save_ckpt --tag A_full_s512
```

Each writes `results/metrics/<tag>.json` with peak memory, tokens/sec, trainable params,
adapter/checkpoint size, and val loss before/after.

**(c) The analytical memory/storage budget** (the §2 back-of-envelope):

```bash
python src/budget.py             # -> results/metrics/analytical_budget.json
```

**(d) The full sweep + plots** (reproduces every figure in the report):

```bash
python run_sweep.py --max_steps 300 --n_parallel 8   # all 27 configs (A/B/C/D); --n_parallel 1 on one GPU
python analyze.py                # -> results/summary.md, results/summary.csv, results/plots/*.png
```

**(e) Task-quality evaluation** (archetype 2.3's "small task-quality evaluation"):

```bash
# Uses the rank-8 adapter and the full-FT checkpoint saved by the (b) headline runs.
CUDA_VISIBLE_DEVICES=0 python src/eval_quality.py
# -> results/quality/quality_eval.json (metrics)
# -> results/quality/generations.md   (stats table + 8 side-by-side transcripts)
```

**(f) Serving latency — the archetype's optional serving extension:**

```bash
CUDA_VISIBLE_DEVICES=0 python src/eval_serving.py
# -> results/quality/serving_latency.json
# base vs UNMERGED adapter vs MERGED adapter, single-stream decode, ms/token
```

**(g) Extension runs — gradient checkpointing + seed replicates:**

```bash
# GC rescues the OOM cells (report Result 6):
CUDA_VISIBLE_DEVICES=0 python src/train.py --method lora --lora_rank 8 --seq_len 1024 \
    --batch_size 4 --grad_checkpoint --max_steps 300 --tag E_lora_r8_s1024_b4_gc
# Seed variance for the headline pair (report Table 3):
CUDA_VISIBLE_DEVICES=0 python src/train.py --method lora --lora_rank 8 --seq_len 512 \
    --batch_size 4 --max_steps 300 --seed 43 --tag F_lora_r8_s512_seed43
python analyze.py     # also writes results/seed_stats.json
```

Base vs. LoRA r=8 vs. full FT on the same held-out OASST1 prompts, greedy
decoding: masked val loss/perplexity, end-of-turn (stop) rate, response length,
and distinct-2, plus sample transcripts.

> **One-shot:** `bash reproduce.sh` runs (a)→(g) plus the precision-regime runs (Result 8) end to end on GPU 0.

## 5. Key results (from `results/summary.md`)

| | LoRA r=8 | Full FT | LoRA advantage |
|---|---|---|---|
| Trainable params | 4.40 M (0.88%) | 494 M | **112× fewer** |
| Optimizer state (AdamW moments) | 0.05 GB | 1.87 GB | −1.82 GB (fixed, 38×) |
| Peak GPU mem (alloc, b4/s512) | 8.99 GB | 9.69 GB | −0.70 GB |
| Throughput | 15.3k tok/s | 20.9k tok/s | −27% (LoRA slower) |
| Stored artifact | **16.8 MB** | 0.92 GB | **56× smaller** |
| Val loss (from 1.698) | 1.598 | 1.580 | close, not equal (+0.018) |

- **Fixed-offset saving:** at batch 1, LoRA peaks at 3.0 GB vs. full 4.8 GB (**38% less**); the 1.82 GB optimizer-state gap is batch-independent, so it matters most where activations are small.
- **T4 wall:** seq 1024 / batch 4 *and* seq 512 / batch 8 **OOM for both methods** — each failed allocation is the 2.32 GiB fp32 upcast of the 151,936-vocab logits tensor inside cross-entropy (4.64 GiB at s1024/b8).
- **Rank vs quality:** under this single-seed, fixed-LR/α sweep, val loss rises mildly with rank (1.596→1.622 for r=4→32 at s512) — flat-to-slightly-worse, not a sharp knee.
- **Task quality** (`results/quality/`): the base model almost never ends its turn on held-out prompts (eos rate 8%, with visible repetition drift); both adapted models answer coherently. Full FT learns to *stop* (54% of replies emit `<|im_end|>` within 256 tokens); 300-step LoRA doesn't yet (0%) — an honest behavioural gap at near-equal val loss.
- **Serving:** the *unmerged* adapter costs **+113%** decode latency (38.3 vs 18.0 ms/token); after `merge_and_unload()` it is **+0.3%** — the LoRA paper's zero-added-latency claim, verified on our own artifact.
- **Gradient checkpointing moves the wall:** seq1024/batch4 goes from OOM to fitting (LoRA 9.29 GiB, full 11.10 GiB); at s512/b4 it cuts LoRA's peak 8.99→5.14 GiB for −45% throughput.
- **Seed-stable:** 3 seeds on the headline pair — val-loss std ≤ 0.0015 (gap 0.017 ≈ 11× std), peak memory bit-identical (`results/seed_stats.json`).

## 6. Repository layout

```
lora-vs-full-qwen2.5/
├── README.md                 ← this file
├── MODEL_CARD.md             ← model card for the shipped adapter (Mitchell et al.)
├── requirements.txt          ← exact pinned package versions
├── reproduce.sh              ← one command to regenerate the headline numbers + plots
├── make_archive.sh           ← build the submission archive (datasets excluded)
├── download_assets.py        ← fetch Qwen2.5-0.5B + OASST1 (referenced, not committed)
├── src/
│   ├── common.py             ← paths, seeding, the 16 GB T4 memory cap
│   ├── prepare_data.py       ← OASST1 → assistant-style SFT jsonl
│   ├── data_utils.py         ← tokenisation + assistant-only loss masking + fixed-len collator
│   ├── train.py              ← LoRA/full training + measurement harness (peak mem, tok/s, size, val)
│   ├── eval_quality.py       ← task-quality eval: base vs LoRA vs full generations + metrics
│   ├── eval_serving.py       ← decode latency: base vs unmerged vs merged adapter
│   └── budget.py             ← analytical memory/storage budget (bytes-per-param)
├── run_sweep.py              ← orchestrate the rank × seq × batch matrix across GPUs
├── analyze.py                ← aggregate metrics → summary.md/csv + seed_stats + 5 plots
├── assets/                   ← (git-ignored) downloaded model + dataset
├── data/                     ← (git-ignored) prepared jsonl + tokenised cache
├── results/
│   ├── metrics/*.json        ← one file per run (+ analytical_budget.json)
│   ├── summary.md, summary.csv, seed_stats.json
│   ├── quality/              ← task-quality + serving eval (json, generations.md)
│   └── plots/fig1..fig5*.png
├── report/                  ← team report: main.pdf (ICML two-column) + LaTeX source
├── slides/                  ← L13 talk: slides.pdf (EN) + slides_zh.pdf (中文) + presentation-script{,.zh}.md (spoken scripts, EN/中文)
└── paper-analysis/          ← individual per-member paper analyses (§4): Keyu → LoRA, Jianhao → ZeRO (md + tex + pdf)
```

## 7. Citations (see report references)

- **Model:** Qwen2.5-0.5B — Qwen Team, Hugging Face `Qwen/Qwen2.5-0.5B`.
- **Dataset:** OpenAssistant Conversations (OASST1) — Köpf et al., `OpenAssistant/oasst1`.
- **Method:** LoRA — Hu et al., ICLR 2022. **PEFT / Transformers** — Hugging Face.
- **Memory framing:** ZeRO — Rajbhandari et al., SC 2020. **Model card format:** Mitchell et al., FAT\* 2019.
