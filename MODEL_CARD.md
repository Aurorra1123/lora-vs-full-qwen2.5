# Model Card — Qwen2.5-0.5B-OASST1-LoRA-r8 (course-project adapter)

Following Mitchell et al., *Model Cards for Model Reporting* (FAT\* 2019).

## Model details

| | |
|---|---|
| Artifact | rank-8 LoRA adapter (16.8 MB) for `Qwen/Qwen2.5-0.5B` |
| Developers | Keyu Hu & Jianhao Ruan (ML Systems course project, Summer 2026) |
| Date | July 2026 |
| Architecture | LoRA (Hu et al., ICLR 2022) on all attention + MLP projections (`q,k,v,o,gate,up,down`), r=8, α=16, dropout 0 |
| Base model | Qwen2.5-0.5B (Apache-2.0), 494 M params, 24 layers, vocab 151,936 |
| Training | 300 steps AdamW, lr 2e-4, bf16, batch 4 × seq 512, single GPU under a 16 GiB cap |
| License | Apache-2.0 (inherits base model and dataset licenses) |

## Intended use

**Primary:** a measurement artifact for a systems course — quantifying LoRA's
memory/storage/throughput trade-offs vs. full fine-tuning. **Out of scope:**
any production or user-facing assistant use. The adapter is deliberately
under-trained (300 steps ≈ 0.13 epochs): it improves val loss from 1.698 to
1.598 but has *not* learned to end its turn (0% eos rate at 256-token budget —
see `results/quality/`).

## Training data

OpenAssistant OASST1 (Köpf et al., 2023): 8,956 reconstructed
English conversation threads that passed human review (`review_result == True`),
best-ranked assistant replies only, deduplicated; assistant-only loss masking.
The corpus is crowd-sourced; it contains factual errors and opinions, and
reflects the demographics of its volunteer contributors.

## Metrics and evaluation

Masked validation loss on 473 held-out threads (1.598, from base 1.698;
full-FT reference 1.580); behavioural metrics on 24 held-out prompts
(eos rate, response length, distinct-2) plus side-by-side transcripts in
`results/quality/generations.md`. No standard benchmark (MMLU etc.) was run —
task quality is a supporting result, not the project's headline.

## Ethical considerations & caveats

- The base model and dataset are used **as released and unaudited**; any biases,
  memorised content, or unsafe completions in them carry through. No alignment,
  safety tuning, or red-teaming was performed.
- The adapter's failure to stop generating (0% eos) means unattended use could
  produce runaway, repetitive output.
- Carbon/compute: ~35 GPU-minutes total for this adapter (300 steps); the full
  27-run sweep is ~4 GPU-hours on A800-class hardware.
