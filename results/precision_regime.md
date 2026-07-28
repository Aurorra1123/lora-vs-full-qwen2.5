# Precision regime: pure-bf16 vs standard fp32-master mixed precision

All runs: Qwen2.5-0.5B, seq_len 512, batch_size 4, 16 GB cap, on an A800 capped
to a T4-class 16 GiB budget. Memory in GiB (`peak` = `peak_mem_alloc_gb`;
reserved shown in parentheses).

## Pure bf16 (weights AND AdamW state in bf16 — understates full FT)

| Config            | model | optimizer | activation | peak (reserved) | storage  |
|-------------------|------:|----------:|-----------:|----------------:|---------:|
| full  (`A_full_s512`)     | 0.928 | 1.865 | 6.896 | 9.689 (10.977) | 942.3 MB |
| LoRA r8 (`A_lora_r8_s512`)| 0.944 | 0.049 | 7.995 | 8.988 (10.512) |  16.8 MB |

## Standard fp32-master mixed precision (`--amp bf16`)

Full FT: fp32 master weights + fp32 AdamW state, forward under bf16 autocast.
LoRA: frozen base in bf16, trainable adapter + its AdamW state in fp32.

| Config              | model | optimizer | activation | peak (reserved) | storage  |
|---------------------|------:|----------:|-----------:|----------------:|---------:|
| full  (`full_amp_s512`)      | 1.841 | 3.710 | 8.243 | 13.794 (14.727) |  1.8 GB  |
| LoRA r8 (`lora_r8_amp_s512`) | 0.944 | 0.049 | 7.071 |  8.064 ( 9.906) | 16.8 MB  |
| LoRA r4 (`lora_r4_amp_s512`) | 0.936 | 0.032 | 7.065 |  8.033 ( 9.883) |  8.4 MB  |
| LoRA r16 (`lora_r16_amp_s512`)| 0.961 | 0.081 | 7.085 |  8.127 ( 9.992) | 33.6 MB  |

## Finding

Under the standard fp32-master recipe that practitioners actually use, the
full-vs-LoRA gap in both optimizer memory and peak memory is far larger than
under the (unrealistic) pure-bf16 regime.

- **Optimizer state.** fp32 master weights force AdamW to carry fp32 grads +
  fp32 m,v, so full FT's optimizer state doubles from 1.865 GiB (bf16 m,v) to
  3.710 GiB (fp32 m,v). LoRA's stays negligible (0.049 GiB) because only the
  tiny adapter is trainable — the asymmetry is the whole point. The full/LoRA
  optimizer ratio grows from ~38x (pure bf16) to ~76x (fp32-master).

- **Peak memory (full vs LoRA r8).**
  - Pure bf16: full **9.689** vs LoRA **8.988** → ratio **1.08x** (LoRA barely
    ahead; bf16 optimizer state hides full FT's true cost).
  - fp32-master: full **13.794** vs LoRA **8.064** → ratio **1.71x**.

  The fp32-master full-FT peak (13.79 GiB alloc / 14.73 GiB reserved) sits right
  at the 16 GB frontier, while LoRA r8 drops to ~8 GiB — a 5.7 GiB headroom
  difference. LoRA's memory advantage, which looks marginal under pure bf16, is
  dramatic under the precision regime real training uses.

- **Sanity.** The fp32-master full-FT peak (13.79 GiB) is clearly higher than
  the pure-bf16 full-FT peak (9.69 GiB), confirming the fp32-master path adds
  the expected fp32 optimizer/grad cost. Storage also reflects fp32 vs bf16
  master weights: 1.8 GB checkpoint vs 942 MB.
