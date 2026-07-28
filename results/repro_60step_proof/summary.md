# LoRA-vs-full sweep summary

## Headline: LoRA(r=8) vs full fine-tune (seq 512, batch 4)

| Metric | LoRA r=8 | Full FT | LoRA advantage |
|---|---|---|---|
| Trainable params | 4,399,104 (0.8826%) | 494,032,768 (100%) | 112x fewer |
| Optimizer+grad state | 0.629 GB | 2.444 GB | 1.81 GB less |
| Peak GPU mem (alloc) | 8.988 GB | 9.687 GB | 0.70 GB less |
| Peak GPU mem (reserved) | 10.502 GB | 10.971 GB | 0.47 GB less |
| Throughput | 16274.1 tok/s | 21213.0 tok/s | -23% |
| Stored artifact | 16.8 MB (adapter) | 0.920 GB (full ckpt) | 56x smaller |
| Val loss after | 1.62056 | 1.61958 | (both from 1.69778) |

## All runs

| tag | status | trainable | peak alloc GB | peak resv GB | opt GB | tok/s | val after | stored |
|---|---|---|---|---|---|---|---|---|
| A_full_s1024 | OOM | 494032768 | - | 13.93 | - | - | - |  |
| A_full_s512 | ok | 494032768 | 9.687 | 10.971 | 2.444 | 21213.0 | 1.61958 | 0.92GB ckpt |
| A_lora_r16_s1024 | OOM | 8798208 | - | 15.326 | - | - | - |  |
| A_lora_r16_s512 | ok | 8798208 | 9.047 | 10.588 | 0.661 | 16123.8 | 1.61138 | 33.6MB adpt |
| A_lora_r32_s1024 | OOM | 17596416 | - | 15.4 | - | - | - |  |
| A_lora_r32_s512 | ok | 17596416 | 9.166 | 10.754 | 0.727 | 15969.5 | 1.62448 | 67.2MB adpt |
| A_lora_r4_s1024 | OOM | 2199552 | - | 15.271 | - | - | - |  |
| A_lora_r4_s512 | ok | 2199552 | 8.958 | 10.461 | 0.612 | 16281.2 | 1.60984 | 8.4MB adpt |
| A_lora_r8_s1024 | OOM | 4399104 | - | 15.289 | - | - | - |  |
| A_lora_r8_s512 | ok | 4399104 | 8.988 | 10.502 | 0.629 | 16274.1 | 1.62056 | 16.8MB adpt |
| B_full_s512_b1 | ok | 494032768 | 4.81 | 5.764 | 2.015 | 6097.3 | 1.66411 | 0.92GB ckpt |
| B_full_s512_b2 | ok | 494032768 | 6.249 | 6.744 | 2.154 | 11985.7 | 1.62256 | 0.92GB ckpt |
| B_full_s512_b4 | ok | 494032768 | 9.687 | 10.971 | 2.444 | 21143.7 | 1.61958 | 0.92GB ckpt |
| B_lora_r8_s512_b1 | ok | 4399104 | 2.993 | 3.375 | 0.194 | 4049.0 | 1.6709 | 16.8MB adpt |
| B_lora_r8_s512_b2 | ok | 4399104 | 5.006 | 5.777 | 0.339 | 8280.8 | 1.61757 | 16.8MB adpt |
| B_lora_r8_s512_b4 | ok | 4399104 | 8.988 | 10.502 | 0.629 | 16133.2 | 1.62056 | 16.8MB adpt |
| C_full_s1024_b8 | OOM | 494032768 | - | 12.93 | - | - | - |  |
| C_lora_r8_s1024_b8 | OOM | 4399104 | - | 13.295 | - | - | - |  |
| D_full_s1024_b1 | ok | 494032768 | 6.276 | 6.721 | 2.156 | 12109.2 | 1.61436 | 0.92GB ckpt |
| D_full_s1024_b2 | ok | 494032768 | 9.729 | 10.971 | 2.444 | 20361.4 | 1.56756 | 0.92GB ckpt |
| D_lora_r16_s1024_b1 | ok | 8798208 | 5.084 | 5.855 | 0.371 | 8149.8 | 1.62594 | 33.6MB adpt |
| D_lora_r32_s1024_b1 | ok | 17596416 | 5.192 | 6.023 | 0.437 | 8239.9 | 1.65264 | 67.2MB adpt |
| D_lora_r4_s1024_b1 | ok | 2199552 | 5.002 | 5.732 | 0.322 | 8159.9 | 1.61467 | 8.4MB adpt |
| D_lora_r8_s1024_b1 | ok | 4399104 | 5.029 | 5.771 | 0.339 | 8008.5 | 1.62758 | 16.8MB adpt |
| D_lora_r8_s1024_b2 | ok | 4399104 | 9.029 | 10.484 | 0.629 | 15940.4 | 1.56099 | 16.8MB adpt |
