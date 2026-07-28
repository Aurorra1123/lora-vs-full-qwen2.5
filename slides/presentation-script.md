# L13 spoken script (English) — 12 min talk + 3 min Q&A

Full word-for-word script to read from. Chinese version: `presentation-script.zh.md`.
Deck is 12 pages = 10 content + 2 backup. Speaker split: **Keyu slides 1–5 (6:00),
Jianhao slides 6–10 (5:30)**, swap at slide 6. One number to land: **56× smaller
artifact at near-equal quality**. Backup slides (11–12: memory-anatomy/T4-emulation Q&A, throughput/activation Q&A) are pulled up only in Q&A.

| Slide | Speaker | Time |
|---|---|---|
| 1 Title | Keyu | 0:30 |
| 2 Problem & pipeline | Keyu | 1:30 |
| 3 Systems decisions | Keyu | 1:30 |
| 4 Headline table | Keyu | 1:30 |
| 5 Fixed offset | Keyu | 1:00 |
| 6 Precision regime | Jianhao | 1:15 |
| 7 The T4 wall | Jianhao | 1:15 |
| 8 Rank sweep | Jianhao | 0:45 |
| 9 Extensions | Jianhao | 1:15 |
| 10 Summary & limits | Jianhao | 1:00 |

Total 11:30, ~0:30 buffer.

---

## Slide 1 — Title (Keyu, 0:30)

Good afternoon. I'm Keyu, and this is my teammate Jianhao. Our project is in
archetype 2.3 — the large-model adaptation slice. We asked a pure systems
question: on a single GPU with a 16-gigabyte memory budget, what does LoRA
actually buy you over full fine-tuning? We fine-tuned Qwen2.5-0.5B on
OpenAssistant. One honest disclosure up front — our card is an A800 that we
hard-capped to 16 gigabytes in code, so it's a T4-class capacity approximation,
not a physical T4. I'll take the first half, Jianhao takes the second.

## Slide 2 — The problem and the pipeline (Keyu, 1:30)

The reason this is a systems question and not a modeling one: everyone knows LoRA
trains fewer parameters. What we wanted to *measure* is where that turns into real
memory and storage savings on a fixed budget, and where it doesn't.

The pipeline is end-to-end and everything on it is real. We take OpenAssistant
OASST1, flatten the conversation trees into assistant-only supervised examples with
prompt masking, and get about nine thousand training threads and just under five
hundred for validation. We load the real Qwen2.5-0.5B weights, run real bf16
gradient updates for both LoRA and full fine-tuning, and the harness writes out
peak memory, tokens per second, artifact size, and validation loss.

The one number we compute by hand as well as measure is the memory budget — the
handout allows that back-of-envelope. And the 16-gig cap is not a soft target: it's
a hard per-process allocator limit, so when a configuration doesn't fit, it raises a
genuine out-of-memory error, exactly like a real T4 would.

## Slide 3 — The systems decisions (Keyu, 1:30)

Three decisions shaped the design. First, we wrote our own training and measurement
loop instead of using a high-level trainer, because we wanted a clean, unambiguous
peak-memory number — no hidden allocations we couldn't account for.

Second, LoRA and full fine-tuning go through the *identical* harness — same data,
same sequence length, same batch size, same measurement code. The only thing that
changes is which parameters are trainable. That's what makes the comparison fair.

Third, we changed one knob at a time — rank, sequence length, batch size — so every
number is attributable to one cause.

And we were honest about what we gave up: because we're on an A800 pretending to be
a T4, we do not trust *absolute* throughput. We only report throughput as a relative
LoRA-versus-full delta. Going in, our hypothesis was that LoRA's saving is a *fixed
offset* — the optimizer state — not something that grows with batch size. Slide 5
tests that.

## Slide 4 — Headline result (Keyu, 1:30)

Here's the headline, LoRA rank-8 against full fine-tuning at sequence 512, batch 4.

LoRA trains 4.4 million parameters — under one percent — versus 494 million, so 112
times fewer. That collapses the optimizer state from 1.87 gigabytes to 0.05, a fixed
1.82-gigabyte saving. Peak memory here is 8.99 versus 9.69 gigs — only 0.7 apart, and
I'll explain on the next slide why that gap is so small. The stored artifact is the
big one: 16.8 megabytes versus a 0.92-gigabyte checkpoint — 56 times smaller.

That's the number to remember. It means you can serve a hundred fine-tunes in one
base model plus a hundred 17-meg adapters, instead of a hundred separate
0.92-gig checkpoints.

Two honest caveats. Quality is close but *not* equal — 1.598 versus 1.580 val loss
from a 1.698 base — and there's a behavioral gap I'll leave for Jianhao. And LoRA is
actually 27 percent *slower* here. The win is memory and storage, not speed.

## Slide 5 — Why the peak-memory gap shrinks (Keyu, 1:00)

So why is the peak-memory gap only 0.7 gigs when the optimizer saving is 1.82? Look
at the dashed lines — the gap between the two methods is essentially constant, 1.82
plus or minus 0.01, no matter the batch size. That's the optimizer state, and it's
batch-independent.

But *peak* memory is dominated by activations, which grow with batch size. So at
batch 4 the fixed 1.82-gig saving is a small slice of a large peak. Turn the batch
down to 1, and LoRA peaks at 3.0 gigs versus full at 4.8 — a 38 percent win, because
now the fixed saving is a big fraction of a small peak. The lesson: LoRA's memory
advantage matters most exactly where you're most constrained. Jianhao will now show
that the size of this win also depends on your precision recipe.

## Slide 6 — The precision regime decides the win (Jianhao, 1:15)

Thanks Keyu. This slide is our sharpest finding, and it's a measurement caution.

Everything Keyu just showed was pure bf16 — weights *and* optimizer state in bf16.
Under that regime, full fine-tuning's peak is 9.69 and LoRA's is 8.99: a ratio of
only 1.08. LoRA barely wins. But pure bf16 is not what practitioners actually run,
because bf16 AdamW state is numerically fragile.

The standard recipe is fp32-master: fp32 master weights, fp32 optimizer moments,
with a bf16 autocast forward. When we switch full fine-tuning to *that*, its
optimizer state doubles — from 1.87 to 3.71 gigs — and its peak jumps to 13.79
gigabytes, sitting right at the 16-gig frontier. LoRA barely moves — it stays around
8 gigs, because only the tiny adapter is in fp32. So the peak ratio goes from 1.08 to
1.71, and the optimizer-state ratio goes from 38× to 76×.

The takeaway: if you benchmark LoRA in pure bf16, you'll conclude its memory win is
marginal — and that conclusion is a measurement artifact. Under the recipe real
training uses, the win is dramatic — nearly six gigs of headroom.

## Slide 7 — Where the 16-gig cap breaks (Jianhao, 1:15)

Now, where does the cap actually bite? Both methods OOM at sequence 1024 batch 4,
*and* at sequence 512 batch 8. And here's the thing — LoRA doesn't save you.

If you decompose the failing allocation, it's not the parameters and it's not the
optimizer. It's cross-entropy. Qwen has a 152-thousand-token vocabulary, and the loss
upcasts the logits to fp32 — that single tensor is 2.32 gigabytes at batch 4 sequence
1024, and 4.64 gigs at batch 8. That's what tips both methods over the edge.

So the mental model is: LoRA buys you one more rung on the ladder — one more batch
size or sequence length — but it does not change the *shape* of the memory curve. The
activation and logits wall is the same wall for both. If you want to break *that*
wall, you need a different tool, which is the next slide.

## Slide 8 — Rank sweep (Jianhao, 0:45)

Quick one on rank. Adapter size is exactly linear in rank — rank 4 is 8 megs, rank 32
is 67. But quality does *not* improve with rank. Validation loss actually rises mildly
and monotonically, from 1.596 at rank 4 to 1.622 at rank 32. One honest caveat: we did
not retune learning rate or alpha per rank, so read this as "no free lunch from bigger
rank under fixed hyperparameters," not as a fundamental law. The practical knee is
rank 4 to 8 — smallest adapter, best loss.

## Slide 9 — Two extensions (Jianhao, 1:15)

Two extensions that close the loop.

First, gradient checkpointing — this attacks exactly the wall LoRA couldn't. Sequence
1024 batch 4, which OOM'd for both methods, now fits: LoRA at 9.29 gigs, full at
11.10. And at sequence 512 batch 4 it cuts LoRA's peak from 8.99 down to 5.14 gigs —
for a 45 percent throughput cost. So checkpointing trades compute for the activation
memory that LoRA leaves on the table. They compose.

Second, serving. This is the LoRA paper's zero-added-latency claim, tested on our own
adapter. An *unmerged* adapter costs 113 percent more per-token latency — 38 versus 18
milliseconds — because of the extra matmuls in the decode path. But after
merge-and-unload, it's plus 0.3 percent. Basically free. So merge before you serve.

And on trust: we ran three seeds on the headline pair. Val-loss standard deviation is
under 0.0015 — the quality gap is about eleven times that std, so it's real, not
noise — and peak memory was bit-identical across seeds.

## Slide 10 — Summary and limitations (Jianhao, 1:00)

To summarize. LoRA buys you a 56-times-smaller artifact and a fixed optimizer-state
saving that becomes a 1.71× peak-memory advantage under a realistic precision recipe.
It does *not* buy you speed, and it does *not* move the activation-and-logits wall.

One limitation we want to flag honestly: near-equal validation loss is not equal
behavior. At 300 steps, full fine-tuning learns to *stop* — it emits the end-of-turn
token 54 percent of the time — while our LoRA run does so zero percent, even at
matching loss. Loss and behavior are different metrics, and a short LoRA run can match
one without the other.

Other limits: single model, single dataset, A800-not-T4 so throughput is relative
only, and single-seed for the rank sweep. That's our talk — happy to take questions.

---

## Q&A — rehearsed answers (3 min)

**"Where is your bottleneck?"**
Activations plus logits. At sequence 512 batch 4, 8 of LoRA's 9-gig peak is activation
and logit memory, not parameters. The specific allocation that OOMs is the fp32 logits
upcast — measured 2.32 gigs at batch 4 sequence 1024. And we have direct proof it's the
bottleneck: gradient checkpointing recomputes activations and the wall moves. That's
Result 6.

**"What does the Roofline say?"**
Roughly 3 GFLOP per token through large GEMMs, arithmetic intensity well above the
ridge, so we're compute-bound at batch 4. Throughput scales almost linearly with batch
— 6, 12, 21 thousand tokens per second for batch 1, 2, 4 — and is flat in rank. Batch 1
is launch-latency limited, about 29 percent of batch-4 throughput. LoRA's 27-percent
slowdown is the extra thin matmuls plus backprop through the frozen base, not bandwidth.

**"Where does it break at 100×?"**
A 50-billion-parameter model: weights alone are 100 gigs, already over our 16. Full
fine-tuning's optimizer state would be around 800 gigs and needs ZeRO-style
partitioning across devices. LoRA's optimizer state stays gigabyte-scale. They're
complementary — you'd shard the base with ZeRO and still use LoRA on top.

**"What is the trust surface?"**
Unaudited Hub weights and dataset going in; every reported number is written by our own
harness to results/metrics JSON, so you can re-derive our tables from raw files. The one
thing we explicitly do *not* trust is absolute throughput, because the A800 is not a T4 —
that's why we only report relative deltas.

**"How exactly do you cap the memory to 16 gigs — you said it's an A800?"**
One line at the start of every run: `torch.cuda.set_per_process_memory_fraction(16/80)`.
That tells the CUDA caching allocator it may hand out at most 16 GiB on this process,
so any allocation past that raises a real out-of-memory error — the exact same failure a
physical 16-gig card would hit, not a soft warning we chose to print. That's why our OOM
cells are genuine: the allocator refused the 2.32-gig logits upcast, we didn't. What this
does *not* emulate is the T4's compute or bandwidth — the card underneath is still an
A800 — so we cap *memory* faithfully and report throughput only as relative LoRA-vs-full
deltas. It's a T4-class *capacity* approximation, not a physical T4.

**"Why is val loss equal but behavior different?"**
Because at 300 steps LoRA matches the loss but hasn't yet learned to emit the end-of-turn
token — 0 percent versus full's 54. Loss is a per-token average; stopping is a discrete
behavior. The full task-quality table — eos rate, length, distinct-2 on the 24 held-out
prompts — is in the report, and side-by-side transcripts are in
results/quality/generations.md.

**"Is the −27% throughput difference real or noise?"**
Real. Seed-replicated: LoRA 14,830 plus-minus 453 tokens per second, full 20,798
plus-minus 169. The gap is about thirteen times the larger standard deviation.

**"Why serve merged rather than keep adapters separate?"**
Our own measurement: plus 113 percent latency unmerged, plus 0.3 merged. Keep adapters
separate only if you're hot-swapping many tasks on one base — then you batch across tasks
or accept the tax.

**"Why not chunked cross-entropy?"**
It's in scope as future work — it would attack the 2.32-gig logits upcast directly. We
chose to measure the unmodified training path first, then show gradient checkpointing as
the standard, drop-in fix.
