#!/usr/bin/env python
"""Aggregate sweep metrics into tables + headline plots.

Produces:
  results/summary.md              -- human-readable tables (LoRA vs full, sweep)
  results/summary.csv             -- flat table of every run
  results/plots/*.png             -- headline trade-off figures
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import common  # noqa: E402

# ---- consistent, colour-blind-safe palette (light background) --------------
C_LORA = "#2166AC"   # blue
C_FULL = "#B2182B"   # red
C_ACCENT = "#4D4D4D"
RANK_COLORS = {4: "#92C5DE", 8: "#4393C3", 16: "#2166AC", 32: "#053061"}
plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 160, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
})


def is_amp_tag(name):
    """Precision-regime (fp32-master / AMP) runs -- Result 8.

    These are analyzed separately (results/precision_summary.csv) so they
    never perturb the main sweep tables, plots, feasibility map or seed stats.
    """
    return "_amp_" in name or name.endswith("amp_s512")


def load_all(include_amp=False):
    runs = {}
    for p in glob.glob(os.path.join(common.METRICS_DIR, "*.json")):
        name = os.path.basename(p)[:-5]
        if name == "analytical_budget" or name.endswith("_repro"):
            # *_repro tags are checkpoint re-creations for the quality eval,
            # not sweep data points -- keep them out of the summary/plots.
            continue
        if not include_amp and is_amp_tag(name):
            continue
        runs[name] = json.load(open(p))
    return runs


def write_precision_summary():
    """Emit a SEPARATE CSV for the *_amp_* precision-regime runs (Result 8).

    Keeps Result 8 analyzable without letting it touch the main sweep.  The
    narrative lives in the hand-authored results/precision_regime.md.
    """
    import csv
    amp = {t: d for t, d in load_all(include_amp=True).items()
           if is_amp_tag(t)}
    if not amp:
        return
    cols = ["tag", "method", "lora_rank", "amp", "status", "model_mem_gb",
            "optimizer_state_gb", "activation_transient_gb",
            "peak_mem_alloc_gb", "peak_mem_reserved_gb", "adapter_bytes",
            "checkpoint_bytes"]
    path = os.path.join(common.RESULTS_DIR, "precision_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for tag in sorted(amp):
            d = amp[tag]
            cfg = d.get("config", {})
            row = [tag, cfg.get("method"), cfg.get("lora_rank"),
                   cfg.get("amp"), d.get("status")]
            row += [g(d, k) for k in cols[5:]]
            w.writerow(row)
    print(f"wrote {path} ({len(amp)} amp runs)")


def g(d, k, default=None):
    return d.get(k, default)


def write_tables(runs):
    import csv
    cols = ["tag", "method", "lora_rank", "seq_len", "batch_size", "status",
            "trainable_params", "trainable_pct", "model_mem_gb",
            "optimizer_state_gb", "activation_transient_gb",
            "peak_mem_alloc_gb", "peak_mem_reserved_gb", "tokens_per_s",
            "samples_per_s", "median_step_ms", "val_loss_before",
            "val_loss_after", "val_ppl_after", "adapter_bytes",
            "checkpoint_bytes"]
    with open(os.path.join(common.RESULTS_DIR, "summary.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for tag in sorted(runs):
            d = runs[tag]
            cfg = d.get("config", {})
            row = [tag, cfg.get("method"), cfg.get("lora_rank"),
                   cfg.get("seq_len"), cfg.get("batch_size"), d.get("status")]
            row += [g(d, k) for k in cols[6:]]
            w.writerow(row)

    lines = ["# LoRA-vs-full sweep summary\n"]
    # headline LoRA vs full at seq512/b4
    lines.append("## Headline: LoRA(r=8) vs full fine-tune (seq 512, batch 4)\n")
    lora = runs.get("A_lora_r8_s512")
    full = runs.get("A_full_s512")
    if lora and full:
        adg = g(lora, "adapter_bytes", 0) / 1024**2
        ckg = g(full, "checkpoint_bytes", 0) / 1024**3
        lines += [
            "| Metric | LoRA r=8 | Full FT | LoRA advantage |",
            "|---|---|---|---|",
            f"| Trainable params | {g(lora,'trainable_params'):,} "
            f"({g(lora,'trainable_pct')}%) | {g(full,'trainable_params'):,} "
            f"(100%) | {g(full,'trainable_params')/max(1,g(lora,'trainable_params')):.0f}x fewer |",
            f"| Optimizer state (AdamW moments) | {g(lora,'optimizer_state_gb')} GB | "
            f"{g(full,'optimizer_state_gb')} GB | "
            f"{g(full,'optimizer_state_gb',0)-g(lora,'optimizer_state_gb',0):.2f} GB less |",
            f"| Peak GPU mem (alloc) | {g(lora,'peak_mem_alloc_gb')} GB | "
            f"{g(full,'peak_mem_alloc_gb')} GB | "
            f"{g(full,'peak_mem_alloc_gb',0)-g(lora,'peak_mem_alloc_gb',0):.2f} GB less |",
            f"| Peak GPU mem (reserved) | {g(lora,'peak_mem_reserved_gb')} GB | "
            f"{g(full,'peak_mem_reserved_gb')} GB | "
            f"{g(full,'peak_mem_reserved_gb',0)-g(lora,'peak_mem_reserved_gb',0):.2f} GB less |",
            f"| Throughput | {g(lora,'tokens_per_s')} tok/s | "
            f"{g(full,'tokens_per_s')} tok/s | "
            f"{100*(g(lora,'tokens_per_s',0)/max(1,g(full,'tokens_per_s',1))-1):+.0f}% |",
            f"| Stored artifact | {adg:.1f} MB (adapter) | {ckg:.3f} GB "
            f"(full ckpt) | {g(full,'checkpoint_bytes',0)/max(1,g(lora,'adapter_bytes',1)):.0f}x smaller |",
            f"| Val loss after | {g(lora,'val_loss_after')} | "
            f"{g(full,'val_loss_after')} | (both from "
            f"{g(lora,'val_loss_before')}) |",
            "",
        ]
    # full sweep table
    lines.append("## All runs\n")
    lines += ["| tag | status | trainable | peak alloc GB | peak resv GB | "
              "opt GB | tok/s | val after | stored |",
              "|---|---|---|---|---|---|---|---|---|"]
    for tag in sorted(runs):
        d = runs[tag]
        stored = ""
        if g(d, "adapter_bytes"):
            stored = f"{g(d,'adapter_bytes')/1024**2:.1f}MB adpt"
        elif g(d, "checkpoint_bytes"):
            stored = f"{g(d,'checkpoint_bytes')/1024**3:.2f}GB ckpt"
        lines.append(
            f"| {tag} | {d.get('status')} | "
            f"{g(d,'trainable_params','-')} | {g(d,'peak_mem_alloc_gb','-')} | "
            f"{g(d,'peak_mem_reserved_gb','-')} | {g(d,'optimizer_state_gb','-')} | "
            f"{g(d,'tokens_per_s','-')} | {g(d,'val_loss_after','-')} | {stored} |")
    with open(os.path.join(common.RESULTS_DIR, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_rank_tradeoff(runs):
    """4-panel: rank vs peak-mem, tok/s, adapter size, val loss.

    seq 512 uses the batch-4 row; seq 1024 uses the batch-1 row (batch 4 at
    seq 1024 OOMs under the 16 GB cap -- see the boundary analysis).  The panel
    titles state the batch used so the comparison is honest.
    """
    ranks = [4, 8, 16, 32]
    def series(seq, tagfmt):
        pk, tp, ad, vl = [], [], [], []
        for r in ranks:
            d = runs.get(tagfmt.format(r=r), {})
            pk.append(g(d, "peak_mem_alloc_gb"))
            tp.append(g(d, "tokens_per_s"))
            ad.append((g(d, "adapter_bytes") or 0) / 1024**2)
            vl.append(g(d, "val_loss_after"))
        return pk, tp, ad, vl
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.2))
    configs = [(512, "A_lora_r{r}_s512", "seq 512 (batch 4)", C_LORA, "o", "-"),
               (1024, "D_lora_r{r}_s1024_b1", "seq 1024 (batch 1)", C_FULL, "s", "--")]
    for seq, tagfmt, lab, col, mk, ls in configs:
        pk, tp, ad, vl = series(seq, tagfmt)
        ax[0, 0].plot(ranks, pk, mk + ls, color=col, label=lab)
        ax[0, 1].plot(ranks, tp, mk + ls, color=col, label=lab)
        ax[1, 1].plot(ranks, vl, mk + ls, color=col, label=lab)
    # adapter size depends on rank only (identical for both seq): one line.
    pk, tp, ad, vl = series(512, "A_lora_r{r}_s512")
    ax[1, 0].plot(ranks, ad, "o-", color=C_LORA,
                  label="adapter (any seq/batch)")
    # full-FT reference lines (visually distinct styles)
    for seq, tag, col, ls in [(512, "A_full_s512", "#333333", ":"),
                              (1024, "D_full_s1024_b1", "#E08214", "-.")]:
        fu = runs.get(tag, {})
        if g(fu, "peak_mem_alloc_gb"):
            lab = f"full FT (seq {seq})"
            ax[0, 0].axhline(g(fu, "peak_mem_alloc_gb"), color=col, ls=ls, label=lab)
            ax[0, 1].axhline(g(fu, "tokens_per_s"), color=col, ls=ls, label=lab)
            ax[1, 1].axhline(g(fu, "val_loss_after"), color=col, ls=ls, label=lab)
    ax[0, 0].set(title="Peak GPU memory vs LoRA rank",
                 xlabel="LoRA rank r", ylabel="peak allocated (GiB)")
    ax[0, 1].set(title="Training throughput vs LoRA rank",
                 xlabel="LoRA rank r", ylabel="tokens / sec")
    ax[1, 0].set(title="Adapter size on disk vs rank",
                 xlabel="LoRA rank r", ylabel="adapter (MB)")
    ax[1, 1].set(title="Validation loss vs LoRA rank",
                 xlabel="LoRA rank r", ylabel="val loss (after)")
    for a in ax.ravel():
        a.set_xticks(ranks)
        a.legend(fontsize=8, framealpha=0.9)
    fig.suptitle("Qwen2.5-0.5B LoRA on OASST1 - rank & sequence-length trade-offs "
                 "(16 GB T4 cap)\nseq-512 series uses batch 4; seq-1024 uses "
                 "batch 1 (batch 4 at seq 1024 exceeds the cap)", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(common.PLOTS_DIR, "fig1_rank_tradeoff.png"),
                bbox_inches="tight")
    plt.close(fig)


def plot_mem_decomposition(runs):
    """Stacked memory decomposition: LoRA r8 vs full at seq512/b4."""
    keys = [("A_lora_r8_s512", "LoRA r=8"), ("A_full_s512", "Full FT")]
    comps = ["model_mem_gb", "optimizer_state_gb", "activation_transient_gb"]
    labels = ["model weights", "optimizer state (AdamW moments)",
              "activations + logits (+ in-flight grads)"]
    colors = ["#4393C3", "#F4A582", "#92C5DE"]
    fig, ax = plt.subplots(figsize=(6.2, 5))
    x = np.arange(len(keys))
    bottom = np.zeros(len(keys))
    for ci, comp in enumerate(comps):
        vals = [g(runs.get(k, {}), comp, 0) or 0 for k, _ in keys]
        ax.bar(x, vals, 0.5, bottom=bottom, label=labels[ci], color=colors[ci])
        for xi, v in enumerate(vals):
            if v > 0.4:
                ax.text(xi, bottom[xi] + v / 2, f"{v:.2f}", ha="center",
                        va="center", fontsize=8.5)
        bottom += np.array(vals)
    ax.axhline(common.T4_MEM_CAP_GB, color=C_FULL, ls="--",
               label=f"16 GiB T4 cap")
    for xi, (k, _) in enumerate(keys):
        tot = g(runs.get(k, {}), "peak_mem_alloc_gb", 0)
        ax.text(xi, bottom[xi] + 0.15, f"{tot:.2f} GiB", ha="center",
                fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in keys])
    ax.set_ylabel("GPU memory (GiB, allocated)")
    ax.set_title("Where the memory goes (seq 512, batch 4)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(common.PLOTS_DIR, "fig2_mem_decomposition.png"),
                bbox_inches="tight")
    plt.close(fig)


def plot_batch_frontier(runs):
    """Peak-memory decomposition & tok/s vs batch size, LoRA vs full (seq 512).

    Left: each bar is one run's peak memory, split into the FIXED part
    (weights + optimizer state, which is what LoRA shrinks) and the
    ACTIVATION+logits part (which both methods pay identically and which
    grows with batch). This makes the argument visible: LoRA removes a
    constant ~1.8 GiB slab at the bottom, while the peak is dominated by
    the activation slab on top -- so the *peak* gap shrinks as batch grows
    even though the fixed saving never changes.
    """
    bs = [1, 2, 4]

    def parts(method):
        pref = "B_lora_r8_s512_b" if method == "lora" else "B_full_s512_b"
        fixed, act, pk = [], [], []
        for b in bs:
            r = runs.get(f"{pref}{b}", {})
            mm = g(r, "model_mem_gb") or 0.0
            op = g(r, "optimizer_state_gb") or 0.0
            p = g(r, "peak_mem_alloc_gb") or 0.0
            fixed.append(mm + op)
            act.append(max(p - mm - op, 0.0))
            pk.append(p)
        return fixed, act, pk

    l_fix, l_act, l_pk = parts("lora")
    f_fix, f_act, f_pk = parts("full")
    tp_l = [g(runs.get(f"B_lora_r8_s512_b{b}", {}), "tokens_per_s") for b in bs]
    tp_f = [g(runs.get(f"B_full_s512_b{b}", {}), "tokens_per_s") for b in bs]

    import numpy as np
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    x = np.arange(len(bs))
    w = 0.38
    C_FIX_L, C_FIX_F = "#9ECAE1", "#FCBBA1"   # light = fixed slab
    # LoRA bars (left of each pair)
    ax[0].bar(x - w / 2, l_fix, w, color=C_FIX_L, edgecolor="white",
              label="LoRA: weights+optimizer (fixed)")
    ax[0].bar(x - w / 2, l_act, w, bottom=l_fix, color=C_LORA, edgecolor="white",
              label="LoRA: activations+logits")
    # Full bars (right of each pair)
    ax[0].bar(x + w / 2, f_fix, w, color=C_FIX_F, edgecolor="white",
              label="Full: weights+optimizer (fixed)")
    ax[0].bar(x + w / 2, f_act, w, bottom=f_fix, color=C_FULL, edgecolor="white",
              label="Full: activations+logits")
    # annotate the shrinking PEAK gap above each pair
    for xi, lp, fp in zip(x, l_pk, f_pk):
        ax[0].annotate(f"peak gap {fp - lp:.2f}",
                       xy=(xi, max(lp, fp) + 0.18), ha="center", va="bottom",
                       fontsize=8, color="#333333")
    # note that the fixed slab difference stays constant across batches
    ax[0].annotate("fixed saving 1.82 GiB\n(batch-independent)",
                   xy=(x[2] - w / 2, l_fix[2]), xytext=(x[1] - 0.15, 8.2),
                   fontsize=8, color="#4D4D4D", ha="center",
                   arrowprops=dict(arrowstyle="->", color="#4D4D4D", lw=0.8))
    ax[0].set(title="Peak-memory decomposition vs batch size (seq 512)",
              xlabel="batch size", ylabel="GPU memory (GiB)")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(bs)
    ax[0].set_ylim(0, max(f_pk) + 2.2)
    ax[0].legend(fontsize=7.5, loc="upper left")

    ax[1].plot(bs, tp_l, "o-", color=C_LORA, label="LoRA r=8")
    ax[1].plot(bs, tp_f, "s-", color=C_FULL, label="Full FT")
    ax[1].set(title="Throughput vs batch size (seq 512)",
              xlabel="batch size", ylabel="tokens / sec")
    ax[1].set_xticks(bs)
    ax[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(common.PLOTS_DIR, "fig3_batch_frontier.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_storage(runs):
    """Storage: adapter (by rank) vs full checkpoint, log scale."""
    ranks = [4, 8, 16, 32]
    ad = [(g(runs.get(f"A_lora_r{r}_s512", {}), "adapter_bytes") or 0) / 1024**2
          for r in ranks]
    ck = g(runs.get("A_full_s512", {}), "checkpoint_bytes", 0) / 1024**2
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    bars = ax.bar([f"LoRA r{r}" for r in ranks], ad, color=[RANK_COLORS[r] for r in ranks])
    ax.bar(["Full ckpt"], [ck], color=C_FULL)
    ax.set_yscale("log")
    ax.set_ylabel("stored artifact (MB, log scale)")
    ax.set_title("Storage footprint: LoRA adapter vs full checkpoint")
    for i, (r, v) in enumerate(zip(ranks, ad)):
        ax.text(i, v * 1.15, f"{v:.1f}MB\n({ck / v:.0f}x)", ha="center",
                fontsize=8)
    ax.text(len(ranks), ck * 1.1, f"{ck:.0f}MB", ha="center", fontsize=8)
    ax.set_ylim(top=ck * 4)
    fig.tight_layout()
    fig.savefig(os.path.join(common.PLOTS_DIR, "fig4_storage.png"),
                bbox_inches="tight")
    plt.close(fig)


def plot_seq_boundary(runs):
    """Seq-length x batch feasibility map under the 16 GB T4 cap.

    Cells show measured peak allocated GiB when the config fit; OOM cells
    (run exceeded the cap) are hatched dark-red, outside the numeric
    colormap, so colour never conflates "high but fits" with "does not fit".
    """
    import matplotlib.patches as mpatches
    seqs = [512, 1024]
    batches = [1, 2, 4, 8]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    cmap = plt.get_cmap("YlGn_r").copy()
    oom_color = "#67001F"
    im = None
    for ai, method in enumerate(["lora", "full"]):
        ax = axes[ai]
        grid = np.full((len(seqs), len(batches)), np.nan)
        text = [["" for _ in batches] for _ in seqs]
        oom_cells = []
        for si, s in enumerate(seqs):
            for bi, b in enumerate(batches):
                d = find_run(runs, method, s, b, rank=8)
                if d is None:
                    text[si][bi] = "not run"
                    continue
                if d.get("status") == "ok":
                    v = d.get("peak_mem_alloc_gb")
                    grid[si, bi] = v
                    text[si][bi] = f"{v:.1f}"
                else:
                    oom_cells.append((si, bi))
                    text[si][bi] = "OOM"
        im = ax.imshow(grid, cmap=cmap, vmin=2, vmax=16, aspect="auto")
        for si, bi in oom_cells:
            ax.add_patch(mpatches.Rectangle(
                (bi - 0.5, si - 0.5), 1, 1, facecolor=oom_color,
                hatch="//", edgecolor="white", lw=0.5))
        ax.set_xticks(range(len(batches)), batches)
        ax.set_yticks(range(len(seqs)), seqs)
        ax.set_xlabel("batch size")
        ax.set_ylabel("sequence length")
        ax.set_title("LoRA r=8" if method == "lora" else "Full FT")
        for si in range(len(seqs)):
            for bi in range(len(batches)):
                ax.text(bi, si, text[si][bi], ha="center", va="center",
                        fontsize=10, fontweight="bold",
                        color="white" if text[si][bi] == "OOM" else "black")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("peak allocated (GiB)")
    fig.suptitle("T4 feasibility: peak allocated GiB under the 16 GiB cap",
                 fontsize=12)
    axes[1].legend(handles=[mpatches.Patch(facecolor=oom_color, hatch="//",
                                           edgecolor="white",
                                           label="OOM (does not fit)")],
                   loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=8,
                   frameon=False)
    fig.savefig(os.path.join(common.PLOTS_DIR, "fig5_t4_feasibility.png"),
                bbox_inches="tight")
    plt.close(fig)


def find_run(runs, method, seq, batch, rank=8):
    """Locate a run across the A/B/C/D tag families by (method, seq, batch).

    Skips grad-checkpointing (E-series) and seed-replicate (F-series) runs so
    the headline plots show the vanilla configuration only.
    """
    for tag, d in runs.items():
        if tag.startswith(("E_", "F_")):
            continue
        c = d.get("config", {})
        if c.get("grad_checkpoint"):
            continue
        if (c.get("method") == method and c.get("seq_len") == seq and
                c.get("batch_size") == batch and
                (method == "full" or c.get("lora_rank") == rank)):
            return d
    return None


def main():
    runs = load_all()
    print(f"loaded {len(runs)} runs")
    write_tables(runs)
    plot_rank_tradeoff(runs)
    plot_mem_decomposition(runs)
    plot_batch_frontier(runs)
    plot_storage(runs)
    plot_seq_boundary(runs)
    write_seed_stats(runs)
    write_precision_summary()
    print("wrote summary.md, summary.csv, and 5 plots to", common.PLOTS_DIR)


def write_seed_stats(runs):
    """Seed-variance table for the headline pair (seeds 42/43/44)."""
    import statistics
    groups = {
        "lora_r8": ["A_lora_r8_s512", "F_lora_r8_s512_seed43",
                    "F_lora_r8_s512_seed44"],
        "full": ["A_full_s512", "F_full_s512_seed43", "F_full_s512_seed44"],
    }
    out = {}
    for name, tags in groups.items():
        vals = [runs[t]["val_loss_after"] for t in tags if t in runs
                and runs[t].get("status") == "ok"]
        toks = [runs[t]["tokens_per_s"] for t in tags if t in runs
                and runs[t].get("status") == "ok"]
        peaks = [runs[t]["peak_mem_alloc_gb"] for t in tags if t in runs
                 and runs[t].get("status") == "ok"]
        if len(vals) < 2:
            continue
        out[name] = {
            "n_seeds": len(vals),
            "val_loss_mean": round(statistics.mean(vals), 4),
            "val_loss_std": round(statistics.stdev(vals), 4),
            "tokens_per_s_mean": round(statistics.mean(toks), 1),
            "tokens_per_s_std": round(statistics.stdev(toks), 1),
            "peak_mem_range_gb": [min(peaks), max(peaks)],
        }
    if out:
        path = os.path.join(common.RESULTS_DIR, "seed_stats.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print("wrote", path)


if __name__ == "__main__":
    main()
