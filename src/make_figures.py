#!/usr/bin/env python3
"""Figures for the paper, from the experiment logs in experiments/.

Colours are the validated categorical slots of the data-viz reference palette, assigned in
fixed order and never cycled; every chart carries direct labels so identity is not colour
alone, grid and axes are recessive, and no chart has two y-scales.  Output is vector PDF for
LaTeX.

    python src/make_figures.py
"""
import json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e2e1dc"
OUT = "paper/fig"

plt.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9.5,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.7,
    "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})


def rows(name):
    with open(f"experiments/{name}") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def finish(ax, grid="y"):
    ax.grid(axis=grid, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- fig 1: budget vs depth
def fig_budget_depth():
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    # Read from the log, at the same six-record pooling as tab:probebudget. This curve
    # used to be a hardcoded list whose peak was 6.8% of D where the table's is 13.1%,
    # so the figure contradicted the table the text says it draws.
    arc = sorted((r for r in rows("e7b_budget_depth.jsonl")
                  if r.get("part") == "budget_depth"), key=lambda r: r["block"])
    ax.plot([r["rel"] for r in arc], [r["r950"] / r["D"] for r in arc],
            color=C[0], lw=2, zorder=3)
    ax.annotate("ARC fine-tune\n(converged, 264-token vocab)",
                xy=(arc[-1]["rel"], arc[-1]["r950"] / arc[-1]["D"]),
                xytext=(0.52, 0.055), color=C[0], fontsize=7.6, ha="left",
                arrowprops=dict(arrowstyle="-", color=C[0], lw=0.7))
    w = rows("e8_width.jsonl")
    for i, mid in enumerate(["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"]):
        pts = sorted([r for r in w if r["model"] == mid], key=lambda r: r["rel_depth"])
        ax.plot([r["rel_depth"] for r in pts], [r["frac95"] for r in pts],
                color=C[i + 1], lw=2, marker="o", ms=5, zorder=3)
        ax.text(pts[-1]["rel_depth"] + 0.012, pts[-1]["frac95"],
                mid.split("/")[-1] + f"  (D={pts[-1]['D']})", color=C[i + 1],
                fontsize=7.6, va="center")
    g = [r for r in rows("e7_breadth.jsonl") if r.get("part") == "budget"]
    gs = sorted(g, key=lambda r: r["rel"])
    ax.plot([r["rel"] for r in gs], [r["r95"] / r["D"] for r in gs],
            color=C[3], lw=2, marker="s", ms=4.5, zorder=3)
    ax.text(gs[-1]["rel"] + 0.012, gs[-1]["r95"] / gs[-1]["D"], "GPT-2  (D=768)",
            color=C[3], fontsize=7.6, va="center")
    ax.set_xlabel("relative depth of the site  (0 = first block, 1 = last)")
    ax.set_ylabel("probe directions for 95% of the\ngradient energy, as a fraction of $D$")
    ax.set_ylim(0, 0.78); ax.set_xlim(0, 1.34)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=":")
    finish(ax)
    fig.savefig(f"{OUT}/budget_depth.pdf"); plt.close(fig)


# ------------------------------------------------------------- fig 2: precision windows
def fig_precision():
    d = rows("e3_precision.jsonl")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, (key, title) in zip(axes, [("cos_one", "one-sided differences"),
                                       ("cos_cen", "central differences")]):
        for i, dt in enumerate(["bf16", "fp16", "fp32"]):
            pts = sorted([r for r in d if r["dtype"] == dt], key=lambda r: r["sigma"])
            ax.plot([r["sigma"] for r in pts], [max(r[key], -0.08) for r in pts],
                    color=C[i], lw=1.9, marker="o", ms=3.4, zorder=3, label=dt)
        ax.axhspan(0.99, 1.02, color=C[2], alpha=0.10, zorder=1)
        ax.axhline(0.99, color=C[2], lw=0.8, ls="--", zorder=2)
        ax.axvline(0.01, color=MUTED, lw=0.8, ls=":", zorder=2)
        ax.set_xscale("log"); ax.set_xlabel(r"probe step $\sigma$  (units of rms $x$)")
        ax.set_title(title, color=INK2)
        ax.set_ylim(-0.12, 1.06)
        finish(ax, grid="both")
    axes[0].set_ylabel(r"$\cos$ against autograd")
    axes[0].text(0.011, 0.14, "conventional\n$\\sigma=0.01$", fontsize=7, color=INK2, ha="left")
    axes[0].text(3.4e-5, 0.885, "usable ($\\cos>0.99$)", fontsize=7, color="#157a56")
    axes[1].legend(frameon=False, loc="lower right", title="working precision",
                   title_fontsize=7.5)
    fig.savefig(f"{OUT}/precision.pdf"); plt.close(fig)


# ------------------------------------------------- fig 3: budget vs data predictability
def fig_entropy():
    d = [r for r in rows("e8b_entropy.jsonl") if r["block"] == 26]
    order = ["diverse prose", "self-repeating prose", "periodic tokens", "constant token"]
    d = sorted(d, key=lambda r: order.index(r["condition"]))
    fig, ax = plt.subplots(figsize=(4.9, 2.5))
    ys = range(len(d))[::-1]
    bars = ax.barh(list(ys), [r["r95"] for r in d], color=C[0], height=0.62, zorder=3)
    for y, r in zip(ys, d):
        ax.text(r["r95"] + 9, y, f"{r['r95']}   ({r['r95']/r['D']:.1%} of $D$)",
                va="center", fontsize=7.8, color=INK)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([f"{r['condition']}\n$H$={r['entropy']:.2f} nats, "
                        f"loss {r['loss']:.2f}" for r in d], fontsize=7.6)
    ax.set_xlabel("probe directions for 95% of the energy  (block 26, $D=1024$)")
    ax.set_xlim(0, 640)
    finish(ax, grid="x")
    ax.annotate("highest entropy,\nsmallest budget:\nidentical positions give\nidentical residuals",
                xy=(d[-1]["r95"] + 4, 0), xytext=(205, 0.50), fontsize=7, color=INK2,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.7))
    fig.savefig(f"{OUT}/entropy.pdf"); plt.close(fig)


# -------------------------------------------------------- fig 4: descent vs probe cost
def fig_descent_cost():
    d = {r["policy"]: r for r in rows("e5_allocate.jsonl")}
    order = ["full", "uniform", "qmatched", "costaware", "random"]
    label = {"full": "full cycle ($r=D$ everywhere)", "uniform": "uniform $r{=}32$",
             "qmatched": "$r@95\\%$ per site", "costaware": "cost-aware allocation",
             "random": "random rows (matched cost)"}
    col = {p_: (C[5] if p_ == "costaware" else C[7] if p_ == "random" else C[0])
           for p_ in order}
    ys = list(range(len(order)))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.10})
    ax = axes[0]
    for y, p_ in zip(ys, order):
        v = d[p_]["cost_pct"]
        ax.plot([1.6, v], [y, y], color=col[p_], lw=1.6, alpha=0.30, zorder=2)
        ax.scatter(v, y, s=62, color=col[p_], zorder=4, edgecolor="white", linewidth=1.0)
        ax.text(v * 1.28, y, f"{v:.2f}%", va="center", fontsize=7.6, color=INK)
    ax.set_xscale("log"); ax.set_xlim(1.6, 900)
    ax.set_xlabel("probe cost, % of a full cycle\nat every site  (log scale)")
    ax.set_yticks(ys); ax.set_yticklabels([label[p_] for p_ in order], fontsize=7.8)
    finish(ax, grid="x")
    ax = axes[1]
    for y, p_ in zip(ys, order):
        v = d[p_]["pct_descent"]
        ax.barh(y, v, color=col[p_], height=0.52, zorder=3)
        ax.text(v + 3, y, f"{v:.1f}%", va="center", fontsize=7.6, color=INK)
    ax.axvline(100, color=MUTED, lw=0.7, ls=":")
    ax.set_xlim(0, 143); ax.set_xlabel("realized loss decrease,\n% of the full cycle")
    finish(ax, grid="x")
    fig.savefig(f"{OUT}/descent_cost.pdf"); plt.close(fig)


# ------------------------------------------------------- fig 5: memory / compute Pareto
def fig_pareto():
    d = {r["config"]: r for r in rows("e6_pareto.jsonl")}
    spec = [("bp-full-gpu", "backprop, all 441M (AdamW on GPU)"),
            ("bp-full-cpu", "backprop, all 441M (AdamW offloaded)"),
            ("bp-lora",     "backprop, LoRA r=32"),
            ("bp-all-dp",   "backprop, all 28 down_proj"),
            ("bp-all-dp-ckpt", "backprop, all 28 + grad checkpointing"),
            ("bp-top2",     "backprop, top-2 down_proj"),
            ("fwd-full",    "forward-only, full cycle (top site)"),
            ("fwd-budget",  "forward-only, r=32 (top site)"),
            ("fwd-all-dp",  "forward-only, r=32 at all 28 sites")]
    ys = list(range(len(spec)))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True,
                             gridspec_kw={"wspace": 0.09})
    for ax, key, xlab, xmax in (
            (axes[0], "peak_vram_gb", "peak VRAM (GB)", 11.4),
            (axes[1], "sec_per_step", "seconds per optimizer step\n(872-token sequence, log scale)", None)):
        for y, (cfg, lab) in zip(ys, spec):
            v = d[cfg][key]
            c = C[2] if cfg.startswith("fwd") else C[1]
            if key == "peak_vram_gb":
                ax.barh(y, v, color=c, height=0.56, zorder=3)
                ax.text(v + 0.22, y, f"{v:.2f}", va="center", fontsize=7.5, color=INK)
            else:
                ax.plot([0.22, v], [y, y], color=c, lw=1.6, alpha=0.30, zorder=2)
                ax.scatter(v, y, s=58, color=c, zorder=4, edgecolor="white", linewidth=1.0,
                           marker="D" if cfg.startswith("fwd") else "o")
                ax.text(v * 1.32, y, f"{v:.2f}", va="center", fontsize=7.5, color=INK)
        ax.set_xlabel(xlab)
        if xmax:
            ax.set_xlim(0, xmax)
        else:
            ax.set_xscale("log"); ax.set_xlim(0.22, 420)
        finish(ax, grid="x")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([lab for _, lab in spec], fontsize=7.6)
    for y, (cfg, _) in zip(ys, spec):
        axes[0].get_yticklabels()[len(spec) - 1 - y].set_color(
            C[2] if cfg.startswith("fwd") else INK2)
    for ax_ in axes:
        ax_.axhline(2.5, color=GRID, lw=0.8)
    fig.savefig(f"{OUT}/pareto.pdf"); plt.close(fig)


# ------------------------------------------------------------------- fig 6: no drift
def fig_drift():
    d = rows("e2_drift.jsonl")
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for i, r in enumerate([32, 16, 8]):
        ax.plot([x["step"] for x in d], [x[f"cap_V0_r{r}"] for x in d],
                color=C[i], lw=1.9, marker="o", ms=3.2, zorder=3)
        ax.text(23.6, d[-1][f"cap_V0_r{r}"], f" $r$={r}", color=C[i], fontsize=7.8,
                va="center")
        ax.plot([x["step"] for x in d], [x[f"self_r{r}"] for x in d],
                color=C[i], lw=1.0, ls="--", alpha=0.55, zorder=2)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("energy captured\nby the subspace")
    ax.set_ylim(0.44, 1.05); ax.set_xlim(-0.6, 26.4)
    ax.text(0.4, 0.52, "solid: subspace fitted once at step 0\ndashed: refitted at every step",
            fontsize=7.2, color=INK2)
    finish(ax)
    fig.savefig(f"{OUT}/drift.pdf"); plt.close(fig)


# ------------------------------------------------- fig 7: probes vs the workaround
def fig_nondiff():
    """probe/STE descent against how coarse the non-differentiable component is.

    The binarisation point is NOT the 2-level member of this sweep: it is a different
    component (sign-based, its own scale factor) measured in a separate experiment with a
    different step count.  It is drawn apart from the curve for that reason."""
    import json
    lv = sorted((json.loads(l) for l in open("experiments/e18_levels.jsonl")),
                key=lambda r: r["levels"])
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    xs = [r["levels"] for r in lv]
    ys = [r["pct"] for r in lv]
    ax.axhline(100, color=MUTED, lw=0.9, ls=":", zorder=2)
    ax.text(2.0, 104, "parity", fontsize=7.2, color=INK2, ha="left")
    ax.plot(xs, ys, color=C[0], lw=2, marker="o", ms=5, zorder=3,
            label="uniform quantiser (one sweep)")
    ax.scatter([2.0], [144], s=96, color=C[5], marker="D", zorder=4,
               edgecolor="white", linewidth=1.2, label="binarisation (separate experiment)")
    ax.annotate("trough at $s/\\Delta \\approx 0.8$:\nSTE already near-exact,\nprobe not yet resolving",
                xy=(16, 44), xytext=(17.5, 150), fontsize=7.2, color=INK2, ha="left",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8,
                                connectionstyle="arc3,rad=-0.25"))
    ax.annotate("probes win by measuring\nthe real objective", xy=(4, 182),
                xytext=(2.4, 95), fontsize=7.2, color=INK2,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels([2, 4, 8, 16, 32, 64])
    ax.set_xlabel("quantisation levels   (coarser $\\leftarrow$      $\\rightarrow$ finer)")
    ax.set_ylabel("probe descent,\n% of a straight-through estimator")
    ax.set_ylim(0, 215); ax.set_xlim(1.65, 95)
    ax.legend(frameon=False, loc="upper right", fontsize=7.4)
    finish(ax, grid="both")
    fig.savefig(f"{OUT}/nondiff.pdf"); plt.close(fig)


# ------------------------------------------------- fig 8: the cost unit is not a constant
def fig_costunit():
    """Measured refresh-step cost against two cost models, across trained depth.

    Both models are one or two constants fitted to measurements; the block-unit model
    charges the LM head as a full transformer block and the head-aware model does not.
    They are separated by 2x at depth 8, which is where the test was run.  Log y, because
    the range is 3 minutes to 14 hours; one axis, as always.
    """
    import io, contextlib, importlib.util as ilu
    sp = ilu.spec_from_file_location("e23", "src/e23_costmodel.py")
    m = ilu.module_from_spec(sp)
    with contextlib.redirect_stdout(io.StringIO()):
        sp.loader.exec_module(m)
    meas = {n: m.MEAS[n][0] / 60 for n in (2, 4, 8)}          # minutes
    sd8 = m.SD8[0] / 60                                        # top-8 seed spread
    xs = [2, 4, 8, 16, 28]
    bu = [1024 * m.units(n) * m.K / 60 for n in xs]
    ha = [1024 * m.AL * (m.blocks(n) + m.H * n) / 60 for n in xs]

    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    finish(ax, grid="both")
    ax.plot(xs, bu, "-", color=C[1], lw=2, zorder=2)
    ax.plot(xs, ha, "-", color=C[2], lw=2, zorder=2)
    ax.errorbar([8], [meas[8]], yerr=[sd8], fmt="none", ecolor=C[0], elinewidth=1.6,
                capsize=3, zorder=3)
    ax.plot(list(meas), list(meas.values()), "o", color=C[0], ms=7, zorder=4,
            markeredgecolor="white", markeredgewidth=1.6)

    ax.annotate("measured", (4, meas[4]), textcoords="offset points", xytext=(9, -13),
                color=C[0], fontsize=8.2, fontweight="bold")
    ax.annotate("head-aware unit", (16, ha[3]), textcoords="offset points", xytext=(-6, 9),
                color=C[2], fontsize=8.2, ha="right")
    ax.annotate("block-unit model\n(head = one block)", (16, bu[3]),
                textcoords="offset points", xytext=(4, -24), color=C[1], fontsize=8.2)
    # the out-of-sample test, and where the two models end up
    ax.annotate("tested here\n($n{=}2$ seeds)", (8, meas[8]), textcoords="offset points",
                xytext=(-12, 16), color=INK, fontsize=7.8, ha="right",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7,
                                shrinkA=0, shrinkB=4))
    ax.annotate(f"{ha[-1]:.0f} min", (28, ha[-1]), textcoords="offset points",
                xytext=(6, -2), color=C[2], fontsize=8.2, fontweight="bold")
    ax.annotate(f"{bu[-1]:.0f} min", (28, bu[-1]), textcoords="offset points",
                xytext=(6, -2), color=C[1], fontsize=8.2)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(xs); ax.set_xticklabels(xs)
    ax.set_yticks([3, 10, 30, 100, 300, 1000])
    ax.set_yticklabels(["3", "10", "30", "100", "300", "1,000"])
    ax.set_xlim(1.8, 44); ax.set_ylim(2.2, 1500)
    ax.set_xlabel("trained sites (top $n$ blocks)")
    ax.set_ylabel("one full-cycle step (minutes)")
    fig.savefig(f"{OUT}/costunit.pdf"); plt.close(fig)


# ------------------------------------------------- fig 9: what a probe measures
def fig_probechain():
    """Schematic of one probe cycle at an activation site, read in the order of the numbers.

    Not a data chart -- a diagram -- so it carries no scale.  The top row is the forward pass,
    left to right; the bottom row is what replaces the backward pass, right to left, ending at
    the weights of the block that writes into the site.
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(6.5, 2.75))
    ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")
    BLUE, ORANGE, GREEN = C[0], C[1], C[2]

    def box(x, y, w, h, title, body=None, fc="white", ec=MUTED, tc=INK, fs=7.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.5,rounding_size=1.2",
                     facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=2))
        if body is None:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs,
                    color=tc, zorder=3, linespacing=1.35)
        else:
            ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=fs,
                    color=tc, zorder=3, fontweight="bold")
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=fs,
                    color=tc, zorder=3)

    def arrow(x0, y0, x1, y1, color=MUTED, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                     mutation_scale=9, color=color, linewidth=1.0, zorder=1,
                     shrinkA=1.5, shrinkB=1.5, linestyle=ls))

    # ---- top row: the forward pass, left to right
    ax.text(0.5, 45.5, "forward pass", fontsize=7.0, color=INK2, ha="left", va="center",
            fontstyle="italic")
    T, H = 31, 11
    box(1, T, 9, H, "tokens")
    box(13.5, T, 19, H, "blocks $0, \\ldots, b$", "run once", fc="#f4f4f1")
    box(36, T, 14, H, "site $b$", "activation $x$", fc="#eaf2fc", ec=BLUE, tc=BLUE)
    box(53.5, T, 32.5, H, "blocks $b{+}1, \\ldots, L{-}1$ and readout", "re-run twice per probe",
        fc="#fdeee6", ec=ORANGE, tc=ORANGE, fs=6.7)
    box(89.5, T, 9.5, H, "loss $\\mathcal{L}$")
    for a_, b_ in ((10, 13.5), (32.5, 36), (50, 53.5), (86, 89.5)):
        arrow(a_, T + H / 2, b_, T + H / 2)

    # ---- step 1: the perturbation enters at the site
    box(11, 48.5, 64, 6.0,
        "1  for each probe $i = 1, \\ldots, D$:  set $x$ to $x + s h_i$, then to $x - s h_i$",
        fc="#eaf2fc", ec=BLUE, tc=BLUE, fs=7.2)
    arrow(43, 48.5, 43, T + H, color=BLUE)

    # ---- bottom row: what replaces the backward pass, right to left
    ax.text(99.5, 1.0, "no backward pass: only loss values are read", fontsize=7.0,
            color=INK2, ha="right", va="center", fontstyle="italic")
    B, HB = 5, 13
    box(64, B, 35, HB, "2  loss difference",
        "$d_i = [\\mathcal{L}(x + s h_i) - \\mathcal{L}(x - s h_i)]\\,/\\,2s$",
        fc="#fdeee6", ec=ORANGE, tc=ORANGE)
    box(34, B, 25, HB, "3  decode", "$g = \\frac{1}{D} H'^{\\top} d = \\nabla_x \\mathcal{L}$",
        fc="#e8f6f0", ec=GREEN, tc=GREEN)
    box(1, B, 28, HB, "4  weight gradient",
        "$\\partial \\mathcal{L} / \\partial W = \\sum_p g_p \\,(x^{\\mathrm{in}}_p)^{\\top}$",
        fc="#e8f6f0", ec=GREEN, tc=GREEN)
    arrow(94.25, T, 94.25, B + HB, color=ORANGE)
    arrow(64, B + HB / 2, 59, B + HB / 2)
    arrow(34, B + HB / 2, 29, B + HB / 2)
    # the cached module input comes from the unperturbed pass through the trained block
    arrow(18, T, 18, B + HB, color=INK2, ls=(0, (3, 2)))
    ax.text(19.5, (T + B + HB) / 2, "cached input $x^{\\mathrm{in}}$\nof the trained matrix $W$",
            fontsize=7.0, color=INK2, ha="left", va="center", linespacing=1.3)
    ax.text(92.8, (T + B + HB) / 2, "two loss values\nper probe", fontsize=7.0, color=ORANGE,
            ha="right", va="center", linespacing=1.3)
    fig.savefig(f"{OUT}/probechain.pdf"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    # fig_entropy, fig_descent_cost, fig_pareto, fig_nondiff and fig_costunit are no longer in
    # the paper; the functions are kept so the plots can still be drawn.
    for fn in (fig_budget_depth, fig_precision, fig_drift, fig_probechain):
        fn(); print(f"ok  {fn.__name__}")
    print("\n".join(f"  {f}" for f in sorted(os.listdir(OUT))))
