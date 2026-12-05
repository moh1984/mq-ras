"""Figures for the manuscript (static PNG, 300 dpi)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # validated categorical order
MARK = ["o", "s", "^", "D", "v"]
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_robustness():
    d = json.load(open(os.path.join(OUT, "robustness_v2.json")))
    ch = d["channels"]
    xs = list(range(len(ch)))
    labels = ["None" if c == "lossless" else str(c) for c in ch]
    order = ["Standard robust UERD-STC + RS", "+ robust position set", "+ STC exposure cap",
             "MQ-RDM v0.2 (+ multi-QF verification)", "Direct parity, non-adaptive (ablation)"]
    names = ["Standard UERD-STC + RS", "+ robust position set", "+ STC exposure cap",
             "Proposed (+ multi-QF verification)", "Direct parity (non-adaptive)"]
    fig, ax = plt.subplots(figsize=(6.3, 3.9), dpi=300)
    ax.axvspan(2.5, len(ch) - 0.5, color="#f2f2f2", zorder=0)
    ax.text(len(ch) - 0.6, 4, "design range: QF ≥ QF$_{min}$ = 70", color=MUTED, fontsize=7.5, ha="right")
    for i, (k, n) in enumerate(zip(order, names)):
        y = d["summary"][k]["success"]
        lw = 2.4 if i == 3 else 1.4
        ax.plot(xs, y, color=PAL[i], marker=MARK[i], markersize=5, linewidth=lw, label=n,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3 + (i == 3))
    ax.set_xticks(xs, labels)
    ax.set_xlabel("Channel JPEG quality factor (None = no recompression)")
    ax.set_ylabel("Messages fully recovered (%)")
    ax.set_ylim(-3, 103)
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_robustness.png")
    fig.savefig(p)
    print("saved", p)


def fig_security():
    d = json.load(open(os.path.join(OUT, "security_v2.json")))
    R = {r["config"]: r for r in d["results"]}
    pay = [32, 64, 128]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), dpi=300, sharey=True)
    for ax, key, title in zip(axes, ["pe_before_upload", "pe_after_channel"],
                              ["Warden before upload (JPEG QF 70)", "Warden after channel (JPEG QF 75)"]):
        for i, (lab, name) in enumerate([("MQ-RDM v0.2", "Proposed (adaptive STC)"), ("Direct parity", "Direct parity (non-adaptive)")]):
            ys = [R[f"{lab}, {p} B"][key] for p in pay]
            bp = [R[f"{lab}, {p} B"]["bpnzac"] for p in pay]
            ax.plot(bp, ys, color=PAL[[3, 4][i]], marker=MARK[[3, 4][i]], markersize=5, linewidth=2 if i == 0 else 1.4,
                    label=name, markeredgecolor="white", markeredgewidth=0.8)
            if i == 0:
                for x, y, p in zip(bp, ys, pay):
                    ax.annotate(f"{p} B", (x, y), textcoords="offset points", xytext=(0, 7),
                                fontsize=6.5, color=MUTED, ha="center")
        ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle="--")
        ax.text(ax.get_xlim()[0] if False else 0.105, 0.505, "random guessing", fontsize=6.5, color=MUTED)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("Payload (bits per non-zero AC coefficient)")
        style(ax)
    axes[0].set_ylabel("DCTR detection error P$_E$")
    axes[0].set_ylim(0, 0.55)
    axes[0].legend(loc="lower left", frameon=False, fontsize=7)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_security.png")
    fig.savefig(p)
    print("saved", p)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name not in ("pipeline", "comparison", "tradeoff"):
            {"robustness": fig_robustness, "security": fig_security}[name]()


def fig_pipeline():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(6.6, 3.0), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, text, fill="#ffffff", edge=MUTED, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    facecolor=fill, edgecolor=edge, linewidth=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x1, y1, x2, y2, style="-|>", color=MUTED, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=8,
                                     color=color, linewidth=0.9, linestyle=ls,
                                     connectionstyle=f"arc3,rad={rad}"))

    ax.text(0.5, 46.5, "Sender", fontsize=8, color=INK, fontweight="bold")
    ax.text(0.5, 13.5, "Receiver", fontsize=8, color=INK, fontweight="bold")
    y = 30
    box(0.5, y, 13, 9, "message\n+ password")
    box(17, y, 15, 9, "Argon2id +\nAES-256-GCM\n→ Reed–Solomon")
    box(35.5, y, 19, 9, "STC on AC parities\nUERD + overflow costs\nrobust positions, w ≤ w$_{max}$", fill="#fff4dc", edge=PAL[3])
    box(58, y, 13.5, 9, "stego JPEG\nat QF$_{min}$")
    box(75, y, 24, 9, "multi-QF verification:\nsimulate QF ∈ {70,…,95},\nextract every time", fill="#fff4dc", edge=PAL[3])
    for a, b in [(14, 17), (32.5, 35.5), (55, 58), (72, 75)]:
        arrow(a, y + 4.5, b, y + 4.5)
    arrow(87, y + 9.6, 45, y + 9.6, color=PAL[1], ls="--", rad=0.18)
    ax.text(66, 47.6, "fails → mark failing elements wet / double RS parity, re-embed",
            fontsize=6.2, color=PAL[1], ha="center")
    box(33, 16.5, 34, 8, "platform: decompress, then JPEG\nat unknown quality QF$_c$ ≥ QF$_{min}$", fill="#f2f2f2")
    arrow(87, y - 0.4, 67.6, 22)
    ax.text(88.5, 26.5, "passes", fontsize=6.2, color=MUTED)
    y = 2
    box(0.5, y, 17, 9, "received image\n(any format)")
    box(21, y, 21, 9, "block DCT ÷ QF$_{min}$ table\n→ round → parities")
    box(45.5, y, 15, 9, "STC syndrome\n(first m·w$_{max}$)")
    box(64, y, 13, 9, "RS decode")
    box(80.5, y, 18.5, 9, "AES-GCM verify\n→ message / reject")
    arrow(32.6, 19, 9, y + 9.6, rad=0.1)
    for a, b in [(18, 21), (42.5, 45.5), (61, 64), (77.5, 80.5)]:
        arrow(a, y + 4.5, b, y + 4.5)
    fig.tight_layout(pad=0.2)
    p = os.path.join(OUT, "fig_pipeline.png")
    fig.savefig(p)
    print("saved", p)


if "pipeline" in sys.argv[1:]:
    fig_pipeline()


def fig_comparison():
    d = json.load(open(os.path.join(OUT, "comparison_robustness.json")))
    ch = d["channels"]; xs = list(range(len(ch)))
    labels = ["None" if c == "lossless" else str(c) for c in ch]
    order = [("DMAS-matched", "DMAS-style, cover at the channel QF (oracle)", PAL[1], "s", 1.4),
             ("DMAS-fixed70", "DMAS-style, cover QF 70", PAL[4], "v", 1.6),
             ("MQ-RAS", "MQ-RAS (proposed, unknown QF)", PAL[3], "D", 2.4)]
    _gp = os.path.join(OUT, "baseline_gmas_robustness.json")
    gm = json.load(open(_gp)) if os.path.exists(_gp) else None
    sign = None
    _sp = os.path.join(OUT, "sign_robustness.json")
    if os.path.exists(_sp):
        sign = json.load(open(_sp))
    fig, ax = plt.subplots(figsize=(6.3, 4.5), dpi=300)
    ax.axvspan(2.5, len(ch) - 0.5, color="#f2f2f2", zorder=0)
    ax.text(len(ch) - 0.6, 4, "design range: QF ≥ 70", color=MUTED, fontsize=7.5, ha="right")
    for k, name, col, mk, lw in order:
        ax.plot(xs, d["summary"][k], color=col, marker=mk, markersize=5, linewidth=lw, label=name,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3 + (k == "MQ-RAS"))
    if sign is not None:
        sx = [sign["channels"].index(c) if c in sign["channels"] else None for c in d["channels"]]
        ys = [sign["success"][i] if i is not None else None for i in sx]
        xs2 = [x for x, y in zip(xs, ys) if y is not None]; ys2 = [y for y in ys if y is not None]
        ax.plot(xs2, ys2, color=PAL[2], marker="o", markersize=5, linewidth=1.6,
                label="SIGN-based (Qiao-style, unknown QF)", markeredgecolor="white", markeredgewidth=0.8, zorder=4)
    if gm is not None:
        assert gm["channels"] == d["channels"] and gm["n"] == d["n"]
        ax.plot(xs, gm["summary"]["GMAS-style (cover QF 70)"], color="#6a3d9a", marker="^", markersize=5, linewidth=1.6,
                label="GMAS-style, cover QF 70", markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        ax.plot(xs, gm["summary"]["MQ-RAS without verification"], color=PAL[3], marker="D", markersize=3.5, linewidth=1.2,
                linestyle="--", label="MQ-RAS without verification", zorder=4)
    ax.set_xticks(xs, labels)
    ax.set_xlabel("Channel JPEG quality factor (None = no recompression)")
    ax.set_ylabel("Messages fully recovered (%)")
    ax.set_ylim(-3, 103); style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_comparison.png"); fig.savefig(p); print("saved", p)


if "comparison" in sys.argv[1:]:
    fig_comparison()


def fig_tradeoff():
    d = json.load(open(os.path.join(OUT, "band_tradeoff.json")))["points"]
    _gr, _gs = os.path.join(OUT, "baseline_gmas_robustness.json"), os.path.join(OUT, "baseline_gmas_security.json")
    if os.path.exists(_gr) and os.path.exists(_gs):
        gr, gs = json.load(open(_gr)), json.load(open(_gs))
        idx = [gr["channels"].index(q) for q in (70, 72, 75, 78, 80, 85, 90, 95)]
        d = d + [dict(name="GMAS-style, QF 70", rob=min(gr["summary"]["GMAS-style (cover QF 70)"][i] for i in idx),
                      pe=gs["pe_before_upload"], grp="baseline", nimg=gr["n"])]
    colmap = {"ablation": PAL[0], "ours": PAL[3], "baseline": PAL[1]}
    fig, ax = plt.subplots(figsize=(6.0, 4.1), dpi=300)
    ax.axhspan(0.35, 0.55, color="#eef7ee", zorder=0)
    ax.axvspan(95, 101, color="#eef3fa", zorder=0)
    for p in d:
        hero = "max_freq 6" in p["name"]
        ax.scatter(p["rob"], p["pe"], s=150 if hero else 85, color=colmap[p["grp"]],
                   edgecolor="#333" if hero else "white", linewidth=1.6 if hero else 0.9,
                   zorder=5, marker="D" if p["grp"] == "ours" else ("v" if p["grp"] == "baseline" else "o"))
    # labels placed to avoid overlap
    off = {"Direct parity (non-adaptive)": (-8, 8), "MQ-RAS, full band": (-4, 10),
           "MQ-RAS-S (max_freq 8)": (7, -12), "MQ-RAS-S (max_freq 6)": (-10, 11),
           "DMAS/GMAS, fixed QF=70": (8, 2), "SIGN-based (Qiao-style)": (8, 5), "GMAS-style, QF 70": (-10, 8)}
    for p in d:
        dx, dy = off.get(p["name"], (6, 6))
        ax.annotate(p["name"].replace("DMAS/GMAS, fixed QF=70", "DMAS-style, QF 70").replace(" (non-adaptive)", ""),
                    (p["rob"], p["pe"]), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7, color=INK, ha="center" if abs(dx) < 5 else ("left" if dx > 0 else "right"))
    ax.text(97.5, 0.52, "better: robust", color="#2f6f2f", fontsize=7.5, ha="center")
    ax.text(100.8, 0.45, "less\ndetectable", color="#2f6f2f", fontsize=7.5, ha="right", va="center", rotation=90)
    ax.annotate("", xy=(100.5, 0.52), xytext=(90, 0.42),
                arrowprops=dict(arrowstyle="->", color="#9bbf9b", lw=1.4))
    ax.set_xlabel("Robustness: worst message recovery over QF 70–95 (%)")
    ax.set_ylabel("Security: DCTR detection error P$_E$ before upload")
    ax.set_xlim(20, 102); ax.set_ylim(0, 0.55); style(ax)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.text(21, 0.515, "undetectable (P$_E$=0.5)", fontsize=6.8, color=MUTED)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_tradeoff.png"); fig.savefig(p); print("saved", p)


if "tradeoff" in sys.argv[1:]:
    fig_tradeoff()
