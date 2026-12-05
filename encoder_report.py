"""Tables + figure for the encoder-shift experiment (reads encoder_robustness.json)."""
import json
import os
import sys

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(OUT, "encoder_robustness.json")))
S = D["summary"]
QT = D["test_qfs"]
NAMES = {"pil": "Pillow/IJG", "moz2": "mozjpeg MS-SSIM tbl", "moz3t": "mozjpeg default (trellis)",
         "6b": "libjpeg 6b", "turbo-float": "turbo float-DCT", "moz0t": "IJG tbl + trellis",
         "moz1": "flat tbl", "moz4": "PSNR-HVS tbl", "moz4t": "PSNR-HVS tbl + trellis", "moz5": "Klein tbl",
         "moz6": "Watson tbl", "moz6t": "Watson tbl + trellis", "moz7": "Ahumada tbl", "moz8": "Peterson tbl"}


def table(subset):
    vs = list(S)
    print(f"\n### worst-case recovery over QF {QT[0]}-{QT[-1]} (%), subset = {subset}  (* = in verification loop)")
    print("| channel | " + " | ".join(vs) + " |")
    print("|---|" + "---|" * len(vs))
    for e in D["test_encoders"]:
        cells = []
        for v in vs:
            t = S[v]["per_encoder"][subset][e]
            cells.append("—" if t is None else f"{t['worst']:.1f}{'*' if e in S[v]['in_loop'] else ''}")
        print(f"| {NAMES[e]} | " + " | ".join(cells) + " |")
    for key, lab in (("verified_pct", "covers verified (sendable) %"), ("nsym_mean", "mean RS parity bytes"),
                     ("changes", "mean coefficient changes"), ("psnr_cover_jpeg", "PSNR cover JPEG (dB)"),
                     ("psnr_stego", "PSNR stego (dB)")):
        print(f"| {lab} | " + " | ".join(f"{S[v][key]:.1f}" for v in vs) + " |")
    fmt = lambda x: "—" if x is None else f"{x:.1f}"
    print(f"| held-out worst | " + " | ".join(fmt(S[v]['held_out_worst_' + subset]) for v in vs) + " |")
    print(f"| held-out mean | " + " | ".join(fmt(S[v]['held_out_mean_' + subset]) for v in vs) + " |")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    held = [e for e in D["test_encoders"] if e not in ("pil", "moz2", "moz3t")]
    vs = [v for v in S if S[v]["verified_pct"] > 0]          # MQ-RAS-E has no sendable stego
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(held)); w = 0.8 / len(vs)
    for i, v in enumerate(vs):
        ax.bar(x + (i - (len(vs) - 1) / 2) * w, [S[v]["per_encoder"]["verified_only"][e]["worst"] for e in held], w,
               label=f"{v} ({S[v]['verified_pct']:.0f}% of covers sendable)")
    ax.set_xticks(x); ax.set_xticklabels([NAMES[e] for e in held], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("worst-case recovery, QF 70–95 (%)"); ax.set_ylim(0, 118)
    ax.set_title("Encoders NOT used in any verification loop (verified stegos only; MQ-RAS-E: 0% verifiable)", fontsize=9)
    ax.legend(fontsize=8, ncol=3, loc="upper center", frameon=False)
    ax.set_yticks(range(0, 101, 20)); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_encoder_shift.png"), dpi=200)


if __name__ == "__main__":
    print(f"n covers = {D['n_covers']}")
    table("all")
    table("verified_only")
    figure()
