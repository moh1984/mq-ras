"""Compare a fresh re-run of the development-set experiments with the committed results.

Usage (from the repository root):
    python verification/compare_rerun.py                     # committed vs. the stored re-run
    python verification/compare_rerun.py ROB.json SEC.json   # committed vs. your own re-run

Produce your own re-run first:
    OUT_TAG=rerun python final_experiments.py robustness   # -> robustness_rerun.json
    OUT_TAG=rerun python final_experiments.py security     # -> security_rerun.json

Each embedding draws a fresh random salt and nonce (AES-GCM requires this), so a
re-run is not bit-for-bit identical. The check is therefore that the figures are
close and that every finding of the paper still holds.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DESIGN = [70, 72, 75, 78, 80, 85, 90, 95]
PROPOSED = "MQ-RDM v0.2 (+ multi-QF verification)"
LADDER = ["Standard robust UERD-STC + RS", "+ robust position set", "+ STC exposure cap", PROPOSED]


def load(path):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def worst(summary, channels, name):
    return min(summary[name]["success"][channels.index(q)] for q in DESIGN)


def robustness(committed, rerun):
    ch = committed["channels"]
    assert ch == rerun["channels"], "channel lists differ"
    print(f"ROBUSTNESS  ({committed['n_covers']} committed covers, {rerun['n_covers']} re-run covers)")
    print(f"{'method':42s} {'worst QF70-95':>20s} {'max |diff|':>11s}")
    biggest = 0.0
    for name in committed["summary"]:
        a = committed["summary"][name]["success"]
        b = rerun["summary"][name]["success"]
        d = max(abs(x - y) for x, y in zip(a, b))
        biggest = max(biggest, d)
        wa, wb = worst(committed["summary"], ch, name), worst(rerun["summary"], ch, name)
        print(f"{name:42s} {wa:8.1f} -> {wb:6.1f} %  {d:8.2f} pp")
    checks = []
    for label, res in (("committed", committed), ("re-run", rerun)):
        w = [worst(res["summary"], ch, n) for n in LADDER]
        checks.append((f"{label}: each ladder step raises the worst case", all(x < y for x, y in zip(w, w[1:]))))
        checks.append((f"{label}: standard scheme collapses at QF 75 (< 20%)",
                       res["summary"][LADDER[0]]["success"][ch.index(75)] < 20))
    return biggest, checks


def security(committed, rerun):
    a = {r["config"]: r for r in committed["results"]}
    b = {r["config"]: r for r in rerun["results"]}
    print(f"\nSECURITY  (DCTR, {committed['n_covers']} covers)")
    print(f"{'configuration':32s} {'P_E before upload':>20s} {'P_E after channel':>20s}")
    fmt = lambda v: "   -  " if v is None else f"{v:6.3f}"
    biggest = 0.0
    for k in a:
        x, y = a[k], b[k]
        for key in ("pe_before_upload", "pe_after_channel"):
            if x.get(key) is not None:
                biggest = max(biggest, abs(x[key] - y[key]))
        print(f"{k:32s} {fmt(x.get('pe_before_upload'))} -> {fmt(y.get('pe_before_upload'))}"
              f"     {fmt(x.get('pe_after_channel'))} -> {fmt(y.get('pe_after_channel'))}")
    checks = []
    for label, res in (("committed", a), ("re-run", b)):
        checks.append((f"{label}: sanity configuration detected (P_E < 0.05)",
                       res["Sanity: random ±1 on 10% of AC"]["pe_before_upload"] < 0.05))
        checks.append((f"{label}: adaptive MQ-RAS less detectable than direct parity at 32/64/128 B",
                       all(res[f"MQ-RDM v0.2, {p} B"]["pe_before_upload"] > res[f"Direct parity, {p} B"]["pe_before_upload"]
                           for p in (32, 64, 128))))
    return biggest, checks


def main():
    rob_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "robustness_v2_rerun.json")
    sec_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "security_v2_rerun.json")
    rob_dev, rob_checks = robustness(load(os.path.join(ROOT, "robustness_v2.json")), load(rob_path))
    sec_dev, sec_checks = security(load(os.path.join(ROOT, "security_v2.json")), load(sec_path))
    print(f"\nLargest deviation: {rob_dev:.2f} percentage points in recovery, {sec_dev:.3f} in P_E")
    print("\nFindings:")
    ok = True
    for text, passed in rob_checks + sec_checks:
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {text}")
    print("\nAll findings reproduced." if ok else "\nSome findings did not reproduce.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
