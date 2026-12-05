"""
Encoder-shift experiment (v2.1).

Question: does MQ-RAS's robustness survive JPEG encoders that are NOT the one
used inside its verification loop?  Three variants, same covers and messages:

  MQ-RAS     paper version: IJG cover grid, verification with Pillow only
  MQ-RAS-E   IJG cover grid, verification with Pillow AND mozjpeg (default:
             ImageMagick tables + trellis), QF 70..95
  MQ-RAS-T   cover grid = element-wise maximum of the QF_min tables of three
             families (IJG, mozjpeg MS-SSIM, mozjpeg ImageMagick) + verification
             with Pillow, mozjpeg-MS-SSIM and mozjpeg default, QF 70..95
  MQ-RAS-T6  as MQ-RAS-T with a tighter STC exposure cap (w_max = 6)

Every variant is tested on IN-LOOP channels (encoder used in its verification)
and on HELD-OUT channels: other libraries, other table families and other
trellis settings, at QF 70..95 including the unseen 72 and 78.

  python encoder_experiment.py [n_covers]      -> encoder_robustness.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import channels as CH
import mqrdm_jpeg as J
from steganalysis import cover_set

OUT = os.path.dirname(os.path.abspath(__file__))
QV = (70, 75, 80, 85, 90, 95)
QT = (70, 72, 75, 78, 80, 85, 90, 95)

VARIANTS = {
    "MQ-RAS": J.JParams(strict=False),
    "MQ-RAS-E": J.JParams(strict=False, verify_channels=(("pil", None),)
                          + tuple((e, q) for e in ("pil", "moz3t") for q in QV)),
    "MQ-RAS-T": J.JParams(strict=False, cover_families=("ijg", "moz2", "moz3"),
                          verify_channels=(("pil", None),)
                          + tuple((e, q) for e in ("pil", "moz2", "moz3t") for q in QV)),
}
VARIANTS["MQ-RAS-T6"] = J.JParams(**{**VARIANTS["MQ-RAS-T"].__dict__, "w_max": 6})
IN_LOOP = {"MQ-RAS": ["pil"], "MQ-RAS-E": ["pil", "moz3t"], "MQ-RAS-T": ["pil", "moz2", "moz3t"],
           "MQ-RAS-T6": ["pil", "moz2", "moz3t"]}
TEST_ENCODERS = ["pil", "moz2", "moz3t",                                    # in-loop for some variants
                 "6b", "turbo-float", "moz0t",                               # IJG tables, other coders / trellis
                 "moz1", "moz4", "moz4t", "moz5", "moz6", "moz6t", "moz7", "moz8"]   # other table families
HELD_OUT_ALL = ["6b", "turbo-float", "moz0t", "moz1", "moz4", "moz4t", "moz5", "moz6", "moz6t", "moz7", "moz8"]

COVERS, _ = cover_set()


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def _one(k):
    msg = np.random.default_rng(31_000 + k).bytes(64)
    pw = f"enc{k}"
    out = {}
    for name, p in VARIANTS.items():
        t0 = time.time()
        st, cj, info = J.embed(COVERS[k], msg, pw, p)
        ok = {e: [int(J.extract(CH.channel(st, e, q), pw, p) == msg) for q in QT] for e in TEST_ENCODERS}
        out[name] = dict(verified=info["verified"], nsym=info["nsym"], changes=info["changes"],
                         bpnzac=info["bpnzac"], psnr_stego=psnr(J.decode(st), COVERS[k]),
                         psnr_cover_jpeg=psnr(J.decode(cj), COVERS[k]), ok=ok, seconds=time.time() - t0)
    return k, out


def wilson(s, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = s / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]


def summarise(per):
    S = {}
    for name in VARIANTS:
        rows = [per[k][name] for k in sorted(per)]
        ver = np.array([r["verified"] for r in rows], bool)
        held = [e for e in HELD_OUT_ALL if e not in IN_LOOP[name]]
        d = dict(n=len(rows), verified_pct=100 * ver.mean(), nsym_mean=float(np.mean([r["nsym"] for r in rows])),
                 changes=float(np.mean([r["changes"] for r in rows])), bpnzac=float(np.mean([r["bpnzac"] for r in rows])),
                 psnr_stego=float(np.mean([r["psnr_stego"] for r in rows])),
                 psnr_cover_jpeg=float(np.mean([r["psnr_cover_jpeg"] for r in rows])),
                 in_loop=IN_LOOP[name], held_out=held, per_encoder={})
        for subset, mask in (("all", np.ones(len(rows), bool)), ("verified_only", ver)):
            enc_tab = {}
            for e in TEST_ENCODERS:
                M = np.array([rows[i]["ok"][e] for i in range(len(rows)) if mask[i]])
                if M.size == 0:
                    enc_tab[e] = None
                    continue
                enc_tab[e] = dict(per_qf=[100 * x for x in M.mean(0)], worst=float(100 * M.mean(0).min()),
                                  worst_ci=wilson(int(M.sum(0).min()), M.shape[0]))
            d["per_encoder"][subset] = enc_tab
            hv = [enc_tab[e]["worst"] for e in held if enc_tab[e] is not None]
            allq = [x for e in held if enc_tab[e] is not None for x in enc_tab[e]["per_qf"]]
            d[f"held_out_worst_{subset}"] = min(hv) if hv else None
            d[f"held_out_mean_{subset}"] = float(np.mean(allq)) if allq else None
        S[name] = d
    return S


def main(n=96):
    idx = list(range(0, len(COVERS), 8))[:n]
    part = os.path.join(OUT, "encoder_robustness_partial.jsonl")
    per = {}
    if os.path.exists(part):
        for line in open(part):
            k, o = json.loads(line); per[k] = o
    todo = [k for k in idx if k not in per]
    t0 = time.time()
    with Pool(2) as pool, open(part, "a") as f:
        for i, (k, o) in enumerate(pool.imap_unordered(_one, todo)):
            per[k] = o; f.write(json.dumps([k, o]) + "\n"); f.flush()
            print(f"  {i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    per = {k: per[k] for k in idx}
    out = dict(n_covers=len(idx), cover_indices=idx, message_bytes=64, test_qfs=QT, verify_qfs=QV,
               test_encoders=TEST_ENCODERS, summary=summarise(per), per_cover=per)
    json.dump(out, open(os.path.join(OUT, "encoder_robustness.json"), "w"), indent=1)
    for name, s in out["summary"].items():
        print(f"{name:9s} verified={s['verified_pct']:.1f}%  held-out worst(all)={s['held_out_worst_all']:.1f}  "
              f"worst(verified)={s['held_out_worst_verified_only']}  PSNR={s['psnr_stego']:.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 96)
