"""
Encoder-shift test for the upward-robust baselines (DMAS-style, GMAS-style).

Same covers, messages, passwords, encoders and qualities as encoder_experiment.py,
so the rows can be compared with MQ-RAS / MQ-RAS-T there. The baselines have no
verification, so every stego counts as sent.

  python encoder_baselines.py [n_covers]   -> encoder_baselines.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import channels as CH
import dmas as D
import gmas as G
from encoder_experiment import COVERS, QT, TEST_ENCODERS, wilson

OUT = os.path.dirname(os.path.abspath(__file__))
METHODS = {
    "DMAS-style": (lambda c, m, pw: D.embed(c, m, pw, D.DParams(qf_a=70)),
                   lambda r, pw: D.extract(r, pw, D.DParams(qf_a=70))),
    "GMAS-style": (lambda c, m, pw: G.embed(c, m, pw), lambda r, pw: G.extract(r, pw)),
}


def _one(k):
    msg = np.random.default_rng(31_000 + k).bytes(64)
    pw = f"enc{k}"
    out = {}
    for name, (emb, ext) in METHODS.items():
        st, _, info = emb(COVERS[k], msg, pw)
        out[name] = dict(changes=info["changes"],
                         ok={e: [int(ext(CH.channel(st, e, q), pw) == msg) for q in QT] for e in TEST_ENCODERS})
    return k, out


def main(n=96):
    idx = list(range(0, len(COVERS), 8))[:n]
    t0 = time.time()
    with Pool(2) as pool:
        per = dict(pool.imap_unordered(_one, idx))
    summ = {}
    for name in METHODS:
        enc = {}
        for e in TEST_ENCODERS:
            M = np.array([per[k][name]["ok"][e] for k in idx])
            enc[e] = dict(per_qf=[100 * x for x in M.mean(0)], worst=float(100 * M.mean(0).min()),
                          worst_ci=wilson(int(M.sum(0).min()), M.shape[0]))
        summ[name] = dict(n=len(idx), changes=float(np.mean([per[k][name]["changes"] for k in idx])), per_encoder=enc)
    json.dump(dict(n_covers=len(idx), cover_indices=idx, test_qfs=QT, test_encoders=TEST_ENCODERS,
                   summary=summ, seconds=time.time() - t0),
              open(os.path.join(OUT, "encoder_baselines.json"), "w"), indent=1)
    for name, s in summ.items():
        print(name, {e: round(v["worst"], 1) for e, v in s["per_encoder"].items()})


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 96)
