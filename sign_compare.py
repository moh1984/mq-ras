"""
Robustness and DCTR security of the sign-based baseline (sign_stego.py),
for the 3-way comparison MQ-RAS vs DMAS vs SIGN.
  python sign_compare.py robustness -> sign_robustness.json
  python sign_compare.py security   -> sign_security.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import mqrdm_jpeg as J
import sign_stego as S
from dctr import dctr
from steganalysis import cover_set
from comparison import pe_cv, _cover_feat

OUT = os.path.dirname(os.path.abspath(__file__))
CH = [None, 60, 65, 70, 72, 75, 78, 80, 85, 90, 95]
COVERS, GROUPS = cover_set()


def _rob(k):
    c = COVERS[k]; msg = np.random.default_rng(50_000 + k).bytes(64)
    st, _, info = S.embed(c, msg, f"r{k}")
    return [int(S.extract(J.channel(st, qf), f"r{k}") == msg) for qf in CH], info["changes"], info["bpnzac"], info["verified"]


def robustness(n=150):
    idx = list(range(0, 2 * n, 2)); t0 = time.time()
    with Pool(2) as pool:
        res = []
        for i, r in enumerate(pool.imap(_rob, idx, chunksize=2)):
            res.append(r)
            if i % 25 == 0:
                print(f"  {i+1}/{len(idx)} {time.time()-t0:.0f}s", flush=True)
    summ = [100 * float(np.mean([r[0][c] for r in res])) for c in range(len(CH))]
    out = dict(n=len(idx), channels=["lossless" if c is None else c for c in CH], success=summ,
               changes=float(np.mean([r[1] for r in res])), bpnzac=float(np.mean([r[2] for r in res])),
               verified=100 * float(np.mean([r[3] for r in res])))
    json.dump(out, open(os.path.join(OUT, "sign_robustness.json"), "w"), indent=1)
    print("SIGN:", " ".join(f"{x:.0f}" for x in summ), "| verified", f"{out['verified']:.0f}%")


def _sec(k):
    c = COVERS[k]
    st, _, info = S.embed(c, np.random.default_rng(90_000 + k).bytes(64), f"s{k}")
    return dctr(J.decode(st), 70), dctr(J.channel(st, 75), 75), info["bpnzac"]


def security():
    t0 = time.time()
    with Pool(2) as pool:
        cj = pool.map(_cover_feat, range(len(COVERS)))
    f70c = np.array([a for a, b in cj]); f75c = np.array([b for a, b in cj])
    print(f"cover feats {time.time()-t0:.0f}s", flush=True)
    with Pool(2) as pool:
        res = pool.map(_sec, range(len(COVERS)))
    f70 = np.array([r[0] for r in res]); f75 = np.array([r[1] for r in res])
    out = dict(n_covers=len(COVERS), config="SIGN-based, 64 B", bpnzac=float(np.mean([r[2] for r in res])),
               pe_before_upload=pe_cv(f70c, f70, GROUPS), pe_after_channel=pe_cv(f75c, f75, GROUPS))
    json.dump(out, open(os.path.join(OUT, "sign_security.json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    {"robustness": robustness, "security": security}[sys.argv[1]]()
