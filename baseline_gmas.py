"""
GMAS-style baseline vs MQ-RAS, same covers/messages/channels as comparison.py.

  python baseline_gmas.py robustness  -> baseline_gmas_robustness.json
  python baseline_gmas.py security    -> baseline_gmas_security.json

Robustness (160 covers, 64 B): GMAS-style with the cover at QF 70 (its published
upward, black-box deployment) and, for a like-for-like reading, MQ-RAS without
its verification step (robust set + exposure cap only).
Security (784 covers, DCTR, protocol of Section 6.2): GMAS-style at 64 B.
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import gmas as G
import mqrdm_jpeg as J
from comparison import CHANNELS, _cover_feat
from dctr import dctr
from final_experiments import pe_cv
from steganalysis import cover_set

OUT = os.path.dirname(os.path.abspath(__file__))
COVERS, GROUPS = cover_set()
MSG = 64
NOVER = J.JParams(verify=False, strict=False)


def _rob_one(k):
    c = COVERS[k]
    msg = np.random.default_rng(50_000 + k).bytes(MSG)
    pw = f"r{k}"
    st, _, ig = G.embed(c, msg, pw)
    gm = [int(G.extract(J.channel(st, q), pw) == msg) for q in CHANNELS]
    st2, _, im = J.embed(c, msg, pw, NOVER)
    mq = [int(J.extract(J.channel(st2, q), pw, NOVER) == msg) for q in CHANNELS]
    return dict(gmas=gm, mq_nover=mq, chg_g=ig["changes"], bpp_g=ig["bpnzac"], chg_m=im["changes"])


def robustness(n=160):
    idx = list(range(0, min(2 * n, len(COVERS)), 2))
    t0 = time.time()
    with Pool(2) as pool:
        res = pool.map(_rob_one, idx, chunksize=4)
    summ = {"GMAS-style (cover QF 70)": [100 * float(np.mean([r["gmas"][c] for r in res])) for c in range(len(CHANNELS))],
            "MQ-RAS without verification": [100 * float(np.mean([r["mq_nover"][c] for r in res])) for c in range(len(CHANNELS))]}
    out = dict(n=len(idx), cover_indices=idx, channels=["lossless" if c is None else c for c in CHANNELS], summary=summ,
               changes={"GMAS-style": float(np.mean([r["chg_g"] for r in res])),
                        "MQ-RAS without verification": float(np.mean([r["chg_m"] for r in res]))},
               bpnzac_gmas=float(np.mean([r["bpp_g"] for r in res])), seconds=time.time() - t0)
    json.dump(out, open(os.path.join(OUT, "baseline_gmas_robustness.json"), "w"), indent=1)
    for m, s in summ.items():
        print(f"{m:30s} " + " ".join(f"{x:5.1f}" for x in s))


def _sec_one(k):
    st, _, info = G.embed(COVERS[k], np.random.default_rng(90_000 + k).bytes(MSG), f"s{k}")
    return dctr(J.decode(st), 70), dctr(J.channel(st, 75), 75), info["bpnzac"], info["changes"]


def _cover_feats(pool):
    files = sorted(glob.glob(os.path.join(OUT, "feat_cache_enc", "cover_ijg_[0-9]*.npz")))
    if files:                                                   # cached by security_encoder.py (same covers)
        parts = [dict(np.load(f)) for f in files]
        return np.concatenate([p["f70"] for p in parts]), np.concatenate([p["f75"] for p in parts])
    cj = pool.map(_cover_feat, range(len(COVERS)))
    return np.array([a for a, b in cj]), np.array([b for a, b in cj])


def security():
    t0 = time.time()
    with Pool(2) as pool:
        f70c, f75c = _cover_feats(pool)
        res = pool.map(_sec_one, range(len(COVERS)), chunksize=8)
    f70 = np.array([r[0] for r in res]); f75 = np.array([r[1] for r in res])
    out = dict(n_covers=len(COVERS), config="GMAS-style, cover QF 70, 64 B",
               bpnzac=float(np.mean([r[2] for r in res])), changes=float(np.mean([r[3] for r in res])),
               pe_before_upload=pe_cv(f70c, f70, GROUPS), pe_after_channel=pe_cv(f75c, f75, GROUPS),
               seconds=time.time() - t0)
    json.dump(out, open(os.path.join(OUT, "baseline_gmas_security.json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    {"robustness": robustness, "security": security}[sys.argv[1]]()
