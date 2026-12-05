"""
Comparison of MQ-RAS with a DMAS/GMAS-style published baseline (dmas.py).

  python comparison.py robustness  -> comparison_robustness.json
  python comparison.py security    -> comparison_security.json   (DCTR; merges
                                      with the MQ-RAS numbers in security_v2.json)

Methods:
  DMAS-matched : known-QF oracle (assumed QF = true channel QF)
  DMAS-fixed70 : known-QF method deployed with a fixed assumption QF_a = 70
  MQ-RAS       : proposed (unknown QF ≥ 70)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupKFold

import mqrdm_jpeg as J
import dmas as D
from dctr import dctr
from steganalysis import cover_set

OUT = os.path.dirname(os.path.abspath(__file__))
CHANNELS = [None, 60, 65, 70, 72, 75, 78, 80, 85, 90, 95]
COVERS, GROUPS = cover_set()
MSG = 64


def _rob_one(k):
    c = COVERS[k]
    msg = np.random.default_rng(50_000 + k).bytes(MSG)
    pw = f"r{k}"
    out = {}
    # DMAS matched: assume = true channel QF (clamped to ≥70), oracle
    ok = []
    for qf in CHANNELS:
        qa = 70 if qf is None else max(qf, 70)
        st, _, _ = D.embed(c, msg, pw, D.DParams(qf_a=qa))
        ok.append(int(D.extract(J.channel(st, qf), pw, D.DParams(qf_a=qa)) == msg))
    out["DMAS-matched"] = ok
    # DMAS fixed@70
    st, _, iD = D.embed(c, msg, pw, D.DParams(qf_a=70))
    out["DMAS-fixed70"] = [int(D.extract(J.channel(st, qf), pw, D.DParams(qf_a=70)) == msg) for qf in CHANNELS]
    out["_chg_dmas"] = iD["changes"]
    out["_bpp_dmas"] = iD["bpnzac"]
    # MQ-RAS
    st, _, iM = J.embed(c, msg, pw, J.JParams(strict=False))
    out["MQ-RAS"] = [int(J.extract(J.channel(st, qf), pw) == msg) for qf in CHANNELS]
    out["_chg_mq"] = iM["changes"]
    out["_bpp_mq"] = iM["bpnzac"]
    return out


def robustness(n=160):
    idx = list(range(0, min(2 * n, len(COVERS)), 2))
    t0 = time.time()
    with Pool(2) as pool:
        res = []
        for i, r in enumerate(pool.imap(_rob_one, idx, chunksize=2)):
            res.append(r)
            if i % 20 == 0:
                print(f"  {i+1}/{len(idx)} {time.time()-t0:.0f}s", flush=True)
    summ = {}
    for m in ["DMAS-matched", "DMAS-fixed70", "MQ-RAS"]:
        summ[m] = [100 * float(np.mean([r[m][c] for r in res])) for c in range(len(CHANNELS))]
    out = dict(n=len(idx), channels=["lossless" if c is None else c for c in CHANNELS], summary=summ,
               changes=dict(DMAS=float(np.mean([r["_chg_dmas"] for r in res])), MQRAS=float(np.mean([r["_chg_mq"] for r in res]))),
               bpnzac=dict(DMAS=float(np.mean([r["_bpp_dmas"] for r in res])), MQRAS=float(np.mean([r["_bpp_mq"] for r in res]))),
               seconds=time.time() - t0)
    json.dump(out, open(os.path.join(OUT, "comparison_robustness.json"), "w"), indent=1)
    print(f"\nchannels: {out['channels']}")
    for m, s in summ.items():
        print(f"{m:14s} " + " ".join(f"{x:5.1f}" for x in s))


def _sec_one(k):
    c = COVERS[k]
    st, _, info = D.embed(c, np.random.default_rng(90_000 + k).bytes(MSG), f"s{k}", D.DParams(qf_a=70))
    return dctr(J.decode(st), 70), dctr(J.channel(st, 75), 75), info["bpnzac"]


def pe_cv(Fc, Fs, groups):
    X = np.vstack([Fc, Fs]); y = np.r_[np.zeros(len(Fc)), np.ones(len(Fs))]; g = np.r_[groups, groups]
    sc = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        clf = BaggingClassifier(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                                n_estimators=51, max_features=0.1, bootstrap=True, random_state=0, n_jobs=2)
        clf.fit((X[tr] - mu) / sd, y[tr]); sc[te] = clf.predict_proba((X[te] - mu) / sd)[:, 1]
    fpr, tpr, _ = roc_curve(y, sc)
    return float(np.min(0.5 * (fpr + 1 - tpr)))


def security():
    t0 = time.time()
    with Pool(2) as pool:
        cj = pool.starmap(_cover_feat, [(k,) for k in range(len(COVERS))])
    f70c = np.array([a for a, b in cj]); f75c = np.array([b for a, b in cj])
    print(f"  cover feats {time.time()-t0:.0f}s", flush=True)
    with Pool(2) as pool:
        res = pool.map(_sec_one, range(len(COVERS)))
    f70 = np.array([r[0] for r in res]); f75 = np.array([r[1] for r in res])
    bpp = float(np.mean([r[2] for r in res]))
    out = dict(n_covers=len(COVERS), config="DMAS-fixed70, 64 B", bpnzac=bpp,
               pe_before_upload=pe_cv(f70c, f70, GROUPS), pe_after_channel=pe_cv(f75c, f75, GROUPS),
               seconds=time.time() - t0)
    json.dump(out, open(os.path.join(OUT, "comparison_security.json"), "w"), indent=1)
    print(out)


def _cover_feat(k):
    c = COVERS[k]
    cj = J.to_jpeg_bytes(c, 70)
    return dctr(J.decode(cj), 70), dctr(J.channel(cj, 75), 75)


if __name__ == "__main__":
    {"robustness": robustness, "security": security}[sys.argv[1]]()
