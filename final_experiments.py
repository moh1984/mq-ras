"""
Final experiments for the manuscript (MQ-RDM v0.2).

  python final_experiments.py robustness   -> robustness_v2.json   (dev set)
  python final_experiments.py security     -> security_v2.json     (dev set)
  COVER_DIR=/path/to/alaska python final_experiments.py robustness  -> robustness_alaska.json
  (set OUT_TAG=name to write robustness_name.json / security_name.json)

Covers: grayscale 256x256 crops from scikit-image samples (see steganalysis.py),
grouped by source image. Robustness uses one orientation per crop (392 covers);
security uses both orientations (784 covers, paired cover/stego, CV grouped by
source image).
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

import mqrdm
import mqrdm_jpeg as J
from dctr import dctr
from steganalysis import cover_set

OUT = os.path.dirname(os.path.abspath(__file__))
# Output-file tag so a large-scale run does NOT overwrite the committed dev-set
# results: default dev run -> *_v2.json; setting COVER_DIR (e.g. ALASKA2) -> *_alaska.json;
# override explicitly with OUT_TAG=<name> -> *_<name>.json.
TAG = os.environ.get("OUT_TAG") or ("alaska" if os.environ.get("COVER_DIR") else "v2")
# PER_IMAGE=1 additionally writes per-cover results to robustness_<TAG>_perimage.json
# (the default aggregate robustness_<TAG>.json is unchanged). Lets a re-runner
# inspect individual-image recovery; the shipped aggregate files are not affected.
PER_IMAGE = bool(os.environ.get("PER_IMAGE"))
CHANNELS = [None, 60, 65, 70, 72, 75, 78, 80, 85, 90, 95]
BIG = 10 ** 6

LADDER = {
    "Standard robust UERD-STC + RS": J.JParams(strict=False, min_q=1, w_max=BIG, verify=False),
    "+ robust position set": J.JParams(strict=False, w_max=BIG, verify=False),
    "+ STC exposure cap": J.JParams(strict=False, verify=False),
    "MQ-RDM v0.2 (+ multi-QF verification)": J.JParams(strict=False),
    "Direct parity, non-adaptive (ablation)": J.JParams(strict=False, adaptive=False, verify=False),
}

COVERS, GROUPS = cover_set()


# ---------------------------------------------------------------- robustness
def _rob_one(k):
    cover = COVERS[k]
    msg = np.random.default_rng(50_000 + k).bytes(64)
    pw = f"r{k}"
    rows = []
    for name, p in LADDER.items():
        st, _, info = J.embed(cover, msg, pw, p)
        ok = [int(J.extract(J.channel(st, qf), pw, p) == msg) for qf in CHANNELS]
        rows.append(dict(method=name, ok=ok, changes=info["changes"], nsym=info["nsym"],
                         bpnzac=info["bpnzac"], verified=info["verified"]))
    return rows


def robustness():
    idx = list(range(0, len(COVERS), 2))          # one in two covers: on the dev set this is
                                                  # one orientation per crop; on a folder dataset
                                                  # (COVER_DIR, one image per file) it evaluates half
                                                  # the loaded images, so COVER_LIMIT=1000 -> 500 covers.
    t0 = time.time()
    with Pool(2) as pool:
        res = []
        for i, r in enumerate(pool.imap(_rob_one, idx, chunksize=4)):
            res.append(r)
            if i % 50 == 0:
                print(f"  robustness {i + 1}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    summary = {}
    for name in LADDER:
        rr = [r for rows in res for r in rows if r["method"] == name]
        summary[name] = dict(
            success=[100 * float(np.mean([r["ok"][c] for r in rr])) for c in range(len(CHANNELS))],
            changes=float(np.mean([r["changes"] for r in rr])),
            bpnzac=float(np.mean([r["bpnzac"] for r in rr])),
            nsym_mean=float(np.mean([r["nsym"] for r in rr])),
            verified=(float(np.mean([bool(r["verified"]) for r in rr])) if rr[0]["verified"] is not None else None))
    out = dict(n_covers=len(idx), message_bytes=64, channels=["lossless" if c is None else c for c in CHANNELS],
               summary=summary, seconds=time.time() - t0)
    json.dump(out, open(os.path.join(OUT, f"robustness_{TAG}.json"), "w"), indent=1)
    print(f"-> robustness_{TAG}.json")
    if PER_IMAGE:
        chan = ["lossless" if c is None else c for c in CHANNELS]
        per = [dict(cover_index=int(idx[i]),
                    methods={r["method"]: dict(ok=[int(v) for v in r["ok"]],
                                               changes=int(r["changes"]),
                                               verified=(None if r["verified"] is None else bool(r["verified"])))
                             for r in rows})
               for i, rows in enumerate(res)]
        pi = dict(n_covers=len(idx), message_bytes=64, channels=chan, per_image=per)
        json.dump(pi, open(os.path.join(OUT, f"robustness_{TAG}_perimage.json"), "w"), indent=1)
        print(f"-> robustness_{TAG}_perimage.json  ({len(per)} covers)")
    for n, s in summary.items():
        print(f"{n:42s} chg={s['changes']:6.1f} bpnzac={s['bpnzac']:.3f} " + " ".join(f"{x:5.1f}" for x in s["success"]))


# ---------------------------------------------------------------- security
def _feat_pair(img_or_jpeg, qf_view):
    """DCTR of the image the warden sees: the JPEG itself (qf_view=70) or after channel (75)."""
    if qf_view == 70:
        im = J.decode(img_or_jpeg)
    else:
        im = J.channel(img_or_jpeg, 75)
    return dctr(im, qf_view)


def _sec_one(args):
    k, cfg = args
    cover = COVERS[k]
    kind, amount = cfg
    rng = np.random.default_rng(90_000 + k)
    pw = f"s{k}"
    if kind == "cover_jpeg":
        cj = J.to_jpeg_bytes(cover, 70)
        return dctr(J.decode(cj), 70), dctr(J.channel(cj, 75), 75)
    if kind == "cover_png":
        return None, dctr(J.channel(cover, 75), 75)
    if kind == "sanity":                                   # random +-1 on a fraction of AC coefs
        cj = J.to_jpeg_bytes(cover, 70)
        j, Y, _ = J.read_coefs(cj)
        ac = np.ones(Y.shape, bool)
        ac[:, :, 0, 0] = False
        sel = ac & (rng.random(Y.shape) < amount)
        Y = Y + np.where(sel, rng.choice([-1, 1], Y.shape), 0)
        st = J.write_coefs(j, Y)
        return dctr(J.decode(st), 70), dctr(J.channel(st, 75), 75)
    if kind in ("v2", "direct"):
        p = J.JParams(strict=False) if kind == "v2" else J.JParams(strict=False, adaptive=False, verify=False)
        st, _, info = J.embed(cover, rng.bytes(amount), pw, p)
        return dctr(J.decode(st), 70), dctr(J.channel(st, 75), 75), info["bpnzac"], info["changes"]
    if kind == "v1":
        st, info = mqrdm.embed(cover, rng.bytes(amount), pw, mqrdm.Params())
        return None, dctr(J.channel(st, 75), 75)
    raise ValueError(kind)


def pe_cv(Fc, Fs, groups, seed=0):
    X = np.vstack([Fc, Fs])
    y = np.r_[np.zeros(len(Fc)), np.ones(len(Fs))]
    g = np.r_[groups, groups]
    scores = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        clf = BaggingClassifier(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                                n_estimators=51, max_features=0.1, bootstrap=True,
                                random_state=seed, n_jobs=2)
        clf.fit((X[tr] - mu) / sd, y[tr])
        scores[te] = clf.predict_proba((X[te] - mu) / sd)[:, 1]
    fpr, tpr, _ = roc_curve(y, scores)
    return float(np.min(0.5 * (fpr + 1 - tpr)))


def _features(cfg, t0):
    # Cache key includes the dataset TAG so dev-set and ALASKA2 features never mix.
    cache = os.path.join(OUT, "feat_cache", f"{TAG}_{cfg[0]}_{cfg[1]}.npz")
    if os.path.exists(cache):
        return dict(np.load(cache, allow_pickle=True))
    with Pool(2) as pool:
        res = pool.map(_sec_one, [(k, cfg) for k in range(len(COVERS))], chunksize=8)
    d = {}
    if res[0][0] is not None:
        d["f70"] = np.array([r[0] for r in res])
    d["f75"] = np.array([r[1] for r in res])
    if len(res[0]) > 2:
        d["bpnzac"] = np.array([r[2] for r in res])
        d["changes"] = np.array([r[3] for r in res])
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, **d)
    print(f"  features {cfg} done {time.time() - t0:.0f}s", flush=True)
    return d


def security():
    t0 = time.time()
    cj = _features(("cover_jpeg", 0), t0)
    cp = _features(("cover_png", 0), t0)
    configs = [("Sanity: random ±1 on 10% of AC", ("sanity", 0.10)),
               ("MQ-RDM v0.2, 32 B", ("v2", 32)), ("MQ-RDM v0.2, 64 B", ("v2", 64)), ("MQ-RDM v0.2, 128 B", ("v2", 128)),
               ("Direct parity, 32 B", ("direct", 32)), ("Direct parity, 64 B", ("direct", 64)), ("Direct parity, 128 B", ("direct", 128)),
               ("MQ-RDM v0.1 (spatial), 64 B", ("v1", 64))]
    results = []
    for label, cfg in configs:
        d = _features(cfg, t0)
        row = dict(config=label)
        if cfg[0] == "v1":
            row["pe_after_channel"] = pe_cv(cp["f75"], d["f75"], GROUPS)
            row["pe_before_upload"] = None
        else:
            row["pe_before_upload"] = pe_cv(cj["f70"], d["f70"], GROUPS)
            row["pe_after_channel"] = pe_cv(cj["f75"], d["f75"], GROUPS)
        if "bpnzac" in d:
            row["bpnzac"] = float(d["bpnzac"].mean())
            row["changes"] = float(d["changes"].mean())
        results.append(row)
        print(f"{label:34s} {row}  [{time.time() - t0:.0f}s]", flush=True)
        json.dump(dict(n_covers=len(COVERS), n_sources=int(len(set(GROUPS))), detector="DCTR-8000 + FLD ensemble (51 x 800-dim)",
                       results=results), open(os.path.join(OUT, f"security_{TAG}.json"), "w"), indent=1)
        print(f"-> security_{TAG}.json")


if __name__ == "__main__":
    {"robustness": robustness, "security": security}[sys.argv[1]]()
