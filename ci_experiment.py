"""
Confidence intervals for the headline robustness numbers.
Per-image, per-QF success for MQ-RAS and MQ-RAS-S; Wilson 95% CI per QF and a
bootstrap 95% CI for the worst-case recovery over QF 70-95. Writes ci.json.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import mqrdm_jpeg as J
from steganalysis import cover_set

OUT = os.path.dirname(os.path.abspath(__file__))
QFS = [70, 72, 75, 78, 80, 85, 90, 95]
COVERS, _ = cover_set()
CONFIGS = {"MQ-RAS (full)": J.JParams(strict=False), "MQ-RAS-S (max_freq 6)": J.JParams(strict=False, max_freq=6)}


def _one(args):
    k, mf = args
    c = COVERS[k]; msg = np.random.default_rng(70_000 + k).bytes(64)
    p = J.JParams(strict=False, max_freq=mf)
    st, _, _ = J.embed(c, msg, f"c{k}", p)
    return [int(J.extract(J.channel(st, qf), f"c{k}", p) == msg) for qf in QFS]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def main(n=120):
    idx = list(range(0, min(2 * n, len(COVERS)), 2))
    t0 = time.time()
    out = {"n_images": len(idx), "qfs": QFS, "configs": {}}
    for name, p in CONFIGS.items():
        mf = p.max_freq
        with Pool(2) as pool:
            M = np.array(pool.map(_one, [(k, mf) for k in idx]))   # (images, qfs)
        per_qf = []
        for j, qf in enumerate(QFS):
            s = int(M[:, j].sum()); nn = M.shape[0]
            lo, hi = wilson(s, nn)
            per_qf.append(dict(qf=qf, mean=100 * s / nn, ci=[lo, hi]))
        # bootstrap worst-case-over-QF recovery
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(2000):
            samp = M[rng.integers(0, M.shape[0], M.shape[0])]
            boot.append(100 * samp.mean(0).min())
        out["configs"][name] = dict(per_qf=per_qf,
                                    worst_mean=float(100 * M.mean(0).min()),
                                    worst_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
        print(f"{name}: worst-QF recovery {out['configs'][name]['worst_mean']:.1f}% "
              f"[{out['configs'][name]['worst_ci'][0]:.1f}, {out['configs'][name]['worst_ci'][1]:.1f}]  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(OUT, "ci.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
