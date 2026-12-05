"""
Security of MQ-RAS as a function of the embedding-band cap (max_freq), at a
64-byte payload, measured with DCTR. Writes security_band.json.
Shows the robustness-security tradeoff can be shifted by excluding the
detectable high-frequency (sparse) positions.
"""
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import mqrdm_jpeg as J
from dctr import dctr
from steganalysis import cover_set
from comparison import pe_cv, _cover_feat

OUT = os.path.dirname(os.path.abspath(__file__))
COVERS, GROUPS = cover_set()
CONFIGS = [("max_freq 6 (mid-band)", 6), ("max_freq 8", 8), ("max_freq 99 (all robust)", 99)]


def _stego_feat(args):
    k, mf = args
    c = COVERS[k]
    p = J.JParams(strict=False, max_freq=mf)
    st, _, info = J.embed(c, np.random.default_rng(90_000 + k).bytes(64), f"s{k}", p)
    return dctr(J.decode(st), 70), dctr(J.channel(st, 75), 75), info["bpnzac"], info["changes"]


def main():
    t0 = time.time()
    with Pool(2) as pool:
        cj = pool.map(_cover_feat, range(len(COVERS)))
    f70c = np.array([a for a, b in cj]); f75c = np.array([b for a, b in cj])
    print(f"cover feats {time.time()-t0:.0f}s", flush=True)
    results = []
    for label, mf in CONFIGS:
        with Pool(2) as pool:
            res = pool.map(_stego_feat, [(k, mf) for k in range(len(COVERS))])
        f70 = np.array([r[0] for r in res]); f75 = np.array([r[1] for r in res])
        row = dict(config=label, max_freq=mf,
                   bpnzac=float(np.mean([r[2] for r in res])), changes=float(np.mean([r[3] for r in res])),
                   pe_before_upload=pe_cv(f70c, f70, GROUPS), pe_after_channel=pe_cv(f75c, f75, GROUPS))
        results.append(row)
        print(f"{label:24s} chg={row['changes']:.0f} bpnzac={row['bpnzac']:.3f} "
              f"P_E(up)={row['pe_before_upload']:.3f} P_E(ch)={row['pe_after_channel']:.3f}  [{time.time()-t0:.0f}s]", flush=True)
        json.dump(dict(n_covers=len(COVERS), results=results), open(os.path.join(OUT, "security_band.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
