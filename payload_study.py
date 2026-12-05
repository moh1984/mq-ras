"""
Payload-vs-detectability study for MQ-RAS, with DCTR.
Does lowering the payload make the scheme usably secure?

  python payload_study.py              # uses the built-in sample images
  COVER_DIR=/path/to/alaska  python payload_study.py   # the real benchmark

Writes payload_study.json: for each message size, the mean bpnzac and the DCTR
P_E before upload and after the channel (QF 75).
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import mqrdm_jpeg as J
from dctr import dctr
from steganalysis import cover_set
from comparison import pe_cv, _cover_feat

OUT = os.path.dirname(os.path.abspath(__file__))
COVERS, GROUPS = cover_set()
PAYLOADS = [8, 16, 24, 32, 48, 64]      # message bytes


def _feat(args):
    k, mb = args
    st, _, info = J.embed(COVERS[k], np.random.default_rng(600 + k).bytes(mb), f"p{k}", J.JParams(strict=False))
    return dctr(J.decode(st), 70), dctr(J.channel(st, 75), 75), info["bpnzac"]


def main():
    t0 = time.time()
    with Pool(2) as pool:
        cj = pool.map(_cover_feat, range(len(COVERS)))
    f70c = np.array([a for a, b in cj]); f75c = np.array([b for a, b in cj])
    print(f"cover feats {time.time()-t0:.0f}s  ({len(COVERS)} covers)", flush=True)
    results = []
    for mb in PAYLOADS:
        with Pool(2) as pool:
            r = pool.map(_feat, [(k, mb) for k in range(len(COVERS))])
        f70 = np.array([x[0] for x in r]); f75 = np.array([x[1] for x in r])
        row = dict(message_bytes=mb, bpnzac=float(np.mean([x[2] for x in r])),
                   pe_before_upload=pe_cv(f70c, f70, GROUPS), pe_after_channel=pe_cv(f75c, f75, GROUPS))
        results.append(row)
        print(f"  {mb:3d} B  bpnzac={row['bpnzac']:.3f}  P_E(up)={row['pe_before_upload']:.3f}  "
              f"P_E(ch)={row['pe_after_channel']:.3f}  [{time.time()-t0:.0f}s]", flush=True)
        json.dump(dict(n_covers=len(COVERS), dataset=os.environ.get("COVER_DIR", "sample images"),
                       results=results), open(os.path.join(OUT, "payload_study.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
