"""
DCTR detectability of the encoder-robust variant (MQ-RAS-T6) vs the paper's
MQ-RAS, under the manuscript's protocol (784 development covers, DCTR-8000 +
FLD ensemble, 5-fold CV grouped by source image, 64-byte message).

Wardens
  before upload : cover JPEG vs stego JPEG, as sent
  after channel : both recompressed by Pillow at QF 75 (the paper's channel)

Pairs
  MQ-RAS     : IJG QF70 cover JPEG        vs MQ-RAS stego
  MQ-RAS-T6  : envelope-table cover JPEG  vs MQ-RAS-T6 stego   (embedding cost alone)
  table cue  : IJG QF70 cover JPEG        vs envelope-table cover JPEG (no message):
               what a warden sees if covers are normally IJG and only stegos carry
               the envelope table. (Reading the header gives this away trivially.)

P_E is reported over all pairs and over pairs whose stego passed verification
(the only stegos that would be sent).

  python security_encoder.py           -> security_encoder.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import channels as CH
import mqrdm_jpeg as J
from dctr import dctr
from final_experiments import pe_cv
from steganalysis import cover_set

OUT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(OUT, "feat_cache_enc")
COVERS, GROUPS = cover_set()
MSG_BYTES = 64
T6 = J.JParams(**{**J.PRESETS["encoder-robust"].__dict__, "strict": False})
PAPER = J.JParams(strict=False)
CHUNK = 49


def _views(jpeg_bytes):
    return dctr(J.decode(jpeg_bytes), 70), dctr(J.channel(jpeg_bytes, 75), 75)


def _one(args):
    kind, k = args
    if kind == "cover_ijg":
        return _views(J.to_jpeg_bytes(COVERS[k], 70)) + (None, None, None)
    if kind == "cover_env":
        return _views(CH.encode(COVERS[k], "turbo", J.cover_table(T6))) + (None, None, None)
    p = PAPER if kind == "mqras" else T6
    msg = np.random.default_rng(91_000 + k).bytes(MSG_BYTES)
    st, _, info = J.embed(COVERS[k], msg, f"sec{k}", p)
    return _views(st) + (info["verified"], info["changes"], info["bpnzac"])


def features(kind, pool, t0):
    os.makedirs(CACHE, exist_ok=True)
    n = len(COVERS)
    parts = []
    for c0 in range(0, n, CHUNK):
        f = os.path.join(CACHE, f"{kind}_{c0:04d}.npz")
        if not os.path.exists(f):
            res = pool.map(_one, [(kind, k) for k in range(c0, min(c0 + CHUNK, n))])
            np.savez(f, f70=np.array([r[0] for r in res]), f75=np.array([r[1] for r in res]),
                     verified=np.array([bool(r[2]) if r[2] is not None else True for r in res]),
                     changes=np.array([r[3] or 0 for r in res]), bpnzac=np.array([r[4] or 0 for r in res]))
            print(f"  {kind} {min(c0 + CHUNK, n)}/{n}  {time.time() - t0:.0f}s", flush=True)
        parts.append(dict(np.load(f)))
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def pe_pair(C, S, mask):
    return dict(n_pairs=int(mask.sum()),
                pe_before_upload=pe_cv(C["f70"][mask], S["f70"][mask], GROUPS[mask]),
                pe_after_channel=pe_cv(C["f75"][mask], S["f75"][mask], GROUPS[mask]))


def main():
    t0 = time.time()
    with Pool(2) as pool:
        F = {kind: features(kind, pool, t0) for kind in ("cover_ijg", "mqras", "cover_env", "mqras_t6")}
    allm = np.ones(len(COVERS), bool)
    res = {}
    for name, ck, sk in (("MQ-RAS (paper)", "cover_ijg", "mqras"), ("MQ-RAS-T6", "cover_env", "mqras_t6")):
        S = F[sk]
        res[name] = dict(verified_pct=100 * float(S["verified"].mean()), changes=float(S["changes"].mean()),
                         bpnzac=float(S["bpnzac"].mean()),
                         all_pairs=pe_pair(F[ck], S, allm), verified_only=pe_pair(F[ck], S, S["verified"]))
        print(name, json.dumps(res[name]), flush=True)
    res["Table cue: IJG cover vs envelope cover (no message)"] = dict(all_pairs=pe_pair(F["cover_ijg"], F["cover_env"], allm))
    print("table cue", json.dumps(res["Table cue: IJG cover vs envelope cover (no message)"]), flush=True)
    json.dump(dict(n_covers=len(COVERS), n_sources=int(len(set(GROUPS))), message_bytes=MSG_BYTES,
                   detector="DCTR-8000 + FLD ensemble (51 x 800-dim), 5-fold CV grouped by source",
                   note="development set; P_E here is optimistic in absolute terms (ALASKA2 is far harsher, paper Sec. 6.6)",
                   results=res, seconds=time.time() - t0),
              open(os.path.join(OUT, "security_encoder.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
