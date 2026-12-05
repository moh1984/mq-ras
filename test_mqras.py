"""
Automated checks (run: python -m pytest test_mqras.py  or  python test_mqras.py).

1. A verified stego decodes at every channel of its verification set.
2. An unverifiable cover raises CoverUnsuitable (strict, the default) and is
   never returned as if it were sendable.
3. With strict=False the best-effort stego is returned with verified=False
   (used only by the experiment drivers, which count failures).
4. The envelope cover grid is element-wise >= every listed family's table.
"""
import numpy as np

import channels as CH
import mqrdm_jpeg as J
from steganalysis import cover_set

COVERS, _ = cover_set()
MSG = b"unit-test message " * 3
IMPOSSIBLE = J.JParams(verify_channels=(("pil", None), ("moz6t", 70)), max_retries=1, max_nsym=32)


def test_verified_stego_decodes_on_its_channels():
    p = J.JParams()
    st, _, info = J.embed(COVERS[100], MSG, "pw-a", p)
    assert info["verified"] is True
    for enc, qf in J._verify_channels(p):
        assert J.extract(CH.channel(st, enc, qf), "pw-a", p) == MSG


def test_unverifiable_cover_raises():
    try:
        J.embed(COVERS[0], MSG, "pw-b", IMPOSSIBLE)
    except J.CoverUnsuitable as e:
        assert e.info["verified"] is False and isinstance(e.stego, bytes)
    else:
        raise AssertionError("an unverified stego was returned in strict mode")


def test_non_strict_returns_flagged_stego():
    from dataclasses import replace
    st, _, info = J.embed(COVERS[0], MSG, "pw-b", replace(IMPOSSIBLE, strict=False))
    assert info["verified"] is False and isinstance(st, bytes)


def test_envelope_dominates_families():
    fams = ("ijg", "moz2", "moz3")
    env = CH.envelope(fams, 70)
    for f in fams:
        for qf in (70, 75, 85, 95):
            assert np.all(CH.table(f, qf) <= env)


def test_gmas_baseline_roundtrip():
    import gmas as G
    st, _, info = G.embed(COVERS[100], MSG, "pw-g")
    assert len(G.POSITIONS) == 21 and all(i + j in (5, 6, 7) for i, j in G.POSITIONS)
    for q in (None, 70, 90):
        assert G.extract(J.channel(st, q), "pw-g") == MSG


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
