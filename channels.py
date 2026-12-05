"""
JPEG channel simulators for several encoder families.

The paper's channel model ("QF_c >= QF_min  =>  q_c <= q_min") only holds inside
ONE table family with round-to-nearest quantisation. Real platforms may use other
encoders, other base tables or trellis quantisation, so a "quality factor" is not
portable. This module lets the verification loop and the experiments use several
encoders explicitly.

Encoder specs (strings):
  "pil"          Pillow's libjpeg (IJG tables)        -- the paper's channel
  "turbo"        libjpeg-turbo 2.1, IJG tables, accurate integer DCT
  "6b"           libjpeg 6b, IJG tables
  "turbo-float"  libjpeg-turbo 2.1, IJG tables, floating-point DCT
  "turbo-ifast"  libjpeg-turbo 2.1, IJG tables, fast integer DCT
  "moz<k>"       mozjpeg 4.0.3, base table k (0..8), trellis quantisation OFF
  "moz<k>t"      mozjpeg 4.0.3, base table k, trellis quantisation ON (mozjpeg default)
     k: 0 = JPEG Annex K (IJG), 1 = flat, 2 = MS-SSIM tuned, 3 = ImageMagick
        (mozjpeg default), 4 = PSNR-HVS-M, 5 = Klein et al., 6 = Watson et al.,
        7 = Ahumada et al., 8 = Peterson et al.
"""
from __future__ import annotations

import io
import os
import tempfile
from functools import lru_cache

import numpy as np
import jpeglib
from PIL import Image

_DEFAULT_VERSION = "turbo210"


def _decode(path_or_bytes) -> np.ndarray:
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    return np.array(Image.open(src).convert("L"))


def _parse(enc: str):
    if enc.startswith("moz"):
        body = enc[3:]
        trellis = body.endswith("t")
        return "mozjpeg403", int(body.rstrip("t")), trellis, None
    if enc == "turbo":
        return "turbo210", None, False, None
    if enc == "6b":
        return "6b", None, False, None
    if enc == "turbo-float":
        return "turbo210", None, False, jpeglib.DCTMethod.JDCT_FLOAT
    if enc == "turbo-ifast":
        return "turbo210", None, False, jpeglib.DCTMethod.JDCT_IFAST
    raise ValueError(f"unknown encoder {enc!r}")


def encode(img: np.ndarray, enc: str, qf) -> bytes:
    """Compress a uint8 grayscale image with encoder `enc` at quality `qf`
    (or with an explicit 8x8 table if `qf` is an ndarray; jpeglib encoders only)."""
    if enc == "pil":
        b = io.BytesIO()
        Image.fromarray(img).save(b, "JPEG", quality=int(qf))
        return b.getvalue()
    version, idx, trellis, dct = _parse(enc)
    kw = {}
    if idx is not None:
        kw["base_quant_tbl_idx"] = idx
    if version == "mozjpeg403" and not trellis:
        kw["flags"] = ["-TRELLIS_QUANT", "-TRELLIS_QUANT_DC"]
    if dct is not None:
        kw["dct_method"] = dct
    qt = np.asarray(qf, dtype=np.uint16).reshape(1, 8, 8) if isinstance(qf, np.ndarray) else int(qf)
    fd, p = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    jpeglib.version.set(version)
    try:
        jpeglib.from_spatial(np.ascontiguousarray(img)[..., None]).write_spatial(p, qt=qt, **kw)
        with open(p, "rb") as f:
            return f.read()
    finally:
        jpeglib.version.set(_DEFAULT_VERSION)
        os.unlink(p)


def channel(jpeg_or_img, enc: str, qf):
    """Platform simulator: decompress, recompress with `enc` at `qf`, decompress.
    qf=None means no recompression (lossless pass-through)."""
    img = _decode(jpeg_or_img) if isinstance(jpeg_or_img, (bytes, bytearray)) else jpeg_or_img
    if qf is None:
        return img
    return _decode(encode(img, enc, qf))


@lru_cache(maxsize=None)
def _table_cached(family: str, qf: int) -> tuple:
    enc = {"ijg": "6b"}.get(family, family.rstrip("t"))
    probe = (np.arange(64 * 64) % 251).astype(np.uint8).reshape(64, 64)
    data = encode(probe, enc, qf)
    fd, p = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        with open(p, "wb") as f:
            f.write(data)
        return tuple(jpeglib.read_dct(p).qt[0].astype(int).ravel())
    finally:
        os.unlink(p)


def table(family: str, qf: int) -> np.ndarray:
    """Luminance quantisation table (8x8, natural order) used by an encoder family
    ("ijg", "pil", "6b", "moz<k>", ...) at quality qf."""
    if family in ("pil", "6b", "turbo-float", "turbo-ifast"):
        family = "ijg"
    return np.array(_table_cached(family, int(qf)), dtype=np.float64).reshape(8, 8)


def envelope(families, qf: int) -> np.ndarray:
    """Element-wise maximum of the families' tables at quality qf. A cover on this
    grid satisfies q_c <= q_cover for every listed family at any quality >= qf."""
    return np.clip(np.max([table(f, qf) for f in families], axis=0), 1, 255)   # baseline JPEG limit
