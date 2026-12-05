"""
Colour (YCbCr) support for MQ-RAS. The payload is embedded only in the
luminance (Y) channel; the chroma channels (Cb, Cr) are left untouched. The
receiver extracts the Y plane of the received colour image and decodes exactly
as in the grayscale case, so the whole analysis (margin, robust positions,
exposure cap, verification) carries over unchanged.

Chroma subsampling (4:2:0 by default) does not affect the method: Y is always
full resolution, and the margin analysis applies to the luma quantisation table.
"""
from __future__ import annotations

import io
import os
import tempfile

import numpy as np
import jpeglib
from PIL import Image
from reedsolo import RSCodec, ReedSolomonError
from cryptography.exceptions import InvalidTag

import stc
from mqrdm import encrypt, decrypt, block_dct, quant_table, _bytes_to_bits, _bits_to_bytes
from mqrdm_jpeg import (JParams, uerd_costs, _elements, HDR_BITS, HDR_REP, quant_table as _qt)


# ---------------------------------------------------------------- colour JPEG I/O
def to_color_jpeg(rgb: np.ndarray, qf: int) -> bytes:
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=qf, subsampling=2)   # 4:2:0
    return b.getvalue()


def channel_color(jpeg_or_rgb, qf):
    """Platform: decode to RGB, recompress at qf (None = no recompression)."""
    if isinstance(jpeg_or_rgb, (bytes, bytearray)):
        rgb = np.array(Image.open(io.BytesIO(jpeg_or_rgb)).convert("RGB"))
    else:
        rgb = jpeg_or_rgb
    return rgb if qf is None else to_color_jpeg(rgb, qf)


def _read_color(jpeg: bytes):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(jpeg); p = f.name
    try:
        j = jpeglib.read_dct(p)
        return j, j.Y.copy(), j.qt[0].astype(np.float64)
    finally:
        os.unlink(p)


def _write_color(j, Y) -> bytes:
    j.Y = Y.astype(np.int16)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        p = f.name
    try:
        j.write_dct(p)
        return open(p, "rb").read()
    finally:
        os.unlink(p)


def _luma_plane(jpeg_or_rgb) -> np.ndarray:
    """Y (luminance) plane of a received colour image, as uint8."""
    if isinstance(jpeg_or_rgb, (bytes, bytearray)):
        im = Image.open(io.BytesIO(jpeg_or_rgb))
    elif isinstance(jpeg_or_rgb, np.ndarray):
        im = Image.fromarray(jpeg_or_rgb)
    else:
        im = jpeg_or_rgb
    return np.array(im.convert("YCbCr"))[:, :, 0]


def _read_grid_luma(jpeg_or_rgb, qf_min: int) -> np.ndarray:
    Yimg = _luma_plane(jpeg_or_rgb)
    h, w = (Yimg.shape[0] // 8) * 8, (Yimg.shape[1] // 8) * 8
    return np.round(block_dct(Yimg[:h, :w]) / quant_table(qf_min)).astype(np.int32)


# ---------------------------------------------------------------- embed / extract
def embed(cover_rgb: np.ndarray, message: bytes, password: str, p: JParams = JParams()):
    """cover_rgb: HxWx3 uint8. Returns (colour stego JPEG bytes, cover JPEG, info)."""
    if p.cover_families or p.verify_channels:
        raise NotImplementedError("encoder-diverse verification is implemented for grayscale only (mqrdm_jpeg)")
    cover_jpeg = to_color_jpeg(cover_rgb, p.qf_min)
    j, Y0, q = _read_color(cover_jpeg)
    if not np.allclose(q, _qt(p.qf_min)):
        raise ValueError("cover must use the standard luma table at qf_min")
    lum = _luma_plane(cover_jpeg)
    by, bx, u, v = _elements(Y0.shape[:2], password, p)
    rho_all, sat = uerd_costs(Y0, q, lum)
    rho = rho_all[by, bx, u, v] * np.where(sat[by, bx], p.overflow_penalty, 1.0)
    from mqrdm_jpeg import _key_material
    _, sseed = _key_material(password)
    signs = np.where(np.random.default_rng(sseed).random(by.size) < 0.5, -1, 1)

    blob = encrypt(message, password)
    nsym = p.nsym
    wet = np.zeros(by.size, dtype=bool)
    tries = 0
    all_ok = False
    while True:
        coded = bytes(RSCodec(nsym).encode(blob)) if nsym else blob
        hdr = np.concatenate([np.unpackbits(np.array([len(coded) >> 8, len(coded) & 255], dtype=np.uint8)),
                              np.unpackbits(np.array([nsym], dtype=np.uint8))])
        hdr_bits = np.tile(hdr, HDR_REP)
        msg_bits = _bytes_to_bits(coded)
        nh = hdr_bits.size
        if nh + msg_bits.size * 2 > by.size:
            raise ValueError("message too large for this cover")
        Y = Y0.copy()
        x = (Y0[by, bx, u, v] & 1).astype(np.uint8)
        xp = x[nh:]
        rp = np.where(wet[nh:], 1e8, rho[nh:])
        if p.adaptive:
            n_use = min(xp.size, msg_bits.size * p.w_max)
            yp_used, _ = stc.embed(xp[:n_use], rp[:n_use], msg_bits, p.h)
            yp = xp.copy(); yp[:n_use] = yp_used[:n_use]
        else:
            yp = xp.copy(); yp[:msg_bits.size] = msg_bits
        y = np.concatenate([hdr_bits, yp])
        flip = np.where(y != x)[0]
        c = Y[by[flip], bx[flip], u[flip], v[flip]].astype(np.int32)
        s = np.where(np.abs(c + signs[flip]) > 1023, -signs[flip], signs[flip])
        Y[by[flip], bx[flip], u[flip], v[flip]] = c + s
        stego = _write_color(j, Y)

        if not p.verify:
            break
        bad = np.zeros(by.size, dtype=bool); all_ok = True
        for qf in (None,) + tuple(p.verify_qfs):
            r = _read_grid_luma(channel_color(stego, qf), p.qf_min)
            bad |= (r[by, bx, u, v] & 1).astype(np.uint8) != y
            if extract(channel_color(stego, qf), password, p) != message:
                all_ok = False
        if all_ok:
            break
        tries += 1; wet |= bad
        if tries >= p.max_retries:
            if nsym >= p.max_nsym:
                break
            nsym, tries = min(2 * nsym if nsym else 16, p.max_nsym), 0; wet[:] = False

    nzac = int((Y0 != 0).sum() - (Y0[:, :, 0, 0] != 0).sum())
    info = dict(changes=int((Y != Y0).sum()), nzac=nzac, nsym=nsym,
                payload_bits=int(hdr_bits.size + msg_bits.size),
                bpnzac=(hdr_bits.size + msg_bits.size) / max(nzac, 1),
                verified=bool(p.verify and all_ok) if p.verify else None)
    if p.verify and p.strict and not info["verified"]:
        from mqrdm_jpeg import CoverUnsuitable
        raise CoverUnsuitable(stego, cover_jpeg, info)
    return stego, cover_jpeg, info


def extract(received, password: str, p: JParams = JParams()):
    Yr = _read_grid_luma(received, p.qf_min)
    by, bx, u, v = _elements(Yr.shape[:2], password, p)
    y = (Yr[by, bx, u, v] & 1).astype(np.uint8)
    nh = HDR_BITS * HDR_REP
    hb = (y[:nh].reshape(HDR_REP, HDR_BITS).sum(0) * 2 > HDR_REP).astype(np.uint8)
    hbb = _bits_to_bytes(hb)
    n_coded = int(hbb[0]) << 8 | int(hbb[1]); nsym = int(hbb[2])
    m = 8 * n_coded
    if m == 0 or nh + 2 * m > y.size:
        return None
    if p.adaptive:
        n_use = min(y.size - nh, m * p.w_max)
        bits = stc.extract(y[nh:nh + n_use], m, p.h)
    else:
        bits = y[nh:nh + m]
    try:
        blob = bytes(RSCodec(nsym).decode(_bits_to_bytes(bits))[0]) if nsym else _bits_to_bytes(bits)
        return decrypt(blob, password)
    except (ReedSolomonError, InvalidTag, ValueError, IndexError):
        return None
