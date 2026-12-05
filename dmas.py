"""
DMAS / GMAS-style robust adaptive steganography baseline, for comparison.

This is a faithful re-implementation, in the common framework of this project,
of the dither-modulation robust adaptive steganography family (DMAS/GMAS and the
"robust domain + ECC-STC" schemes, e.g. Yin & Ke 2021; Zhang et al. 2020). It is
NOT the authors' original code; it reproduces the three defining ingredients so
that the comparison is at equal payload and on the same channel:

  1. Known channel quality. The sender assumes a single channel quality factor
     QF_a and places the stego on that grid (pre-compression to QF_a).
  2. Mid-frequency embedding band. Bits are carried by mid-frequency AC
     coefficients (zig-zag 6..21), the classic DMAS band, chosen by UERD costs
     and embedded with syndrome-trellis codes.
  3. Error-correcting outer code. A Reed-Solomon code handles residual errors.

It has NONE of the MQ-RAS additions (robust-by-step position set, STC exposure
cap, multi-quality channel-in-the-loop verification). Extraction re-quantises
the received image on the QF_a grid, exactly like MQ-RAS on QF_min, so the only
differences are the three MQ-RAS mechanisms and the band — which is the point of
the comparison.

Two deployment modes in the unknown-quality setting:
  * matched  : QF_a = true channel QF  (oracle upper bound; needs to know QF)
  * fixed    : QF_a = 70 regardless of the channel (realistic when QF unknown)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from reedsolo import RSCodec, ReedSolomonError
from cryptography.exceptions import InvalidTag

import stc
from mqrdm import encrypt, decrypt, block_dct, quant_table, _bytes_to_bits, _bits_to_bytes
from mqrdm_jpeg import (to_jpeg_bytes, decode, read_coefs, write_coefs, read_grid,
                        uerd_costs, HDR_BITS, HDR_REP, _stretch)

# classic DMAS mid-frequency band (zig-zag order), positions 6..21
ZIGZAG = [(0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0),
          (4, 0), (3, 1), (2, 2), (1, 3), (0, 4), (0, 5), (1, 4), (2, 3), (3, 2), (4, 1),
          (5, 0), (6, 0), (5, 1), (4, 2), (3, 3), (2, 4), (1, 5), (0, 6), (0, 7), (1, 6),
          (2, 5), (3, 4), (4, 3), (5, 2), (6, 1), (7, 0)]
BAND = ZIGZAG[6:22]


@dataclass
class DParams:
    qf_a: int = 70          # assumed channel quality
    nsym: int = 48          # RS parity bytes (DMAS relies on heavier ECC)
    h: int = 7


def _elements(shape_blocks, password):
    nby, nbx = shape_blocks
    uu = np.array([p[0] for p in BAND])
    vv = np.array([p[1] for p in BAND])
    by, bx, idx = np.meshgrid(np.arange(nby), np.arange(nbx), np.arange(len(BAND)), indexing="ij")
    by, bx, idx = by.ravel(), bx.ravel(), idx.ravel()
    seed = int.from_bytes(_stretch(password, b"dmas-perm")[:8], "big")
    perm = np.random.default_rng(seed).permutation(by.size)
    return by[perm], bx[perm], uu[idx][perm], vv[idx][perm]


def embed(cover, message: bytes, password: str, p: DParams = DParams()):
    cover_jpeg = cover if isinstance(cover, (bytes, bytearray)) else to_jpeg_bytes(cover, p.qf_a)
    # place cover on the assumed-QF grid
    if not isinstance(cover, (bytes, bytearray)):
        cover_jpeg = to_jpeg_bytes(cover, p.qf_a)
    j, Y0, q = read_coefs(cover_jpeg)
    img0 = decode(cover_jpeg)
    by, bx, u, v = _elements(Y0.shape[:2], password)
    rho_all, _ = uerd_costs(Y0, q, img0)
    rho = rho_all[by, bx, u, v]
    sseed = int.from_bytes(_stretch(password, b"dmas-sign")[:8], "big")
    signs = np.where(np.random.default_rng(sseed).random(by.size) < 0.5, -1, 1)

    blob = encrypt(message, password)
    coded = bytes(RSCodec(p.nsym).encode(blob)) if p.nsym else blob
    hdr = np.concatenate([np.unpackbits(np.array([len(coded) >> 8, len(coded) & 255], dtype=np.uint8)),
                          np.unpackbits(np.array([p.nsym], dtype=np.uint8))])
    hdr_bits = np.tile(hdr, HDR_REP)
    msg_bits = _bytes_to_bits(coded)
    nh = hdr_bits.size
    if nh + msg_bits.size * 2 > by.size:
        raise ValueError("message too large for DMAS band")

    Y = Y0.copy()
    x = (Y0[by, bx, u, v] & 1).astype(np.uint8)
    yp, _ = stc.embed(x[nh:], rho[nh:], msg_bits, p.h)
    y = np.concatenate([hdr_bits, yp])
    flip = np.where(y != x)[0]
    c = Y[by[flip], bx[flip], u[flip], v[flip]].astype(np.int32)
    s = signs[flip]
    s = np.where(np.abs(c + s) > 1023, -s, s)
    Y[by[flip], bx[flip], u[flip], v[flip]] = c + s
    stego = write_coefs(j, Y)
    nzac = int((Y0 != 0).sum() - (Y0[:, :, 0, 0] != 0).sum())
    info = dict(changes=int((Y != Y0).sum()), nsym=p.nsym,
                payload_bits=int(nh + msg_bits.size), bpnzac=(nh + msg_bits.size) / max(nzac, 1))
    return stego, cover_jpeg, info


def extract(received, password: str, p: DParams = DParams()):
    img = decode(received) if isinstance(received, (bytes, bytearray)) else received
    Yr = read_grid(img, p.qf_a)
    by, bx, u, v = _elements(Yr.shape[:2], password)
    y = (Yr[by, bx, u, v] & 1).astype(np.uint8)
    nh = HDR_BITS * HDR_REP
    hb = (y[:nh].reshape(HDR_REP, HDR_BITS).sum(0) * 2 > HDR_REP).astype(np.uint8)
    hbb = _bits_to_bytes(hb)
    n_coded = int(hbb[0]) << 8 | int(hbb[1])
    nsym = int(hbb[2])
    m = 8 * n_coded
    if m == 0 or nh + 2 * m > y.size:
        return None
    bits = stc.extract(y[nh:], m, p.h)
    try:
        blob = bytes(RSCodec(nsym).decode(_bits_to_bytes(bits))[0]) if nsym else _bits_to_bytes(bits)
        return decrypt(blob, password)
    except (ReedSolomonError, InvalidTag, ValueError, IndexError):
        return None
