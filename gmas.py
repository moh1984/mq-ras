"""
GMAS-style baseline (generalized dither modulation, upward robust).

Re-implemented from the published descriptions of DMAS (Zhang et al., MTAP 2018)
and GMAS (Yu et al., Signal Processing 2020) as summarised by Zeng et al.
(overflow-suppression / ROAST paper) and Yin & Ke (TSIPN 2021). NOT the authors'
code. Defining elements kept:

  * Upward robust, black-box: the cover is a JPEG at a fixed quality QF_cover and
    the channel quality is only assumed to be >= QF_cover; no channel knowledge.
  * Dither modulation on the cover's own quantisation step: a coefficient's bit is
    the parity of its quantisation-interval index; a change moves it to the centre
    of an adjacent interval of the other parity, i.e. a +-1 change of the quantised
    coefficient.
  * GMAS embedding domain: DCT positions with i + j in {7, 8, 9} in GMAS's 1-based
    indexing, i.e. i + j in {5, 6, 7} with 0-based indices.
  * GMAS asymmetric costs: rho+ = lam*rho if C < dbar/q else rho, and
    rho- = lam*rho if C > dbar/q else rho, where dbar is the DCT of the cover
    filtered with a 3x3 mean (the "reference image").
  * Reed-Solomon outer code + STC; no exposure cap, no verification.

Simplifications (stated in the paper): binary STC that, for each element, takes
the cheaper direction (min(rho+, rho-)) instead of ternary double-layered STC; the
symmetric cost rho is UERD (as in MQ-RAS); lam = 0.5 (our choice); the same
encryption and header framing as the other methods.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter
from reedsolo import RSCodec, ReedSolomonError
from cryptography.exceptions import InvalidTag

import stc
from mqrdm import encrypt, decrypt, block_dct, quant_table, _bytes_to_bits, _bits_to_bytes
from mqrdm_jpeg import (to_jpeg_bytes, decode, read_coefs, write_coefs, read_grid,
                        uerd_costs, HDR_BITS, HDR_REP, _stretch)

# GMAS: "coefficients d_{i,j} satisfying i+j = 7, 8, 9" with 1-based indices (1..8, d_{1,1} = DC),
# i.e. i+j in {5, 6, 7} with the 0-based indices used here (21 positions).
POSITIONS = [(i, j) for i in range(8) for j in range(8) if i + j in (5, 6, 7)]


@dataclass
class GParams:
    qf_cover: int = 70
    nsym: int = 48
    h: int = 7
    lam: float = 0.5


def _elements(shape_blocks, password):
    nby, nbx = shape_blocks
    uu = np.array([p[0] for p in POSITIONS]); vv = np.array([p[1] for p in POSITIONS])
    by, bx, idx = np.meshgrid(np.arange(nby), np.arange(nbx), np.arange(len(POSITIONS)), indexing="ij")
    by, bx, idx = by.ravel(), bx.ravel(), idx.ravel()
    seed = int.from_bytes(_stretch(password, b"gmas-perm")[:8], "big")
    perm = np.random.default_rng(seed).permutation(by.size)
    return by[perm], bx[perm], uu[idx][perm], vv[idx][perm]


def embed(cover, message: bytes, password: str, p: GParams = GParams()):
    cover_jpeg = cover if isinstance(cover, (bytes, bytearray)) else to_jpeg_bytes(cover, p.qf_cover)
    j, Y0, q = read_coefs(cover_jpeg)
    img0 = decode(cover_jpeg)
    by, bx, u, v = _elements(Y0.shape[:2], password)
    rho_all, _ = uerd_costs(Y0, q, img0)
    rho = rho_all[by, bx, u, v]
    # reference image: 3x3 mean filter of the decompressed cover; its DCT in quantised units
    h, w = Y0.shape[0] * 8, Y0.shape[1] * 8
    ref = uniform_filter(img0[:h, :w].astype(np.float64), size=3, mode="reflect")
    dref = block_dct(ref) / q
    C = Y0[by, bx, u, v].astype(np.float64)
    r = dref[by, bx, u, v]
    rho_p = np.where(C < r, p.lam * rho, rho)
    rho_m = np.where(C > r, p.lam * rho, rho)
    sseed = int.from_bytes(_stretch(password, b"gmas-sign")[:8], "big")
    tie = np.where(np.random.default_rng(sseed).random(by.size) < 0.5, -1, 1)
    sign = np.where(rho_p < rho_m, 1, np.where(rho_m < rho_p, -1, tie))
    cost = np.minimum(rho_p, rho_m)

    blob = encrypt(message, password)
    coded = bytes(RSCodec(p.nsym).encode(blob)) if p.nsym else blob
    hdr = np.concatenate([np.unpackbits(np.array([len(coded) >> 8, len(coded) & 255], dtype=np.uint8)),
                          np.unpackbits(np.array([p.nsym], dtype=np.uint8))])
    hdr_bits = np.tile(hdr, HDR_REP)
    msg_bits = _bytes_to_bits(coded)
    nh = hdr_bits.size
    if nh + msg_bits.size * 2 > by.size:
        raise ValueError("message too large for the GMAS domain")

    Y = Y0.copy()
    x = (Y0[by, bx, u, v] & 1).astype(np.uint8)
    yp, _ = stc.embed(x[nh:], cost[nh:], msg_bits, p.h)
    y = np.concatenate([hdr_bits, yp])
    flip = np.where(y != x)[0]
    c = Y[by[flip], bx[flip], u[flip], v[flip]].astype(np.int32)
    s = sign[flip]
    s = np.where(np.abs(c + s) > 1023, -s, s)
    Y[by[flip], bx[flip], u[flip], v[flip]] = c + s
    stego = write_coefs(j, Y)
    nzac = int((Y0 != 0).sum() - (Y0[:, :, 0, 0] != 0).sum())
    info = dict(changes=int((Y != Y0).sum()), nsym=p.nsym,
                payload_bits=int(nh + msg_bits.size), bpnzac=(nh + msg_bits.size) / max(nzac, 1))
    return stego, cover_jpeg, info


def extract(received, password: str, p: GParams = GParams()):
    img = decode(received) if isinstance(received, (bytes, bytearray)) else received
    Yr = read_grid(img, p.qf_cover)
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
