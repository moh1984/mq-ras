"""
Sign-based robust steganography baseline (Qiao et al., Signal Processing 2021,
"Robust steganography resisting JPEG compression by improving selection of cover
element"), re-implemented in this project's framework for an equal-payload
comparison. Not the authors' original code; it reproduces the defining idea.

Defining idea: the SIGN of a DCT coefficient is far more stable under JPEG
recompression than its least-significant bit (we measured < 0.1% sign flips for
|c| >= 2 across QF 70-95). So the payload bit is carried by the sign of AC
coefficients: bit(c) = 1 if c > 0 else 0.

To avoid the robust-set desynchronisation that a pure magnitude threshold would
cause (set membership shifts ~0.5% across recompression), we embed at FIXED
key-selected positions and, for every position the code changes, force the
coefficient to magnitude >= T with the required sign. Syndrome-trellis codes
with distortion cost |new - c| steer the changes to the cheapest coefficients
(already the right sign and already >= T cost nothing; a zero coefficient costs
T), minimising distortion while guaranteeing robustness. A Reed-Solomon outer
code absorbs the residual ~0.1% sign flips of small coefficients; AES-256-GCM
authenticated encryption and the same header framing match the other methods.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from reedsolo import RSCodec, ReedSolomonError
from cryptography.exceptions import InvalidTag

import stc
from mqrdm import encrypt, decrypt, quant_table, _bytes_to_bits, _bits_to_bytes
from mqrdm_jpeg import (to_jpeg_bytes, decode, read_coefs, write_coefs, read_grid,
                        channel, HDR_BITS, HDR_REP, _stretch)


@dataclass
class SParams:
    qf_min: int = 70
    T: int = 2             # forced minimum magnitude of a changed coefficient
    nsym: int = 48
    h: int = 7
    w_max: int = 12
    verify_qfs: tuple = (70, 75, 80, 85, 90, 95)
    max_retries: int = 4
    max_nsym: int = 128
    verify: bool = True


def _elements(shape_blocks, password):
    nby, nbx = shape_blocks
    by, bx, k = np.meshgrid(np.arange(nby), np.arange(nbx), np.arange(1, 64), indexing="ij")
    by, bx, k = by.ravel(), bx.ravel(), k.ravel()
    seed = int.from_bytes(_stretch(password, b"sign-perm")[:8], "big")
    perm = np.random.default_rng(seed).permutation(by.size)
    return by[perm], bx[perm], k[perm] // 8, k[perm] % 8


def _bit(c):
    return (c > 0).astype(np.uint8)


def embed(cover, message: bytes, password: str, p: SParams = SParams()):
    cover_jpeg = cover if isinstance(cover, (bytes, bytearray)) else to_jpeg_bytes(cover, p.qf_min)
    j, Y0, q = read_coefs(cover_jpeg)
    by, bx, u, v = _elements(Y0.shape[:2], password)
    c0 = Y0[by, bx, u, v].astype(np.int32)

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
            raise ValueError("message too large for sign baseline")

        x = _bit(c0)
        # Every changed position is forced onto a robust sign-lattice point
        # (|c| >= T with the required sign), which makes the sign decodable at any
        # channel quality but creates non-zero coefficients. STC with cost equal to
        # the forcing distortion steers changes to the cheapest (already-robust,
        # already-correct-sign) coefficients. This is a desync-free, robustness-first
        # realisation of the sign-based family; magnitude-preserving variants that
        # improve security need side information / location features (see §6.3).
        def target(bit, carr):
            mag = np.maximum(np.abs(carr), p.T)
            return np.where(bit == 1, mag, -mag)
        yh = hdr_bits
        xp = x[nh:]
        cost_flip = np.abs(target(1 - xp, c0[nh:]) - c0[nh:]).astype(np.float64)
        cost_flip = np.where(wet[nh:], 1e8, np.maximum(cost_flip, 1e-3))
        n_use = min(xp.size, msg_bits.size * p.w_max)
        yp_used, _ = stc.embed(xp[:n_use], cost_flip[:n_use], msg_bits, p.h)
        yp = xp.copy(); yp[:n_use] = yp_used[:n_use]
        y = np.concatenate([yh, yp])

        Y = Y0.copy()
        newc = c0.copy()
        flip = np.where(y != x)[0]
        newc[flip] = target(y, c0)[flip]
        Y[by, bx, u, v] = newc
        stego = write_coefs(j, Y)

        if not p.verify:
            break
        bad = np.zeros(by.size, dtype=bool); all_ok = True
        for qf in (None,) + tuple(p.verify_qfs):
            r = read_grid(channel(stego, qf), p.qf_min)
            bad |= _bit(r[by, bx, u, v].astype(np.int32)) != y
            if extract(channel(stego, qf), password, p) != message:
                all_ok = False
        if all_ok:
            break
        tries += 1; wet |= bad
        if tries >= p.max_retries:
            if nsym >= p.max_nsym:
                break
            nsym, tries = min(2 * nsym if nsym else 16, p.max_nsym), 0; wet[:] = False

    nzac = int((Y0 != 0).sum() - (Y0[:, :, 0, 0] != 0).sum())
    info = dict(changes=int((Y != Y0).sum()), nsym=nsym,
                payload_bits=int(hdr_bits.size + msg_bits.size),
                bpnzac=(hdr_bits.size + msg_bits.size) / max(nzac, 1),
                verified=bool(p.verify and all_ok) if p.verify else None)
    return stego, cover_jpeg, info


def extract(received, password: str, p: SParams = SParams()):
    img = decode(received) if isinstance(received, (bytes, bytearray)) else received
    Yr = read_grid(img, p.qf_min)
    by, bx, u, v = _elements(Yr.shape[:2], password)
    y = _bit(Yr[by, bx, u, v].astype(np.int32))
    nh = HDR_BITS * HDR_REP
    hb = (y[:nh].reshape(HDR_REP, HDR_BITS).sum(0) * 2 > HDR_REP).astype(np.uint8)
    hbb = _bits_to_bytes(hb)
    n_coded = int(hbb[0]) << 8 | int(hbb[1]); nsym = int(hbb[2])
    m = 8 * n_coded
    if m == 0 or nh + 2 * m > y.size:
        return None
    n_use = min(y.size - nh, m * p.w_max)
    bits = stc.extract(y[nh:nh + n_use], m, p.h)
    try:
        blob = bytes(RSCodec(nsym).decode(_bits_to_bytes(bits))[0]) if nsym else _bits_to_bytes(bits)
        return decrypt(blob, password)
    except (ReedSolomonError, InvalidTag, ValueError, IndexError):
        return None
