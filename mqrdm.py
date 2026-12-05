"""
MQ-RDM: Multi-Quality Robust Dither Modulation steganography (research prototype).

Goal: hide an encrypted message in a grayscale image so that it survives JPEG
recompression by a channel whose quality factor (QF) is UNKNOWN but at least
QF_min (e.g. a social-network upload).

Pipeline (sender):
    message --AES-256-GCM (Argon2id key)--> blob
    blob --Reed-Solomon ECC--> codeword bytes --> bits
    [header: payload length, repeated R times] + bits
    bits --key-driven permutation--> embedding slots (block, DCT position)
    each slot: dither-modulation (QIM) on the 8x8 block-DCT coefficient,
               step = alpha * Q_pos(QF_min)  (Q = IJG luminance table at QF_min)
    pixel-domain lattice correction (PLC): after rounding to uint8, every slot
               whose coefficient drifted more than tol*Delta from its lattice
               point is pulled back by +-1 changes on the block pixels where
               the DCT basis is strongest; repeat up to n_iter times

Why it is robust for every channel QF >= QF_min:
    the channel's quantisation step q_pos(QF) <= Q_pos(QF_min), so the
    requantisation error is at most q/2 <= Delta / (2*alpha). The two QIM
    lattices are Delta/2 apart, so decoding is correct while the error is below
    Delta/4, i.e. alpha > 2 guarantees it up to rounding/clipping effects,
    which the feedback loop and the ECC absorb.

Receiver: block-DCT of the received (decompressed) image, QIM decode with the
same key-driven slots and dithers, majority-vote header, RS decode, AES-GCM
decrypt. GCM authentication tells whether extraction succeeded.
"""
from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn, idctn
from reedsolo import RSCodec, ReedSolomonError
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag

try:  # cryptography >= 44
    from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

    def _kdf(password: bytes, salt: bytes) -> bytes:
        return Argon2id(salt=salt, length=32, iterations=2, lanes=1,
                        memory_cost=19456).derive(password)
except ImportError:  # pragma: no cover
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

    def _kdf(password: bytes, salt: bytes) -> bytes:
        return Scrypt(salt=salt, length=32, n=2**14, r=8, p=1).derive(password)


# ----------------------------------------------------------------------------
# JPEG helpers
# ----------------------------------------------------------------------------
Q50_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], dtype=np.float64)

ZIGZAG = [(0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2),
          (2, 1), (3, 0), (4, 0), (3, 1), (2, 2), (1, 3), (0, 4)]


def quant_table(qf: int) -> np.ndarray:
    """IJG (libjpeg) luminance table scaled to quality factor qf."""
    qf = int(np.clip(qf, 1, 100))
    s = 5000 / qf if qf < 50 else 200 - 2 * qf
    return np.clip(np.floor((Q50_LUMA * s + 50) / 100), 1, 255)


def block_dct(img: np.ndarray) -> np.ndarray:
    """uint8 image (H,W) -> DCT blocks (nb_y, nb_x, 8, 8), JPEG convention."""
    h, w = img.shape
    b = img.astype(np.float64).reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3) - 128.0
    return dctn(b, axes=(2, 3), norm="ortho")


def block_idct(coef: np.ndarray) -> np.ndarray:
    """DCT blocks -> float image (not rounded)."""
    nby, nbx = coef.shape[:2]
    b = idctn(coef, axes=(2, 3), norm="ortho") + 128.0
    return b.transpose(0, 2, 1, 3).reshape(nby * 8, nbx * 8)


# ----------------------------------------------------------------------------
# Crypto + framing
# ----------------------------------------------------------------------------
SALT_LEN, NONCE_LEN = 16, 12
HDR_BITS, HDR_REP = 16, 7


def encrypt(message: bytes, password: str) -> bytes:
    salt, nonce = os.urandom(SALT_LEN), os.urandom(NONCE_LEN)
    key = _kdf(password.encode(), salt)
    return salt + nonce + AESGCM(key).encrypt(nonce, message, None)


def decrypt(blob: bytes, password: str) -> bytes:
    salt, nonce, ct = blob[:SALT_LEN], blob[SALT_LEN:SALT_LEN + NONCE_LEN], blob[SALT_LEN + NONCE_LEN:]
    key = _kdf(password.encode(), salt)
    return AESGCM(key).decrypt(nonce, ct, None)


def _bytes_to_bits(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8))


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits.astype(np.uint8)).tobytes()


# ----------------------------------------------------------------------------
# Parameters / key schedule
# ----------------------------------------------------------------------------
@dataclass
class Params:
    qf_min: int = 70          # lowest channel QF the stego must survive
    alpha: float = 2.5        # QIM step = alpha * Q(qf_min)
    n_pos: int = 4            # AC coefficients per block (zig-zag 1..n_pos)
    nsym: int = 32            # RS parity bytes per 255-byte chunk (0 = no ECC)
    n_iter: int = 10          # PLC iterations (0 = disabled)
    margin: int = 0           # optional pre-clip of cover to [margin, 255-margin]
    tol: float = 1 / 32       # feedback re-embeds slots farther than tol*Delta from their lattice

    @property
    def positions(self):
        return ZIGZAG[1:1 + self.n_pos]


def _key_schedule(password: str, n_slots: int, params: Params):
    seed = int.from_bytes(hashlib.sha256(b"MQ-RDM/perm|" + password.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_slots)
    dither_u = rng.random(n_slots)          # per-slot secret dither in [0,1) * Delta
    return perm, dither_u


def _slot_geometry(shape, params: Params):
    nby, nbx = shape[0] // 8, shape[1] // 8
    pos = params.positions
    by, bx, k = np.meshgrid(np.arange(nby), np.arange(nbx), np.arange(len(pos)), indexing="ij")
    by, bx, k = by.ravel(), bx.ravel(), k.ravel()
    u = np.array([p[0] for p in pos])[k]
    v = np.array([p[1] for p in pos])[k]
    q = quant_table(params.qf_min)
    delta = params.alpha * q[u, v]
    return by, bx, u, v, delta


# ----------------------------------------------------------------------------
# QIM
# ----------------------------------------------------------------------------
def _qim_embed(c, bit, delta, d):
    """Lattice for bit b: Delta*Z + d + b*Delta/2."""
    off = d + bit * delta / 2.0
    return delta * np.round((c - off) / delta) + off


def _qim_decode(c, delta, d):
    r = np.mod(c - d, delta)                 # in [0, Delta)
    dist0 = np.minimum(r, delta - r)
    r1 = np.mod(c - d - delta / 2.0, delta)
    dist1 = np.minimum(r1, delta - r1)
    return (dist1 < dist0).astype(np.uint8)


def capacity_bits(shape, params: Params) -> int:
    return (shape[0] // 8) * (shape[1] // 8) * params.n_pos


def max_message_bytes(shape, params: Params) -> int:
    """Largest plaintext that fits (after crypto + ECC + header)."""
    free = (capacity_bits(shape, params) - HDR_BITS * HDR_REP) // 8
    best = 0
    for m in range(0, free):
        blob = SALT_LEN + NONCE_LEN + 16 + m
        coded = blob + params.nsym * int(np.ceil(blob / (255 - params.nsym))) if params.nsym else blob
        if coded <= free:
            best = m
        else:
            break
    return best


# ----------------------------------------------------------------------------
# Embed / extract
# ----------------------------------------------------------------------------
def embed(cover: np.ndarray, message: bytes, password: str, params: Params = Params()):
    """Return (stego uint8 image, info dict)."""
    assert cover.ndim == 2 and cover.dtype == np.uint8
    h, w = (cover.shape[0] // 8) * 8, (cover.shape[1] // 8) * 8
    img = cover[:h, :w].copy()
    if params.margin:
        img = np.clip(img, params.margin, 255 - params.margin).astype(np.uint8)

    blob = encrypt(message, password)
    coded = bytes(RSCodec(params.nsym).encode(blob)) if params.nsym else blob
    if len(coded) >= 2 ** HDR_BITS:
        raise ValueError("payload too large for header")
    hdr = np.unpackbits(np.array([len(coded) >> 8, len(coded) & 255], dtype=np.uint8))
    bits = np.concatenate([np.tile(hdr, HDR_REP), _bytes_to_bits(coded)])

    by, bx, u, v, delta = _slot_geometry(img.shape, params)
    n_slots = by.size
    if bits.size > n_slots:
        raise ValueError(f"message needs {bits.size} bits, capacity is {n_slots}")
    perm, du = _key_schedule(password, n_slots, params)
    sel = perm[:bits.size]
    sby, sbx, su, sv, sdel = by[sel], bx[sel], u[sel], v[sel], delta[sel]
    sd = du[sel] * sdel

    coef = block_dct(img)
    coef[sby, sbx, su, sv] = _qim_embed(coef[sby, sbx, su, sv], bits, sdel, sd)
    stego = np.clip(np.round(block_idct(coef)), 0, 255).astype(np.uint8)

    # Pixel-domain lattice correction (PLC).
    # Rounding to uint8 pulls embedded coefficients off their lattice points,
    # and the error is NOT small random noise: a coefficient change whose
    # per-pixel contribution is < 0.5 is erased entirely by rounding. So we
    # correct directly in the pixel domain: for every slot whose residual
    # exceeds tol*Delta, apply +-1 to the block pixels where the DCT basis
    # function has the largest magnitude (and the right sign) until the
    # residual is cancelled. Each +-1 is the smallest possible pixel change.
    target = coef[sby, sbx, su, sv].copy()
    it, n_fixed = 0, 0
    for it in range(params.n_iter):
        cur = block_dct(stego)[sby, sbx, su, sv]
        resid = target - cur
        weak = np.where(np.abs(resid) > params.tol * sdel)[0]
        if weak.size == 0:
            break
        st = stego.astype(np.int16)
        for i in weak:
            y0, x0 = sby[i] * 8, sbx[i] * 8
            blk = st[y0:y0 + 8, x0:x0 + 8]
            B = _BASIS[su[i], sv[i]]
            # pixel step d = sign(resid)*sign(B) moves the coefficient by |B| toward target
            d = (np.sign(resid[i]) * np.sign(B)).astype(np.int16)
            room = ((d > 0) & (blk < 255)) | ((d < 0) & (blk > 0))
            gain = np.where(room & (d != 0), np.abs(B), 0).ravel()
            order = np.argsort(-gain)
            csum = np.cumsum(gain[order])
            k = int(np.searchsorted(csum, abs(resid[i]) - 0.5 * params.tol * sdel[i])) + 1
            k = min(k, int((gain > 0).sum()))
            st[y0:y0 + 8, x0:x0 + 8] = _apply(blk, order[:k], d.ravel()[order[:k]])
        stego = np.clip(st, 0, 255).astype(np.uint8)
        n_fixed += weak.size

    cur = block_dct(stego)[sby, sbx, su, sv]
    info = dict(payload_bits=int(bits.size), message_bytes=len(message), coded_bytes=len(coded),
                capacity_bits=int(n_slots), iterations=it + 1 if params.n_iter else 0,
                residual_max=float(np.max(np.abs(target - cur) / sdel)),
                bits=bits,
                bpp=bits.size / (h * w), net_bpp=8 * len(message) / (h * w))
    return stego, info


def _apply(blk: np.ndarray, idx: np.ndarray, steps: np.ndarray) -> np.ndarray:
    out = blk.copy().ravel()
    out[idx] += steps
    return out.reshape(8, 8)


def _dct_basis() -> np.ndarray:
    """_BASIS[u, v] = 8x8 pixel pattern whose inner product gives coef (u, v)."""
    a = np.array([np.sqrt(1 / 8)] + [np.sqrt(2 / 8)] * 7)
    x = np.arange(8)
    c = a[:, None] * np.cos((2 * x[None, :] + 1) * np.arange(8)[:, None] * np.pi / 16)  # (u, x)
    return np.einsum("ux,vy->uvxy", c, c)


_BASIS = _dct_basis()


def extract_bits(stego: np.ndarray, password: str, n_bits: int, params: Params = Params()) -> np.ndarray:
    h, w = (stego.shape[0] // 8) * 8, (stego.shape[1] // 8) * 8
    img = stego[:h, :w]
    by, bx, u, v, delta = _slot_geometry(img.shape, params)
    perm, du = _key_schedule(password, by.size, params)
    sel = perm[:n_bits]
    coef = block_dct(img)
    return _qim_decode(coef[by[sel], bx[sel], u[sel], v[sel]], delta[sel], du[sel] * delta[sel])


def extract(stego: np.ndarray, password: str, params: Params = Params()):
    """Return message bytes, or None if extraction/authentication fails."""
    h, w = (stego.shape[0] // 8) * 8, (stego.shape[1] // 8) * 8
    n_slots = capacity_bits((h, w), params)
    hdr_bits = extract_bits(stego, password, HDR_BITS * HDR_REP, params).reshape(HDR_REP, HDR_BITS)
    hdr = (hdr_bits.sum(0) * 2 > HDR_REP).astype(np.uint8)
    n_coded = int(_bits_to_bytes(hdr)[0]) << 8 | int(_bits_to_bytes(hdr)[1])
    total = HDR_BITS * HDR_REP + 8 * n_coded
    if n_coded == 0 or total > n_slots:
        return None
    bits = extract_bits(stego, password, total, params)[HDR_BITS * HDR_REP:]
    coded = _bits_to_bytes(bits)
    try:
        blob = bytes(RSCodec(params.nsym).decode(coded)[0]) if params.nsym else coded
        return decrypt(blob, password)
    except (ReedSolomonError, InvalidTag, ValueError, IndexError):
        return None
