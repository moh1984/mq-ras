"""
MQ-RDM v0.2 — adaptive, multi-quality robust JPEG steganography.

Cover   : a grayscale JPEG at quality QF_min (or any image, compressed to QF_min).
Channel : decompression + JPEG recompression at an UNKNOWN quality QF_c >= QF_min.
Idea    : "upward" robustness. The stego lives on the QF_min quantisation grid;
          recompression on a finer grid (QF_c >= QF_min) moves each coefficient
          by less than half a QF_min step, so the receiver recovers it by
          re-quantising the received image with the QF_min table.
Security: payload bits are the parities of AC coefficients, embedded with
          syndrome-trellis codes (STC) under UERD distortion costs, so the few
          +-1 changes go to textured blocks and coarse-quantised coefficients.
Robust  : (1) overflow-aware costs (blocks near 0/255 are expensive),
          (2) Reed-Solomon outer code (STC errors are local, <= h message bits),
          (3) multi-quality channel-in-the-loop verification: the sender
              simulates JPEG at every QF in `verify_qfs`; elements that are read
              wrongly are made "wet" (prohibitive cost) and the embedding is
              redone; if the budget runs out the RS redundancy is doubled.
          The stego is only released once it decodes at every simulated quality.
"""
from __future__ import annotations

import hashlib
import io
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
import jpeglib
from PIL import Image
from reedsolo import RSCodec, ReedSolomonError
from cryptography.exceptions import InvalidTag

import stc
import channels as CH
from mqrdm import encrypt, decrypt, block_dct, quant_table, _bytes_to_bits, _bits_to_bytes

HDR_LEN_BITS, HDR_NSYM_BITS, HDR_REP = 16, 8, 7
HDR_BITS = HDR_LEN_BITS + HDR_NSYM_BITS


@dataclass
class JParams:
    qf_min: int = 70
    nsym: int = 32                 # initial RS parity bytes per 255-byte codeword
    h: int = 7                     # STC constraint height
    verify_qfs: tuple = (70, 75, 80, 85, 90, 95)
    max_retries: int = 4           # re-embeddings per RS level
    max_nsym: int = 128
    overflow_penalty: float = 10.0
    min_q: int = 12                # use only AC positions whose QF_min step >= min_q (robust)
    max_freq: int = 99             # ... and whose frequency u+v <= max_freq (avoid detectable sparse high freqs)
    w_max: int = 12                # STC exposes at most m*w_max elements to channel errors
    adaptive: bool = True          # False: direct parity embedding at keyed positions (ablation)
    verify: bool = True            # False: no channel-in-the-loop (ablation)
    # --- v2.1 additions (encoder-robust variant, MQ-RAS-E) -------------------
    verify_channels: tuple = ()    # explicit (encoder, qf) pairs, qf None = lossless; () -> Pillow at verify_qfs
    cover_families: tuple = ()     # encoder families whose QF_min tables form the cover grid (envelope); () -> IJG
    strict: bool = True            # raise CoverUnsuitable instead of returning an unverified stego


class CoverUnsuitable(RuntimeError):
    """The stego did not decode at every verification channel. Nothing should be
    sent; choose another cover. The best-effort stego is attached for experiments."""

    def __init__(self, stego, cover_jpeg, info):
        super().__init__(f"cover unsuitable: verification failed (nsym={info['nsym']}); choose another cover")
        self.stego, self.cover_jpeg, self.info = stego, cover_jpeg, info


def cover_table(p) -> np.ndarray:
    """Quantisation grid of the cover/stego (known to both sides from the parameters)."""
    if p.cover_families:
        return CH.envelope(p.cover_families, p.qf_min)
    return quant_table(p.qf_min)


def _verify_channels(p):
    if p.verify_channels:
        return tuple(p.verify_channels)
    return (("pil", None),) + tuple(("pil", q) for q in p.verify_qfs)


_QV = (70, 75, 80, 85, 90, 95)
PRESETS = {
    # the configuration evaluated in the manuscript (verification with one encoder)
    "paper": JParams(),
    # MQ-RAS-T6: envelope cover grid over three table families + verification with
    # three encoders (Pillow/IJG, mozjpeg MS-SSIM tables, mozjpeg default with trellis)
    "encoder-robust": JParams(cover_families=("ijg", "moz2", "moz3"), w_max=6,
                              verify_channels=(("pil", None),)
                              + tuple((e, q) for e in ("pil", "moz2", "moz3t") for q in _QV)),
}


# ---------------------------------------------------------------- JPEG I/O
def to_jpeg_bytes(img: np.ndarray, qf: int) -> bytes:
    b = io.BytesIO()
    Image.fromarray(img).save(b, "JPEG", quality=qf)
    return b.getvalue()


def decode(jpeg_bytes: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(jpeg_bytes)).convert("L"))


def channel(jpeg_or_img, qf):
    """Simulated platform: decompress, recompress at qf (None = lossless)."""
    img = decode(jpeg_or_img) if isinstance(jpeg_or_img, (bytes, bytearray)) else jpeg_or_img
    return img if qf is None else decode(to_jpeg_bytes(img, qf))


def read_coefs(jpeg_bytes: bytes):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(jpeg_bytes)
        p = f.name
    try:
        j = jpeglib.read_dct(p)
        return j, j.Y.copy(), j.qt[0].astype(np.float64)
    finally:
        os.unlink(p)


def write_coefs(j, Y) -> bytes:
    j.Y = Y.astype(np.int16)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        p = f.name
    try:
        j.write_dct(p)
        with open(p, "rb") as f:
            return f.read()
    finally:
        os.unlink(p)


# ---------------------------------------------------------------- receiver-side reading
def read_grid(img: np.ndarray, qf_min) -> np.ndarray:
    """Quantised coefficients of any received image on the cover grid
    (qf_min: an IJG quality, or an explicit 8x8 table)."""
    h, w = (img.shape[0] // 8) * 8, (img.shape[1] // 8) * 8
    c = block_dct(img[:h, :w])
    q = qf_min if isinstance(qf_min, np.ndarray) else quant_table(qf_min)
    return np.round(c / q).astype(np.int32)


# ---------------------------------------------------------------- key schedule
# The element permutation and the per-element change signs are secret: an
# attacker who does not know them cannot locate the payload. They are derived
# from the password with Argon2id (a memory-hard KDF) so that guessing the
# password is as costly as for the payload key, using a deterministic,
# domain-separated salt so sender and receiver agree. A SHA-256 fallback keeps
# the code runnable where Argon2id is unavailable.
try:
    from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

    def _stretch(password: str, purpose: bytes) -> bytes:
        salt = hashlib.sha256(b"MQ-RAS/salt|" + purpose).digest()[:16]
        return Argon2id(salt=salt, length=32, iterations=2, lanes=1,
                        memory_cost=19456).derive(password.encode())
except Exception:  # pragma: no cover
    def _stretch(password: str, purpose: bytes) -> bytes:
        return hashlib.sha256(b"MQ-RAS/fallback|" + purpose + b"|" + password.encode()).digest()


_KEYCACHE: dict = {}


def _key_material(password: str):
    """(permutation seed, sign seed), cached per password within a run."""
    if password not in _KEYCACHE:
        _KEYCACHE[password] = (
            int.from_bytes(_stretch(password, b"perm")[:8], "big"),
            int.from_bytes(_stretch(password, b"sign")[:8], "big"))
    return _KEYCACHE[password]


def _positions(p):
    q = cover_table(p).ravel()
    return np.array([k for k in range(1, 64)
                     if q[k] >= p.min_q and (k // 8) + (k % 8) <= p.max_freq])


def _elements(shape_blocks, password, p):
    nby, nbx = shape_blocks
    by, bx, k = np.meshgrid(np.arange(nby), np.arange(nbx), _positions(p), indexing="ij")
    by, bx, k = by.ravel(), bx.ravel(), k.ravel()
    perm_seed, _ = _key_material(password)
    perm = np.random.default_rng(perm_seed).permutation(by.size)
    return by[perm], bx[perm], k[perm] // 8, k[perm] % 8


# ---------------------------------------------------------------- costs
def uerd_costs(Y, q, img):
    """UERD-style costs for AC coefficients + overflow awareness.

    Follows UERD (Guo et al., 2015): cost = quantisation step / (block AC energy
    + 0.25 * neighbour energies). NOTE: this uses the four-neighbour (von Neumann)
    block neighbourhood, whereas the original UERD sums over the eight-block (3x3)
    neighbourhood. This lighter variant is intentional; MQ-RAS's robustness comes
    from the robust position set and the exposure cap, not this cost choice."""
    nby, nbx = Y.shape[:2]
    E = np.abs(Y * q)
    E[:, :, 0, 0] = 0
    D = E.sum(axis=(2, 3))
    Dp = np.pad(D, 1, mode="edge")
    denom = D + 0.25 * (Dp[:-2, 1:-1] + Dp[2:, 1:-1] + Dp[1:-1, :-2] + Dp[1:-1, 2:])
    rho = q[None, None, :, :] / (denom[:, :, None, None] + 1e-6)
    # blocks whose decompressed pixels touch 0 or 255 are prone to overflow
    h, w = nby * 8, nbx * 8
    pb = img[:h, :w].reshape(nby, 8, nbx, 8).transpose(0, 2, 1, 3)
    sat = ((pb <= 2) | (pb >= 253)).any(axis=(2, 3))
    return rho, sat


# ---------------------------------------------------------------- embed / extract
def embed(cover, message: bytes, password: str, p: JParams = JParams()):
    """cover: uint8 grayscale image (compressed to QF_min) or JPEG bytes at QF_min.
    Returns (stego JPEG bytes, cover JPEG bytes, info)."""
    qtab = cover_table(p)
    if isinstance(cover, (bytes, bytearray)):
        cover_jpeg = cover
    elif p.cover_families:
        cover_jpeg = CH.encode(cover, "turbo", qtab)
    else:
        cover_jpeg = to_jpeg_bytes(cover, p.qf_min)
    j, Y0, q = read_coefs(cover_jpeg)
    if not np.allclose(q, qtab):
        raise ValueError("cover JPEG must use the cover table implied by the parameters")
    img0 = decode(cover_jpeg)
    nby, nbx = Y0.shape[:2]
    by, bx, u, v = _elements((nby, nbx), password, p)
    rho_all, sat = uerd_costs(Y0, q, img0)
    rho = rho_all[by, bx, u, v] * np.where(sat[by, bx], p.overflow_penalty, 1.0)
    _, sign_seed = _key_material(password)
    rng = np.random.default_rng(sign_seed)
    signs = np.where(rng.random(by.size) < 0.5, -1, 1)

    blob = encrypt(message, password)
    nsym = p.nsym
    wet = np.zeros(by.size, dtype=bool)
    tries = 0
    while True:
        coded = bytes(RSCodec(nsym).encode(blob)) if nsym else blob
        hdr = np.concatenate([
            np.unpackbits(np.array([len(coded) >> 8, len(coded) & 255], dtype=np.uint8)),
            np.unpackbits(np.array([nsym], dtype=np.uint8))])
        hdr_bits = np.tile(hdr, HDR_REP)
        msg_bits = _bytes_to_bits(coded)
        nh = hdr_bits.size
        if nh + msg_bits.size * 2 > by.size:
            raise ValueError("message too large for this cover")

        Y = Y0.copy()
        x = (Y0[by, bx, u, v] & 1).astype(np.uint8)
        # header: direct parity on the first nh keyed elements
        yh = hdr_bits
        # payload: STC (adaptive) or direct parity on the next elements (ablation)
        xp = x[nh:]
        rp = np.where(wet[nh:], 1e8, rho[nh:])
        if p.adaptive:
            n_use = min(xp.size, msg_bits.size * p.w_max)
            yp_used, _ = stc.embed(xp[:n_use], rp[:n_use], msg_bits, p.h)
            yp = xp.copy()
            yp[:n_use] = yp_used[:n_use]
        else:
            yp = xp.copy()
            yp[:msg_bits.size] = msg_bits
        y = np.concatenate([yh, yp])
        flip = np.where(y != x)[0]
        c = Y[by[flip], bx[flip], u[flip], v[flip]].astype(np.int32)
        s = signs[flip]
        s = np.where(np.abs(c + s) > 1023, -s, s)
        Y[by[flip], bx[flip], u[flip], v[flip]] = c + s
        stego = write_coefs(j, Y)

        if not p.verify:
            break
        # multi-quality channel-in-the-loop verification
        bad = np.zeros(by.size, dtype=bool)
        all_ok = True
        for enc, qf in _verify_channels(p):
            rec = CH.channel(stego, enc, qf)
            r = read_grid(rec, qtab)
            yr = (r[by, bx, u, v] & 1).astype(np.uint8)
            bad |= yr != y
            if extract(rec, password, p) != message:
                all_ok = False
        if all_ok:
            break
        tries += 1
        wet |= bad
        if tries >= p.max_retries:
            if nsym >= p.max_nsym:
                break                       # give up: release best effort
            nsym, tries = min(2 * nsym if nsym else 16, p.max_nsym), 0
            wet[:] = False

    n_changes = int((Y != Y0).sum())
    nzac = int((Y0[:, :, :, :] != 0).sum() - (Y0[:, :, 0, 0] != 0).sum())
    info = dict(changes=n_changes, nzac=nzac, payload_bits=int(hdr_bits.size + msg_bits.size),
                bpnzac=(hdr_bits.size + msg_bits.size) / max(nzac, 1), nsym=nsym,
                retries=tries, verified=bool(p.verify and all_ok) if p.verify else None)
    if p.verify and p.strict and not info["verified"]:
        raise CoverUnsuitable(stego, cover_jpeg, info)
    return stego, cover_jpeg, info


def extract(received, password: str, p: JParams = JParams()):
    img = decode(received) if isinstance(received, (bytes, bytearray)) else received
    Yr = read_grid(img, cover_table(p))
    by, bx, u, v = _elements(Yr.shape[:2], password, p)
    y = (Yr[by, bx, u, v] & 1).astype(np.uint8)
    nh = HDR_BITS * HDR_REP
    hb = (y[:nh].reshape(HDR_REP, HDR_BITS).sum(0) * 2 > HDR_REP).astype(np.uint8)
    hb_bytes = _bits_to_bytes(hb)
    n_coded = int(hb_bytes[0]) << 8 | int(hb_bytes[1])
    nsym = int(hb_bytes[2])
    m = 8 * n_coded
    if m == 0 or nh + 2 * m > y.size:
        return None
    if p.adaptive:
        n_use = min(y.size - nh, m * p.w_max)
        bits = stc.extract(y[nh:nh + n_use], m, p.h)
    else:
        bits = y[nh:nh + m]
    coded = _bits_to_bytes(bits)
    try:
        blob = bytes(RSCodec(nsym).decode(coded)[0]) if nsym else coded
        return decrypt(blob, password)
    except (ReedSolomonError, InvalidTag, ValueError, IndexError):
        return None
