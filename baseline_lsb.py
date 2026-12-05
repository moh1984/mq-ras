"""
Baseline: random-LSB replacement in the spatial domain, the approach used by
OpenStego's default RandomLSB plugin. Same AES-GCM encryption and header
framing as MQ-RDM, no error correction, so the comparison isolates the
embedding domain.
"""
import hashlib

import numpy as np
from cryptography.exceptions import InvalidTag

from mqrdm import encrypt, decrypt, HDR_BITS, HDR_REP, _bytes_to_bits, _bits_to_bytes


def _perm(password: str, n: int):
    seed = int.from_bytes(hashlib.sha256(b"LSB/perm|" + password.encode()).digest()[:8], "big")
    return np.random.default_rng(seed).permutation(n)


def embed(cover: np.ndarray, message: bytes, password: str):
    blob = encrypt(message, password)
    hdr = np.unpackbits(np.array([len(blob) >> 8, len(blob) & 255], dtype=np.uint8))
    bits = np.concatenate([np.tile(hdr, HDR_REP), _bytes_to_bits(blob)])
    flat = cover.ravel().copy()
    idx = _perm(password, flat.size)[:bits.size]
    flat[idx] = (flat[idx] & 0xFE) | bits
    return flat.reshape(cover.shape), dict(payload_bits=int(bits.size), bpp=bits.size / cover.size, bits=bits)


def extract_bits(stego, password, n_bits):
    idx = _perm(password, stego.size)[:n_bits]
    return stego.ravel()[idx] & 1


def extract(stego: np.ndarray, password: str):
    h = extract_bits(stego, password, HDR_BITS * HDR_REP).reshape(HDR_REP, HDR_BITS)
    hdr = (h.sum(0) * 2 > HDR_REP).astype(np.uint8)
    b = _bits_to_bytes(hdr)
    n = b[0] << 8 | b[1]
    total = HDR_BITS * HDR_REP + 8 * n
    if n == 0 or total > stego.size:
        return None
    blob = _bits_to_bytes(extract_bits(stego, password, total)[HDR_BITS * HDR_REP:])
    try:
        return decrypt(blob, password)
    except (InvalidTag, ValueError):
        return None
