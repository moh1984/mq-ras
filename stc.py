"""
Syndrome-trellis codes (Filler, Judas, Fridrich, IEEE TIFS 2011), binary version.

embed(x, rho, msg, h) -> y  minimising sum(rho[x != y]) subject to H y = msg
extract(y, m, h)      -> msg = H y

H is built from an h x w submatrix H_hat placed along the diagonal (one block
per message bit, truncated at the bottom), w = len(x) // m. Only the first m*w
cover elements are used; the caller permutes elements with a secret key.
"""
import numpy as np
from numba import njit

INF = 1e30


def hhat_columns(h: int, w: int, seed: int = 1) -> np.ndarray:
    """w random h-bit columns with the top and bottom bits set (good practice)."""
    rng = np.random.default_rng(seed + 1000 * h + w)
    cols = rng.integers(0, 2 ** h, w, dtype=np.int64)
    return cols | 1 | (1 << (h - 1))


@njit(cache=True)
def _viterbi(x, rho, msg, cols, h, w):
    m = msg.size
    n = m * w
    S = 1 << h
    wght = np.full(S, INF)
    wght[0] = 0.0
    new = np.empty(S)
    path = np.zeros((n, S), dtype=np.uint8)
    idx = 0
    for i in range(m):
        hmax = min(h, m - i)
        mask = (1 << hmax) - 1
        for j in range(w):
            col = cols[j] & mask
            c0 = rho[idx] if x[idx] == 1 else 0.0   # cost of y = 0
            c1 = rho[idx] if x[idx] == 0 else 0.0   # cost of y = 1
            for k in range(S):
                w0 = wght[k] + c0
                w1 = wght[k ^ col] + c1
                if w1 < w0:
                    new[k] = w1
                    path[idx, k] = 1
                else:
                    new[k] = w0
                    path[idx, k] = 0
            for k in range(S):
                wght[k] = new[k]
            idx += 1
        # prune: the lowest syndrome bit must equal msg[i]
        half = S >> 1
        for k in range(half):
            new[k] = wght[2 * k + msg[i]]
        for k in range(half, S):
            new[k] = INF
        for k in range(S):
            wght[k] = new[k]
    # backtrack
    state = 0
    best = INF
    for k in range(S):
        if wght[k] < best:
            best = wght[k]
            state = k
    y = np.zeros(n, dtype=np.uint8)
    idx = n - 1
    for i in range(m - 1, -1, -1):
        state = 2 * state + msg[i]
        hmax = min(h, m - i)
        mask = (1 << hmax) - 1
        for j in range(w - 1, -1, -1):
            b = path[idx, state]
            y[idx] = b
            if b == 1:
                state = state ^ (cols[j] & mask)
            idx -= 1
    return y, best


@njit(cache=True)
def _syndrome(y, m, cols, h, w):
    out = np.zeros(m, dtype=np.uint8)
    s = 0
    idx = 0
    for i in range(m):
        hmax = min(h, m - i)
        mask = (1 << hmax) - 1
        for j in range(w):
            if y[idx] == 1:
                s ^= cols[j] & mask
            idx += 1
        out[i] = s & 1
        s >>= 1
    return out


def embed(x, rho, msg, h=7):
    x = np.asarray(x, dtype=np.uint8)
    msg = np.asarray(msg, dtype=np.uint8)
    m = msg.size
    w = x.size // m
    if w < 1:
        raise ValueError("payload larger than cover")
    cols = hhat_columns(h, w)
    n = m * w
    y, cost = _viterbi(x[:n], np.asarray(rho[:n], dtype=np.float64), msg, cols, h, w)
    out = x.copy()
    out[:n] = y
    if cost >= INF / 2:
        raise RuntimeError("STC failed (all paths infinite)")
    return out, float(cost)


def extract(y, m, h=7):
    y = np.asarray(y, dtype=np.uint8)
    w = y.size // m
    return _syndrome(y[:m * w], m, hhat_columns(h, w), h, w)


if __name__ == "__main__":       # self-test
    import time
    rng = np.random.default_rng(0)
    for n, m in [(1000, 300), (64512, 1360), (20000, 9999)]:
        x = rng.integers(0, 2, n).astype(np.uint8)
        rho = rng.random(n)
        msg = rng.integers(0, 2, m).astype(np.uint8)
        t = time.time()
        y, cost = embed(x, rho, msg)
        ok = np.array_equal(extract(y, m), msg)
        ch = int((y != x).sum())
        print(f"n={n} m={m} ok={ok} changes={ch} ({ch / m:.3f} per msg bit) cost={cost:.1f} "
              f"check={rho[:len(y)][y != x].sum():.1f}  {time.time() - t:.2f}s")
