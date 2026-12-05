"""
DCTR features (Holub & Fridrich, "Low-complexity features for JPEG steganalysis
using undecimated DCT", IEEE TIFS 10(2), 2015). 8000 dimensions:
64 DCT kernels x 25 merged phases x (T+1 = 5) bins.
"""
import numpy as np
from scipy.signal import fftconvolve

T = 4


def _kernels():
    a = np.array([np.sqrt(1 / 8)] + [np.sqrt(2 / 8)] * 7)
    x = np.arange(8)
    c = a[:, None] * np.cos((2 * x[None, :] + 1) * np.arange(8)[:, None] * np.pi / 16)
    return np.einsum("ux,vy->uvxy", c, c).reshape(64, 8, 8)


KERNELS = _kernels()
_fold = np.array([0, 1, 2, 3, 4, 3, 2, 1])          # phase symmetry a ~ 8-a


def dctr(img: np.ndarray, qf: int) -> np.ndarray:
    X = img.astype(np.float64)
    q = 8.0 * (2.0 - qf / 50.0) if qf > 50 else 8.0 * 50.0 / qf
    H, W = X.shape
    ra = _fold[np.arange(H - 7) % 8]
    ca = _fold[np.arange(W - 7) % 8]
    grp = (ra[:, None] * 5 + ca[None, :]).ravel()      # 25 phase groups
    counts = np.bincount(grp, minlength=25).astype(np.float64)
    feats = np.empty((64, 25, T + 1))
    for k in range(64):
        U = fftconvolve(X, KERNELS[k][::-1, ::-1], mode="valid")
        Qv = np.minimum(np.round(np.abs(U) / q), T).astype(np.int64).ravel()
        h = np.bincount(grp * (T + 1) + Qv, minlength=25 * (T + 1)).reshape(25, T + 1)
        feats[k] = h / counts[:, None]
    return feats.ravel()


if __name__ == "__main__":
    import time
    from skimage import data
    im = data.camera()[:256, :256]
    t = time.time()
    f = dctr(im, 70)
    print(f.shape, f"{time.time() - t:.3f}s", "rows sum to 1:", np.allclose(f.reshape(64, 25, 5).sum(2), 1))
