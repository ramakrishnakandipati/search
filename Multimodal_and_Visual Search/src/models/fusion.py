"""Training-free composed-query fusion: residual vector arithmetic and SLERP."""
from __future__ import annotations
import numpy as np


def _n(x):
    x = np.asarray(x, np.float32)
    return x / max(float(np.linalg.norm(x)), 1e-8)


def vector_arithmetic(z_img, z_tgt_txt, z_src_txt=None, alpha=1.0, beta=1.0, gamma=0.5):
    """q = norm(alpha*z_img + beta*z_tgt_txt - gamma*z_src_txt)."""
    q = alpha * np.asarray(z_img) + beta * np.asarray(z_tgt_txt)
    if z_src_txt is not None:
        q = q - gamma * np.asarray(z_src_txt)
    return _n(q)


def slerp(a, b, t: float):
    a, b = _n(a), _n(b)
    om = float(np.arccos(np.clip(a @ b, -1, 1)))
    if om < 1e-4:
        return _n((1 - t) * a + t * b)
    return _n((np.sin((1 - t) * om) * a + np.sin(t * om) * b) / np.sin(om))
