"""Numerical checks for tatt_bb_limber.tex.

1. The kernel identity h_B = F_B / 3 (Lemma 1) on random wavevector pairs with
   k in the sky plane (mu_k = 0), and its failure for mu_k != 0 against the
   closed-form deviation (Eq. 9 of the note).
2. The resulting ratios P_0B0B : P_DBB : P_B = 9 : 3 : 1 of the FAST-PT
   outputs. The identity holds pointwise, so any input spectrum will do.
3. Consistency with the EFT of IA: Bakx+23's I_55 equals P_0B0B / 4.
"""
import numpy as np
from fastpt import FASTPT


def f_B(u):
    return 2 * u[..., 0] * u[..., 1]


def h_B(u, v):  # Blazek+19 Eq. 16
    uv = (u * v).sum(-1)
    return uv * (u[..., 0] * v[..., 1] + u[..., 1] * v[..., 0]) - 2 / 3 * (u[..., 0] * u[..., 1] + v[..., 0] * v[..., 1])


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


rng = np.random.default_rng(0)
n = 100_000
k1 = rng.normal(size=(n, 3)) * rng.uniform(0.01, 3, size=(n, 1))

# mu_k = 0: k along x
k = np.zeros((n, 3)); k[:, 0] = rng.uniform(0.01, 2, size=n)
u, v = unit(k1), unit(k - k1)
print("Limber: max |h_B - F_B/3| =", np.max(np.abs(h_B(u, v) - (f_B(u) + f_B(v)) / 6)))

# mu_k != 0: k in the x-z plane; compare with the closed-form deviation
mu = rng.uniform(-1, 1, size=n); kk = rng.uniform(0.01, 2, size=n)
k = np.stack([kk * np.sqrt(1 - mu**2), np.zeros(n), kk * mu], -1)
k2 = k - k1
u, v = unit(k1), unit(k2)
dev = h_B(u, v) - (f_B(u) + f_B(v)) / 6
pred = (k[:, 2] * k1[:, 1] * (k2[:, 0] * k1[:, 2] - k1[:, 0] * k2[:, 2])
        / ((k1**2).sum(-1) * (k2**2).sum(-1)))
print("mu != 0: typical |h_B - F_B/3| =", np.median(np.abs(dev)),
      "; max |deviation - closed form| =", np.max(np.abs(dev - pred)))

# FAST-PT ratios (toy linear spectrum)
k = np.logspace(-4, 2, 2000)
P = 2e4 * (k / 0.02) / (1 + (k / 0.02) ** 2.6) * np.exp(-(k / 20) ** 2)
fpt = FASTPT(k, low_extrap=-5, high_extrap=3, n_pad=1000)
kw = dict(P=P, P_window=None, C_window=0.75)
P_0B0B = fpt.IA_ta(**kw)[3]
P_B = fpt.IA_tt(**kw)[1]
P_DBB = fpt.IA_mix(**kw)[3]
sel = (k > 1e-2) & (k < 1)
print("FAST-PT, 0.01 < k < 1:  max |P_0B0B/P_B - 9| =", np.max(np.abs(P_0B0B[sel] / P_B[sel] - 9)),
      "; max |P_DBB/P_B - 3| =", np.max(np.abs(P_DBB[sel] / P_B[sel] - 3)))

# 3. Bakx+23 I_55 (Eq. A.1, with |u+v|^4 in the denominator) vs P_0B0B: expect 1/4
Pfun = lambda x: 2e4 * (x / 0.02) / (1 + (x / 0.02) ** 2.6) * np.exp(-(x / 20) ** 2)
lp = np.linspace(np.log(1e-5), np.log(50), 6000); p = np.exp(lp)
mu, wmu = np.polynomial.legendre.leggauss(2000)
Pm, M = np.meshgrid(p, mu, indexing="ij")


def I55(kk):
    v2 = kk**2 + Pm**2 - 2 * kk * Pm * M          # |k - p|^2
    uv = kk * Pm * M - Pm**2                        # p . (k - p)
    K = (Pm**2 - v2) ** 2 * uv**2 * (Pm**2 * v2 - uv**2) / (4 * Pm**4 * v2**2 * kk**4)
    I = (K * Pfun(Pm) * Pfun(np.sqrt(v2))) @ wmu * 2 * np.pi
    return np.trapezoid(I * p**3, lp) / (2 * np.pi) ** 3


for kk in [0.03, 0.1, 0.3]:
    i = np.argmin(np.abs(k - kk))
    print(f"k = {k[i]:.3f}:  I_55 / P_0B0B = {I55(k[i]) / P_0B0B[i]:.6f}")
