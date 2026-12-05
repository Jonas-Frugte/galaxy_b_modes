from dataclasses import astuple, dataclass, fields

import numpy as np
import pyccl as ccl
from fastpt import FASTPT
from fastpt.IA.IA_ct import P_IA_13F, P_IA_13G
from scipy.fft import fht, fhtoffset
from scipy.interpolate import CubicSpline

from b_modes_modules.cosmology_spec import CosmologySpec

# Equations refer to Vedder et al. 2026 (arXiv:2601.17914).

# (b_K, b_dK, b_KK, b_t) of Eq. 31 = LLB @ (b_K, b_dK), with b_KK = -b_K (Eq. 34) and b_t = 5/2 b_K (Eq. 36)
LLB = np.array([[1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 0.0],
                [5/2, 0.0]])


@dataclass(frozen=True)
class EftLlbParams:
    """'EFT - LLB' (Sec. 3.2.1): b_KK and b_t fixed by the linear Lagrangian bias relations, plus linear galaxy bias."""
    b_K: float          # linear alignment
    b_dK: float = 0.0   # density weighting
    b_1: float = 1.0    # linear galaxy bias

    @classmethod
    def names(cls):
        return tuple(f.name for f in fields(cls))

    @classmethod
    def from_array(cls, values):
        return cls(*values)

    def to_array(self):
        return np.array(astuple(self))

    @classmethod
    def indices(cls, names):
        unknown = [name for name in names if name not in cls.names()]
        if unknown:
            raise ValueError(f"unknown parameter(s) {unknown}; choose from {cls.names()}")
        return np.array([cls.names().index(name) for name in names])

    def shape_biases(self):
        """(b_K, b_dK, b_KK, b_t) of Eq. 31."""
        return LLB @ [self.b_K, self.b_dK]

    @classmethod
    def shape_bias_jacobian(cls):
        """d shape_biases / d params, shape (4, n_params)."""
        J = np.zeros((4, len(cls.names())))
        J[:, cls.indices(["b_K", "b_dK"])] = LLB
        return J


class PowerSpectrumSetup:
    """Cosmology, linear P(k, z) and FAST-PT, shared by the projections below. k in 1/Mpc, P in Mpc^3."""

    def __init__(self, cosmology: CosmologySpec, z, k=np.logspace(-4, 2, 1000)):
        self.z = np.atleast_1d(z)
        self.k = k
        self.cosmo = ccl.Cosmology(
            Omega_c=cosmology.omega_c,
            Omega_b=cosmology.omega_b,
            h=cosmology.h0 / 100,
            n_s=cosmology.ns,
            A_s=cosmology.As,
            m_nu=cosmology.mnu,
            mass_split="single",
            transfer_function="boltzmann_camb",
        )
        a = 1 / (1 + self.z)
        self.D = ccl.growth_factor(self.cosmo, a)
        self.P_lin = ccl.linear_matter_power(self.cosmo, k, 1.0)
        self.P_lin_z = np.array([ccl.linear_matter_power(self.cosmo, k, ai) for ai in a])

        self.fpt = FASTPT(k, low_extrap=-5, high_extrap=3, n_pad=len(k) // 2)
        self.fpt_kw = dict(P=self.P_lin, P_window=None, C_window=0.75)
        self.sigma4 = np.trapezoid(k**3 * self.P_lin**2, np.log(k)) / (2 * np.pi**2)


class LimberSetup(PowerSpectrumSetup):
    """Limber projection onto C_ell.
    dndz_1, dndz_2: tuples (z, n(z)) of the TRUE redshifts; gE correlates positions of bin 1 with shapes of bin 2."""

    def __init__(self, cosmology: CosmologySpec, ells, dndz_1, dndz_2=None, z=None, k=np.logspace(-4, 2, 1000)):
        if dndz_2 is None:
            dndz_2 = dndz_1
        if z is None:
            z = np.linspace(0, max(dndz_1[0].max(), dndz_2[0].max()), 100)
        super().__init__(cosmology, z, k)
        self.ells = np.asarray(ells)

        z_1, nz_1 = dndz_1
        z_2, nz_2 = dndz_2
        self.shape_tracer_1 = ccl.WeakLensingTracer(self.cosmo, dndz=(z_1, nz_1), has_shear=False,
                                                    ia_bias=(z_1, np.ones_like(z_1)), use_A_ia=False)
        self.shape_tracer_2 = ccl.WeakLensingTracer(self.cosmo, dndz=(z_2, nz_2), has_shear=False,
                                                    ia_bias=(z_2, np.ones_like(z_2)), use_A_ia=False)
        self.density_tracer_1 = ccl.NumberCountsTracer(self.cosmo, has_rsd=False, dndz=(z_1, nz_1),
                                                       bias=(z_1, np.ones_like(z_1)))

    def project(self, P_zk, spectrum):
        tracers = {"ee": (self.shape_tracer_1, self.shape_tracer_2),
                   "bb": (self.shape_tracer_1, self.shape_tracer_2),
                   "ge": (self.density_tracer_1, self.shape_tracer_2)}[spectrum]
        a = 1 / (1 + self.z)
        pk = ccl.Pk2D(a_arr=a[::-1], lk_arr=np.log(self.k), pk_arr=P_zk[::-1], is_logp=False)
        return ccl.angular_cl(self.cosmo, *tracers, self.ells, p_of_k_a=pk)


class SnapshotSetup(PowerSpectrumSetup):
    """Snapshot at a single redshift, projected onto w(r_p) [cMpc] for Pi_max -> infinity (only mu = 0 contributes)."""

    def __init__(self, cosmology: CosmologySpec, z, r_p, k=np.logspace(-4, 2, 1000), k_damp=20.0):
        super().__init__(cosmology, z, k)
        self.r_p = np.asarray(r_p)

        # the sigma4-subtracted templates tend to a constant at high k, i.e. a delta(r_p) that FFTLog cannot represent;
        # the damping turns it into a Gaussian of width ~ sqrt(2) / k_damp. k_damp must stay well below k[-1], so that
        # P has dropped to ~0 at the end of the grid; between k_damp = 10 and 20, w changes by < 0.1% at r_p > 1 cMpc
        self.damping = np.exp(-(k / k_damp)**2)

        # FFTLog treats P as periodic in ln k: pad with zeros on both sides so the periodic copies don't overlap
        self.n_pad = len(k) // 2
        self.dlnk = np.log(k[1] / k[0])
        self.k_padded = k[0] * np.exp(self.dlnk * np.arange(-self.n_pad, len(k) + self.n_pad))

    def project(self, P_zk, order):
        """int k dk / 2pi J_order(k r_p) P(k), over the last axis of P_zk (..., 1, n_k)."""
        P = np.pad(P_zk[..., 0, :] * self.damping, [(0, 0)] * (P_zk.ndim - 2) + [(self.n_pad, self.n_pad)])
        # fht(a) = r int dk a(k) J_order(k r), on the output grid r = exp(offset) / k (reversed);
        # fhtoffset picks the offset that minimises ringing
        offset = fhtoffset(self.dlnk, order)
        r = np.exp(offset) / self.k_padded[::-1]
        w = fht(self.k_padded * P / (2 * np.pi), self.dlnk, order, offset=offset) / r
        return CubicSpline(np.log(r), w, axis=-1)(np.log(self.r_p))


class IaEftLlb:
    """One-loop EFT of IA in the 'EFT - LLB' variant, with linear galaxy bias.
    limber_setup gives C_ell^EE, C_ell^BB, C_ell^gE; snapshot_setup gives w_++, w_xx, w_g+ (at least one is needed).
    In a snapshot with Pi_max -> infinity only mu = 0 contributes, so the FAST-PT (mu = 0) templates are all we need:
        w_++ + w_xx = int k dk / 2pi J_0(k r_p) (P_EE + P_BB)
        w_++ - w_xx = int k dk / 2pi J_4(k r_p) (P_EE - P_BB)
        w_g+        = -int k dk / 2pi J_2(k r_p) P_gE    (sign convention still to be checked against measureIA)"""

    def __init__(self, limber_setup: LimberSetup | None = None, snapshot_setup: SnapshotSetup | None = None):
        assert limber_setup is not None or snapshot_setup is not None, "give a limber_setup and/or a snapshot_setup"
        self.limber_setup = limber_setup
        self.snapshot_setup = snapshot_setup

        if limber_setup is not None:
            X_EE, X_BB, X_dE = self._templates(limber_setup)
            self.T_EE = self._limber(X_EE, "ee")
            self.T_BB = self._limber(X_BB, "bb")
            self.T_gE = self._limber(X_dE, "ge")

        if snapshot_setup is not None:
            s = snapshot_setup
            X_EE, X_BB, X_dE = self._templates(s)
            EE0, EE4 = s.project(X_EE, 0), s.project(X_EE, 4)
            BB0, BB4 = s.project(X_BB, 0), s.project(X_BB, 4)
            self.W_pp = (EE0 + EE4 + BB0 - BB4) / 2
            self.W_xx = (EE0 - EE4 + BB0 + BB4) / 2
            self.W_gp = -s.project(X_dE, 2)

    @staticmethod
    def _templates(s: PowerSpectrumSetup):
        """P(k, z) between the shape operators (K, dK, KK, t) of Eq. 31, and between delta and each of them.
        FAST-PT names its outputs after the TATT coefficients of Blazek et al. 2019, which multiply the same operators."""
        k, P, sigma4 = s.k, s.P_lin, s.sigma4
        fpt, kw = s.fpt, s.fpt_kw

        P_1loop, _ = fpt.one_loop_dd(**kw)
        A_0_0E, _, A_0E_0E, A_0B_0B = fpt.IA_ta(**kw)
        A_E2_E2, A_B2_B2 = fpt.IA_tt(**kw)
        A_0_E2, _, D_0E_E2, D_0B_B2 = fpt.IA_mix(**kw)
        P_0tE, P_0EtE, P_E2tE, P_tEtE = fpt.IA_ct(**kw)

        # P_0tE includes the cross-term factor 2 and 13-type pieces; keep the 22 part without the 2
        P_K_t = P_0tE / 2 - (P_IA_13G(k, P) - P_IA_13F(k, P))

        # one-loop terms at z = 0; the k -> 0 constants (sigma4 terms) are subtracted
        K, dK, KK, t = 0, 1, 2, 3
        X_EE = np.zeros((4, 4, len(k)))
        X_EE[K, K] = P_1loop
        X_EE[K, dK] = A_0_0E
        X_EE[K, KK] = A_0_E2
        X_EE[K, t] = P_K_t
        X_EE[dK, dK] = A_0E_0E - 8/15 * sigma4
        X_EE[KK, KK] = A_E2_E2 - 8/135 * sigma4
        X_EE[dK, KK] = D_0E_E2 - 8/45 * sigma4
        X_EE[dK, t] = P_0EtE
        X_EE[KK, t] = P_E2tE
        X_EE[t, t] = P_tEtE

        X_BB = np.zeros((4, 4, len(k)))
        X_BB[dK, dK] = A_0B_0B - 8/15 * sigma4
        X_BB[KK, KK] = A_B2_B2 - 8/135 * sigma4
        X_BB[dK, KK] = D_0B_B2 - 8/45 * sigma4

        for X in (X_EE, X_BB):
            for a in range(4):
                for b in range(a):
                    X[a, b] = X[b, a]

        # to redshift z: one-loop terms scale as D^4, plus the linear term P_lin(k, z)
        D4 = s.D[:, None]**4
        X_EE = D4 * X_EE[:, :, None, :]
        X_BB = D4 * X_BB[:, :, None, :]
        X_EE[K, K] += s.P_lin_z

        # delta and K_ij are built from the same linear field, so delta correlates with the shapes like K does
        X_dE = X_EE[K]
        return X_EE, X_BB, X_dE

    def _limber(self, X, spectrum):
        """C_ell of every (z, k) entry of X."""
        T = np.zeros(X.shape[:-2] + (len(self.limber_setup.ells),))
        for idx in np.ndindex(X.shape[:-2]):
            if np.any(X[idx]):
                T[idx] = self.limber_setup.project(X[idx], spectrum)
        return T

    @staticmethod
    def _coefficients(p: EftLlbParams):
        """FAST-PT coefficients c and dc / d params.
        Eq. 38: eps_E = b_K / 2 (1 - mu^2) delta, while the FAST-PT templates have eps_E = C_1 (1 - mu^2) delta."""
        return p.shape_biases() / 2, p.shape_bias_jacobian() / 2

    def _shape_shape(self, T, p: EftLlbParams):
        c, _ = self._coefficients(p)
        return np.einsum("i,ijl,j->l", c, T, c)

    def _grad_shape_shape(self, T, p: EftLlbParams):
        # T is symmetric in its first two indices
        c, dc = self._coefficients(p)
        return 2 * np.einsum("ia,ijl,j->al", dc, T, c)

    def _position_shape(self, T, p: EftLlbParams):
        c, _ = self._coefficients(p)
        return p.b_1 * c @ T

    def _grad_position_shape(self, T, p: EftLlbParams):
        c, dc = self._coefficients(p)
        grad = p.b_1 * np.einsum("ia,il->al", dc, T)
        grad[p.indices(["b_1"])] = c @ T
        return grad

    def cl_ee(self, p: EftLlbParams):
        return self._shape_shape(self.T_EE, p)

    def cl_bb(self, p: EftLlbParams):
        return self._shape_shape(self.T_BB, p)

    def cl_ge(self, p: EftLlbParams):
        return self._position_shape(self.T_gE, p)

    def grad_ee(self, p: EftLlbParams):
        return self._grad_shape_shape(self.T_EE, p)

    def grad_bb(self, p: EftLlbParams):
        return self._grad_shape_shape(self.T_BB, p)

    def grad_ge(self, p: EftLlbParams):
        return self._grad_position_shape(self.T_gE, p)

    def w_pp(self, p: EftLlbParams):
        return self._shape_shape(self.W_pp, p)

    def w_xx(self, p: EftLlbParams):
        return self._shape_shape(self.W_xx, p)

    def w_gp(self, p: EftLlbParams):
        return self._position_shape(self.W_gp, p)

    def grad_w_pp(self, p: EftLlbParams):
        return self._grad_shape_shape(self.W_pp, p)

    def grad_w_xx(self, p: EftLlbParams):
        return self._grad_shape_shape(self.W_xx, p)

    def grad_w_gp(self, p: EftLlbParams):
        return self._grad_position_shape(self.W_gp, p)
