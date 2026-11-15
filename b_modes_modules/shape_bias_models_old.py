from dataclasses import dataclass, astuple, fields

import numpy as np
import pyccl as ccl
from fastpt import FASTPT
from scipy.fft import fht, fhtoffset
from scipy.interpolate import CubicSpline
from fastpt.IA.IA_ct import P_IA_13F, P_IA_13G

from b_modes_modules.cosmology_spec import CosmologySpec

# Bakx et al. 2023, Eq. 2.48:  (bg21, bg22, bg23) = TATT_TO_EFT @ (Ct, C2, C1delta)
# Bakx's (b_t, b_KK, b_dK) multiply the same operators as Blazek's (C_t, C_2, C_1delta)
# in Blazek et al. 2019 Eq. 8, so they are the same numbers: b_t = C_t, b_KK = C_2, b_dK = C_1delta.
TATT_TO_EFT = np.array([[0.0,   1/3, 1.0],
                        [-8/7, -2/3, 1.0],
                        [0.0,  -2/3, 1.0]])

EFT_TO_TATT = np.array([[1.0, 0.0,  0.0,  0.0],    # C1      = bg1
                        [0.0, 2/3,  0.0,  1/3],    # C1delta = (2 bg21 + bg23) / 3
                        [0.0, 1.0,  0.0, -1.0],    # C2      = bg21 - bg23
                        [0.0, 0.0, -7/8,  7/8]])   # Ct      = 7/8 (bg23 - bg22)

# Bakx et al. 2025 Eq. A6, Tr[(Pi^[1])^2] = s^2 + delta^2 / 3:  (c_delta, c_delta2, c_s2) = EFT_TO_OPS_N @ (bn1, bn21, bn22)
EFT_TO_OPS_N = np.array([[1.0, 0.0, 0.0],
                         [0.0, 1/3, 1.0],
                         [0.0, 1.0, 0.0]])

QUADRATIC_PARAMS = ("bg1", "bg21", "bg22", "bg23", "bgR", "bn1", "bn21", "bn22", "bnR")

# Herle et al. 2026, Eqs. 11, 15, 16, 22, 23, 24
BETA_M = 0.77
K1, K2, K3 = 0.073, 0.268, -0.038
LOG10_M0 = 13.5
C1_RHO_CRIT = 5e-14 * ccl.physical_constants.RHO_CRITICAL
OMEGA_M_FID = 0.3


class ParamArrays:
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


@dataclass(frozen=True)
class EftParams(ParamArrays):
    bg1: float
    bg21: float = 0.0
    bg22: float = 0.0
    bg23: float = 0.0
    bgR: float = 0.0    # [Mpc^2]
    cg: float = 0.0     # [Mpc^3]
    bn1: float = 0.0
    bn21: float = 0.0
    bn22: float = 0.0
    bnR: float = 0.0    # [Mpc^2]
    cn: float = 0.0     # [Mpc^3]

    @classmethod
    def from_tatt(cls, C1, C1delta=0.0, C2=0.0, Ct=0.0, bgR=0.0, cg=0.0, **number_density_biases):
        bg21, bg22, bg23 = TATT_TO_EFT @ [Ct, C2, C1delta]
        return cls(C1, bg21, bg22, bg23, bgR, cg, **number_density_biases)

    def to_tatt(self):
        return tuple(EFT_TO_TATT @ [self.bg1, self.bg21, self.bg22, self.bg23])


@dataclass(frozen=True)
class TattMParams(ParamArrays):
    A1: float
    b1: float = 1.0
    b2: float = 0.0
    cg: float = 0.0     # [Mpc^3]
    cn: float = 0.0     # [Mpc^3]


QUAD_INDEX = EftParams.indices(QUADRATIC_PARAMS)


class PowerSpectrumSetup:
    """Cosmology, P(k, z) and FAST-PT, shared by the projections below."""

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
        self.P_nl_z = np.array([ccl.nonlin_matter_power(self.cosmo, k, ai) for ai in a])

        self.fpt = FASTPT(k, low_extrap=-5, high_extrap=3, n_pad=len(k) // 2)
        self.fpt_kw = dict(P=self.P_lin, P_window=None, C_window=0.75)
        self.sigma4 = np.trapezoid(k**3 * self.P_lin**2, np.log(k)) / (2 * np.pi**2)


class LimberSetup(PowerSpectrumSetup):
    """Limber projection onto C_ell.
    dndz_1, dndz_2: tuples (z, n(z)) of the TRUE redshifts; gE correlates positions of bin 1 with shapes of bin 2."""

    def __init__(self, cosmology: CosmologySpec, ells, dndz_1, dndz_2=None,
                 z=None, k=np.logspace(-4, 2, 1000)):
        if dndz_2 is None:
            dndz_2 = dndz_1
        if z is None:
            z = np.linspace(0, max(dndz_1[0].max(), dndz_2[0].max()), 100)
        super().__init__(cosmology, z, k)
        self.ells = np.asarray(ells)

        self.shape_tracer_1 = self._shape_tracer(dndz_1)
        self.shape_tracer_2 = self._shape_tracer(dndz_2)
        self.density_tracer_1 = self._density_tracer(dndz_1)
        self.density_tracer_2 = self._density_tracer(dndz_2)

        ones = np.ones((len(self.z), len(self.k)))
        self.N_shape = self.project(4 * ones, "ee")
        self.N_density = self.project(ones, "gg")

    def _shape_tracer(self, dndz):
        z_nz, nz = dndz
        return ccl.WeakLensingTracer(self.cosmo, dndz=(z_nz, nz), has_shear=False,
                                     ia_bias=(z_nz, np.ones_like(z_nz)), use_A_ia=False)

    def _density_tracer(self, dndz):
        z_nz, nz = dndz
        return ccl.NumberCountsTracer(self.cosmo, has_rsd=False, dndz=(z_nz, nz),
                                      bias=(z_nz, np.ones_like(z_nz)))

    def project(self, P_zk, spectrum):
        tracers = {"ee": (self.shape_tracer_1, self.shape_tracer_2),
                   "bb": (self.shape_tracer_1, self.shape_tracer_2),
                   "gg": (self.density_tracer_1, self.density_tracer_2),
                   "ge": (self.density_tracer_1, self.shape_tracer_2)}[spectrum]
        a = 1 / (1 + self.z)
        pk = ccl.Pk2D(a_arr=a[::-1], lk_arr=np.log(self.k), pk_arr=P_zk[::-1], is_logp=False)
        return ccl.angular_cl(self.cosmo, *tracers, self.ells, p_of_k_a=pk)


class SnapshotSetup(PowerSpectrumSetup):
    """Snapshot at a single redshift, projected onto w(r_p) [cMpc] for Pi_max -> infinity (only mu = 0 contributes).
    k_damp [1/Mpc]: Gaussian damping of the high-k tail, needed for the k^2 P counterterm; only affects small r_p."""

    def __init__(self, cosmology: CosmologySpec, z, r_p, k=np.logspace(-4, 2, 1000), k_damp=5.0):
        super().__init__(cosmology, z, k)
        self.r_p = np.asarray(r_p)
        self.damping = np.exp(-(k / k_damp)**2)

        # zero-pad k on both sides to avoid FFTLog aliasing
        self.n_pad = len(k) // 2
        self.dln = np.log(k[1] / k[0])
        self.k_padded = k[0] * np.exp(self.dln * np.arange(-self.n_pad, len(k) + self.n_pad))

    def project(self, P_zk, order):
        """int k dk / 2pi J_order(k r_p) P(k), over the last axis of P_zk (..., 1, n_k)."""
        P = np.pad(P_zk[..., 0, :] * self.damping, [(0, 0)] * (P_zk.ndim - 2) + [(self.n_pad, self.n_pad)])
        offset = fhtoffset(self.dln, order)
        r = np.exp(offset) / self.k_padded[::-1]
        w = fht(self.k_padded * P / (2 * np.pi), self.dln, order, offset=offset) / r
        return CubicSpline(np.log(r), w, axis=-1)(np.log(self.r_p))


class IaEftSpectra:
    """6p-EFT of IA (Bakx et al. 2023) with galaxy clustering in the same basis.
    limber_setup gives cl_*, snapshot_setup gives w_* (at least one is needed)."""

    def __init__(self, limber_setup: LimberSetup = None, snapshot_setup: SnapshotSetup = None):
        assert limber_setup is not None or snapshot_setup is not None, "give a limber_setup and/or a snapshot_setup"
        self.limber_setup = limber_setup
        self.snapshot_setup = snapshot_setup

        if limber_setup is not None:
            X = self._full_template_matrices(limber_setup, *self._operator_templates(limber_setup))
            self.T_EE = self._project(X["EE"], "ee")
            self.T_BB = self._project(X["BB"], "bb")
            self.T_gg = self._project(X["gg"], "gg")
            self.T_gE = self._project(X["gE"], "ge")

        if snapshot_setup is not None:
            s = snapshot_setup
            X = self._full_template_matrices(s, *self._operator_templates(s))
            EE0, EE4 = s.project(X["EE"], 0), s.project(X["EE"], 4)
            BB0, BB4 = s.project(X["BB"], 0), s.project(X["BB"], 4)
            self.W_pp = (EE0 + EE4 + BB0 - BB4) / 2
            self.W_xx = (EE0 - EE4 + BB0 + BB4) / 2
            self.W_gg = s.project(X["gg"], 0)

    @staticmethod
    def _operator_templates(setup: PowerSpectrumSetup):
        k, P, sigma4 = setup.k, setup.P_lin, setup.sigma4
        fpt, kw = setup.fpt, setup.fpt_kw

        # TODO: understand the maths here a bit better

        P_1loop, _ = fpt.one_loop_dd(**kw)
        A_0_0E, _, A_0E_0E, A_0B_0B = fpt.IA_ta(**kw)
        A_E2_E2, A_B2_B2 = fpt.IA_tt(**kw)
        A_0_E2, _, D_0E_E2, D_0B_B2 = fpt.IA_mix(**kw)
        P_0tE, P_0EtE, P_E2tE, P_tEtE = fpt.IA_ct(**kw)
        _, _, Pd1d2, Pd2d2, Pd1s2, Pd2s2, Ps2s2, _ = fpt.one_loop_dd_bias(**kw)
        P_d2E, P_d20E, P_s2E, P_s20E = fpt.gI_ta(**kw)
        P_s2E2, P_d2E2 = fpt.gI_tt(**kw)
        P_d2tE, P_s2tE = fpt.gI_ct(**kw)

        # P_0tE includes the cross-term factor 2 and 13-type pieces; keep the 22 part without the 2
        P_K_t = P_0tE / 2 - (P_IA_13G(k, P) - P_IA_13F(k, P))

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

        d, d2, s2 = 0, 1, 2
        X_gg = np.zeros((3, 3, len(k)))
        X_gg[d, d] = P_1loop
        X_gg[d, d2] = Pd1d2
        X_gg[d, s2] = Pd1s2
        X_gg[d2, d2] = Pd2d2 - 2 * sigma4
        X_gg[d2, s2] = Pd2s2 - 4/3 * sigma4
        X_gg[s2, s2] = Ps2s2 - 8/9 * sigma4

        for X, n in ((X_EE, 4), (X_BB, 4), (X_gg, 3)):
            for a in range(n):
                for b in range(a):
                    X[a, b] = X[b, a]

        X_gE = np.zeros((3, 4, len(k)))
        X_gE[d] = X_EE[K]
        X_gE[d2] = [P_d2E, P_d20E, P_d2E2, P_d2tE]
        X_gE[s2] = [P_s2E, P_s20E, P_s2E2, P_s2tE]
        return X_EE, X_BB, X_gg, X_gE

    @staticmethod
    def _full_template_matrices(s: PowerSpectrumSetup, X_EE, X_BB, X_gg, X_gE):
        A, M = EFT_TO_TATT, EFT_TO_OPS_N
        g, n = slice(0, 4), slice(5, 8)
        bg1, bgR, bn1, bnR = 0, 4, 5, 8
        D4 = s.D[None, None, :, None]**4
        P, k2P = s.P_lin_z, s.k**2 * s.P_lin_z

        X = {name: np.zeros((9, 9, len(s.z), len(s.k))) for name in ("EE", "BB", "gg", "gE")}
        X["EE"][g, g] = D4 * np.einsum("ai,abk,bj->ijk", A, X_EE, A)[:, :, None, :]
        X["BB"][g, g] = D4 * np.einsum("ai,abk,bj->ijk", A, X_BB, A)[:, :, None, :]
        X["gg"][n, n] = D4 * np.einsum("ai,abk,bj->ijk", M, X_gg, M)[:, :, None, :]
        X_ng = 0.5 * D4 * np.einsum("ai,abk,bj->ijk", M, X_gE, A)[:, :, None, :]
        X["gE"][n, g] = X_ng
        X["gE"][g, n] = X_ng.transpose(1, 0, 2, 3)

        X["EE"][bg1, bg1] += P
        X["EE"][bg1, bgR] = X["EE"][bgR, bg1] = k2P
        X["gg"][bn1, bn1] += P
        X["gg"][bn1, bnR] = X["gg"][bnR, bn1] = k2P
        X["gE"][bn1, bg1] += P / 2
        X["gE"][bg1, bn1] += P / 2
        X["gE"][bn1, bgR] = X["gE"][bgR, bn1] = k2P / 2
        X["gE"][bg1, bnR] = X["gE"][bnR, bg1] = k2P / 2
        return X

    def _project(self, X, spectrum):
        T = np.zeros((9, 9, len(self.limber_setup.ells)))
        for i in range(9):
            for j in range(i, 9):
                if np.any(X[i, j]):
                    T[i, j] = T[j, i] = self.limber_setup.project(X[i, j], spectrum)
        return T

    @staticmethod
    def _theta(params: EftParams):
        return params.to_array()[QUAD_INDEX]

    def _spectrum(self, T, params, noise_param=None, N=None):
        theta = self._theta(params)
        cl = np.einsum("i,ijl,j->l", theta, T, theta)
        if noise_param is not None:
            cl = cl + getattr(params, noise_param) * N
        return cl

    def _gradient(self, T, params, noise_param=None, N=None):
        theta = self._theta(params)
        grad = np.zeros((len(EftParams.names()), T.shape[-1]))
        grad[QUAD_INDEX] = 2 * np.einsum("ijl,j->il", T, theta)
        if noise_param is not None:
            grad[EftParams.indices([noise_param])] = N
        return grad

    def cl_ee(self, params: EftParams):
        return self._spectrum(self.T_EE, params, "cg", self.limber_setup.N_shape)

    def cl_bb(self, params: EftParams):
        return self._spectrum(self.T_BB, params, "cg", self.limber_setup.N_shape)

    def cl_gg(self, params: EftParams):
        return self._spectrum(self.T_gg, params, "cn", self.limber_setup.N_density)

    def cl_ge(self, params: EftParams):
        return self._spectrum(self.T_gE, params)

    def grad_ee(self, params: EftParams):
        return self._gradient(self.T_EE, params, "cg", self.limber_setup.N_shape)

    def grad_bb(self, params: EftParams):
        return self._gradient(self.T_BB, params, "cg", self.limber_setup.N_shape)

    def grad_gg(self, params: EftParams):
        return self._gradient(self.T_gg, params, "cn", self.limber_setup.N_density)

    def grad_ge(self, params: EftParams):
        return self._gradient(self.T_gE, params)

    # shot noise is a constant P, i.e. delta(r_p), so cg and cn do not enter w at r_p > 0
    def w_pp(self, params: EftParams):
        return self._spectrum(self.W_pp, params)

    def w_xx(self, params: EftParams):
        return self._spectrum(self.W_xx, params)

    def w_gg(self, params: EftParams):
        return self._spectrum(self.W_gg, params)

    def grad_w_pp(self, params: EftParams):
        return self._gradient(self.W_pp, params)

    def grad_w_xx(self, params: EftParams):
        return self._gradient(self.W_xx, params)

    def grad_w_gg(self, params: EftParams):
        return self._gradient(self.W_gg, params)


class TattMSpectra:
    """TATT-M (Herle et al. 2026) with non-linear galaxy bias, evaluated at log10_M_target.
    A1 is the amplitude at log10_M_fit, scaled to the target mass with Eq. 22.
    Masses: mean log10 M_200mean [M_sun], not fitted."""

    def __init__(self, setup: LimberSetup, log10_M_fit, log10_M_target=None,
                 k1=K1, k2=K2, k3=K3, beta_M=BETA_M):
        if log10_M_target is None:
            log10_M_target = log10_M_fit
        self.setup = setup
        Om = setup.cosmo["Omega_m"]
        self.ratio_A1 = 10**(beta_M * (log10_M_target - log10_M_fit))
        self.ratio_A2 = k1
        self.ratio_A1delta = k2 * (log10_M_target - LOG10_M0) - k3
        self.c1 = -self.ratio_A1 * C1_RHO_CRIT * Om / setup.D
        self.c1delta = self.ratio_A1delta * self.c1
        self.c2 = self.ratio_A2 * self.ratio_A1 * 5 * C1_RHO_CRIT * Om**2 / (OMEGA_M_FID * setup.D**2)

        P_EE, P_BB, P_gE, P_gg = self._3d_spectra()
        self.T_EE = setup.project(P_EE, "ee")
        self.T_BB = setup.project(P_BB, "bb")
        self.T_gE = setup.project(P_gE, "ge")
        self.T_gg = {name: setup.project(P, "gg") for name, P in P_gg.items()}

    def _3d_spectra(self):
        s = self.setup
        fpt, kw, sigma4 = s.fpt, s.fpt_kw, s.sigma4

        A_0_0E, C_0_0E, A_0E_0E, A_0B_0B = fpt.IA_ta(**kw)
        A_E2_E2, A_B2_B2 = fpt.IA_tt(**kw)
        A_0_E2, B_0_E2, D_0E_E2, D_0B_B2 = fpt.IA_mix(**kw)
        _, _, Pd1d2, Pd2d2, Pd1s2, Pd2s2, Ps2s2, _, sig3nl = fpt.one_loop_dd_bias_b3nl(**kw)

        D4 = s.D[:, None]**4
        P_nl = s.P_nl_z
        c1, c1d, c2 = self.c1[:, None], self.c1delta[:, None], self.c2[:, None]

        P_EE = (c1**2 * P_nl
                + D4 * (2 * c1 * c1d * (A_0_0E + C_0_0E)
                        + c1d**2 * (A_0E_0E - 8/15 * sigma4)
                        + c2**2 * (A_E2_E2 - 8/135 * sigma4)
                        + 2 * c1 * c2 * (A_0_E2 + B_0_E2)
                        + 2 * c1d * c2 * (D_0E_E2 - 8/45 * sigma4)))
        P_BB = D4 * (c1d**2 * (A_0B_0B - 8/15 * sigma4)
                     + c2**2 * (A_B2_B2 - 8/135 * sigma4)
                     + 2 * c1d * c2 * (D_0B_B2 - 8/45 * sigma4))
        P_gE = c1 * P_nl + D4 * (c1d * (A_0_0E + C_0_0E) + c2 * (A_0_E2 + B_0_E2))
        P_gg = {"d_d": P_nl,
                "d_d2": D4 * Pd1d2,
                "d_s2": D4 * Pd1s2,
                "d_3nl": D4 * sig3nl,
                "d2_d2": D4 * (Pd2d2 - 2 * sigma4),
                "d2_s2": D4 * (Pd2s2 - 4/3 * sigma4),
                "s2_s2": D4 * (Ps2s2 - 8/9 * sigma4)}
        return P_EE, P_BB, P_gE, P_gg

    def _gg_terms(self, p: TattMParams):
        bs, b3nl = -4/7 * (p.b1 - 1), p.b1 - 1
        T = self.T_gg
        return [(T["d_d"],   p.b1**2,          2 * p.b1,          0.0),
                (T["d_d2"],  p.b1 * p.b2,      p.b2,              p.b1),
                (T["d_s2"],  p.b1 * bs,        bs - 4/7 * p.b1,   0.0),
                (T["d_3nl"], p.b1 * b3nl,      b3nl + p.b1,       0.0),
                (T["d2_d2"], p.b2**2 / 4,      0.0,               p.b2 / 2),
                (T["d2_s2"], p.b2 * bs / 2,    -2/7 * p.b2,       bs / 2),
                (T["s2_s2"], bs**2 / 4,        -2/7 * bs,         0.0)]

    def _empty_gradient(self):
        return np.zeros((len(TattMParams.names()), len(self.setup.ells)))

    def cl_ee(self, p: TattMParams):
        return p.A1**2 * self.T_EE + p.cg * self.setup.N_shape

    def cl_bb(self, p: TattMParams):
        return p.A1**2 * self.T_BB + p.cg * self.setup.N_shape

    def cl_ge(self, p: TattMParams):
        return p.b1 * p.A1 * self.T_gE

    def cl_gg(self, p: TattMParams):
        return sum(c * T for T, c, _, _ in self._gg_terms(p)) + p.cn * self.setup.N_density

    def grad_ee(self, p: TattMParams):
        grad = self._empty_gradient()
        grad[TattMParams.indices(["A1"])] = 2 * p.A1 * self.T_EE
        grad[TattMParams.indices(["cg"])] = self.setup.N_shape
        return grad

    def grad_bb(self, p: TattMParams):
        grad = self._empty_gradient()
        grad[TattMParams.indices(["A1"])] = 2 * p.A1 * self.T_BB
        grad[TattMParams.indices(["cg"])] = self.setup.N_shape
        return grad

    def grad_ge(self, p: TattMParams):
        grad = self._empty_gradient()
        grad[TattMParams.indices(["A1"])] = p.b1 * self.T_gE
        grad[TattMParams.indices(["b1"])] = p.A1 * self.T_gE
        return grad

    def grad_gg(self, p: TattMParams):
        grad = self._empty_gradient()
        terms = self._gg_terms(p)
        grad[TattMParams.indices(["b1"])] = sum(dc_db1 * T for T, _, dc_db1, _ in terms)
        grad[TattMParams.indices(["b2"])] = sum(dc_db2 * T for T, _, _, dc_db2 in terms)
        grad[TattMParams.indices(["cn"])] = self.setup.N_density
        return grad
