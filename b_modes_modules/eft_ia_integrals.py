from functools import cached_property

import numpy as np

# Operators, each multiplied by one bias parameter (the basis of Vedder et al. 2026, footnote 5).
# DELTA belongs to the density field, the others to the shape field.
ONE = 0     # for terms that are purely linear in bias pars, ONE is a placeholder value so to say
DELTA = 1   # delta,                 bias b1^s
K = 2       # K_ij,                  bias b_K = b1^g
DK = 3      # delta K_ij,            bias b_dK
KK = 4      # TF(K_ik K_kj),         bias b_KK
T = 5       # t_ij (velocity shear), bias b_t
RS = 6      # nabla^2 delta,         bias b_R^s (counterterm of the density field)
RG = 7      # nabla^2 K_ij,          bias b_R^g (counterterm of the shape field)
CS = 8      # scalar tracer shot noise
CG = 9      # shape tracer shot noise

bias_pars_idx = [ONE, DELTA, K, DK, KK, T, RS, RG, CS, CG]
bias_pars_idx_not_stoch = [ONE, DELTA, K, DK, KK, T, RS, RG]
bias_pars_idx_stoch = [CS, CG]

# Rows of every term(i, j): the spectra in the order of the columns of p2g.kg2ps_shape (per real helicity component).
P22_0, P22_1, P22_2, P02_0, P00_0 = 0, 1, 2, 3, 4
N_ROWS = 5

def place_rows(i, j, h):
    """Put the helicity spectra h = (m = 0, 1, 2) of <O_i O_j> into the rows of a term, as the matrix element M_ij of
    a spectrum P = sum over all i, j of b_i b_j M_ij (so for i != j, b_i b_j gets M_ij + M_ji = 2 M_ij):
    shape x shape -> P22_0, P22_1, P22_2; DELTA x shape -> P02_0; DELTA x DELTA -> P00_0 (only m = 0 is nonzero).
    Within one field, M_ij = <O_i O_j> (the sum gives <O_i O_j> + <O_j O_i>); P02 correlates two different fields,
    so b_i b_j appears there once and M_ij = <O_i O_j> / 2."""
    out = np.zeros((N_ROWS, h.shape[-1]))
    if i == DELTA and j == DELTA:
        out[P00_0] = h[0]
    elif DELTA in (i, j):
        out[P02_0] = h[0] / 2
    else:
        out[P22_0:P22_2 + 1] = h
    return out


def gauss_legendre(a, b, n):
    """Gauss-Legendre nodes and weights on [a, b]; a and b may be arrays, the nodes are added as a last axis."""
    x, w = np.polynomial.legendre.leggauss(n)
    a, b = np.asarray(a)[..., None], np.asarray(b)[..., None]
    return (b - a) / 2 * x + (b + a) / 2, (b - a) / 2 * w


def project(ker):
    """Helicity components (g0, g1, g2) of a kernel on the LoopIntegrals22 grid, per real component.
    Tensor kernel: a tuple (xx, yy, zz, xz). q and p lie in the x-z plane, so xy = yz = 0. Then p2g.bin_helicity with
    khat = z (it picks e1 = x, e2 = y) reduces to the formulas below, with g1 = g1a, g2 = g2a and g1b = g2b = 0
    (checked: identical to bin_helicity).
    Scalar kernel (density-like, anything that is not a tuple): helicity 0 only, like the density field there."""
    if isinstance(ker, tuple):
        xx, yy, zz, xz = ker
        return np.sqrt(1.5) * zz, np.sqrt(2.0) * xz, (xx - yy) / np.sqrt(2.0)
    else:
        return ker, 0.0, 0.0


def sym_outer(ax, az, bx, bz):
    """(a_i b_j + b_i a_j) / 2 for vectors a = (ax, 0, az), b = (bx, 0, bz) in the x-z plane, as (xx, yy, zz, xz)"""
    return ax * bx, 0.0, az * bz, (ax * bz + az * bx) / 2


def trace_free(xx, yy, zz, xz):
    """G_ij - delta_ij G_kk / 3"""
    tr3 = (xx + yy + zz) / 3
    return xx - tr3, yy - tr3, zz - tr3, xz


class LoopIntegrals22:
    """Quadrature table for 22-type one-loop integrals,
        I(k) = int d^3q / (2 pi)^3 f(q, p) P(q) P(p),    p = k - q,
    at each k in k_out, for integrands f that are symmetric under q <-> p (true for all symmetrised one-loop kernels).

    Frame: k along z and q in the x-z plane (azimuth phi = 0), so qhat = (qhat_x, 0, qhat_z) and phat = (phat_x, 0, phat_z).
    The azimuthal integral only gives a factor 2 pi for the helicity spectra, because each one is independent of phi.

    The substitution q -> k - q swaps q and p, so we integrate over the half q < p (mu < k / 2q) and double it.
    That half never reaches p = 0, so the integrand is smooth there.
    q: Gauss-Legendre in ln q on two panels, [qmin, k/2] and [k/2, qmax], nq nodes each; the split is where the
    upper limit of mu starts to move. mu = khat . qhat: Gauss-Legendre on [-1, min(1, k / 2q)], nmu nodes.

    Arrays have shape (len(k_out), 2 nq, nmu); q and P(q) broadcast as (len(k_out), 2 nq, 1).
    weight includes P(q) P(p), so I(k) = (weight * f).sum(axis=(-2, -1)).
    """

    def __init__(self, pk_lin, k_out, nq: int = 200, nmu: int = 96, qmin: float = 1e-5, qmax: float = 1e2):
        '''pk_lin: callable, linear power spectrum P(k) [Mpc^3] for k [1/Mpc] (any 1D array of k)
        defaults: relative accuracy ~3e-5 (1e-3 with nq=100, nmu=48), ~18 MB per array for 60 values of k_out'''
        self.k = np.asarray(k_out, dtype=float)
        assert qmin < self.k.min() / 2 and self.k.max() / 2 < qmax, "k_out / 2 must lie inside (qmin, qmax)"
        k = self.k[:, None, None]

        # ln q on two panels split at q = k/2
        lnq_lo, w_lo = gauss_legendre(np.log(qmin), np.log(self.k / 2), nq)
        lnq_hi, w_hi = gauss_legendre(np.log(self.k / 2), np.log(qmax), nq)
        lnq = np.concatenate([lnq_lo, lnq_hi], axis=-1)[..., None]
        wlnq = np.concatenate([w_lo, w_hi], axis=-1)[..., None]
        self.q = np.exp(lnq)

        # mu = khat . qhat on [-1, mumax]: q < p  <=>  q^2 < k^2 + q^2 - 2 k q mu  <=>  mu < k / 2q
        mumax = np.minimum(1.0, k / (2 * self.q))[..., 0]
        mu, wmu = gauss_legendre(-np.ones_like(mumax), mumax, nmu)

        # unit vectors in the x-z plane
        self.qhat_x, self.qhat_z = np.sqrt(1 - mu**2), mu
        p_x, p_z = -self.q * self.qhat_x, k - self.q * mu
        self.p = np.sqrt(p_x**2 + p_z**2)
        self.phat_x, self.phat_z = p_x / self.p, p_z / self.p
        self.x = self.qhat_x * self.phat_x + self.qhat_z * self.phat_z  # qhat . phat

        # d^3q / (2 pi)^3 = 2 pi q^3 dlnq dmu / (2 pi)^3, times 2 for the half q < p
        Pq = pk_lin(self.q.ravel()).reshape(self.q.shape)
        Pp = pk_lin(self.p.ravel()).reshape(self.p.shape)
        self.weight = 2 * self.q**3 * wlnq * wmu / (4 * np.pi**2) * Pq * Pp

        self._projected = {}  # operator -> helicity components of its kernel, filled by term()

    def integrate_22(self, ga, gb):
        """22 helicity spectra of two operators, per real component, as the columns of p2g.kg2ps_shape:
            P_ab^(m)(k) = 2 int d^3q / (2 pi)^3 g_a^m(q, p) g_b^m(q, p) P(q) P(p),    2 = Wick.
        ga, gb = project(kernel) of two symmetrised kernels built from khat, qhat and phat only, so that each product is
        independent of the azimuth (true for every operator kernel).
        For m = 1, 2, bin_helicity averages the two real components, (a a + b b) / 2; at phi = 0 the second one vanishes.
        Returns an array (3, nk): m = 0, 1, 2. For a scalar and a tensor, m = 0 is the cross spectrum P_02^(0)."""
        a0, a1, a2 = ga
        b0, b1, b2 = gb
        integrands = (a0 * b0, a1 * b1 / 2, a2 * b2 / 2)
        return 2 * np.stack([(self.weight * f).sum(axis=(-2, -1)) for f in integrands])

    # second-order kernel of each operator
    KERNELS = {DELTA: "F2_ker", K: "K2_ker", DK: "dK_ker", KK: "KK_ker", T: "t_ker"}

    def term(self, i, j):
        """22 part of the matrix element M_ij of the spectra, an array (N_ROWS, nk) with rows P22_0, ..., P00_0.
        i, j: operators (DELTA, K, DK, KK, T). A spectrum is sum over all i, j of b_i b_j term(i, j)[row], and
        term(i, j) = term(j, i), so for i != j the coefficient of b_i b_j is 2 term(i, j).
        Any other index (ONE, CS, CG) has no second-order kernel, so its 22 part is zero."""
        if i not in self.KERNELS or j not in self.KERNELS:  # kernels not meant for loopintegrals22
            return np.zeros((N_ROWS, len(self.k)))
        return place_rows(i, j, self.integrate_22(self._kernel_projected(i), self._kernel_projected(j)))

    def _kernel_projected(self, i):
        """helicity components of the kernel of operator i, computed once"""
        if i not in self._projected:
            self._projected[i] = project(getattr(self, self.KERNELS[i])())
        return self._projected[i]

    # ---- symmetrised second-order kernels of the operators, O^(2)(k) = int d^3q/(2pi)^3 F_O(q, p) delta(q) delta(p) ----
    # linear tidal field: K_ij(k) = (khat_i khat_j - delta_ij / 3) delta(k)

    def F2_ker(self):
        """delta^(2), the second-order matter density (scalar): F2(q, p) = 5/7 + x (q/p + p/q) / 2 + 2/7 x^2"""
        return 5 / 7 + self.x / 2 * (self.q / self.p + self.p / self.q) + 2 / 7 * self.x**2

    def K2_ker(self):
        """K_ij^(2), the second-order part of K_ij = (khat_i khat_j - delta_ij / 3) delta: TF(khat khat) F2,
        khat = z, so it is pure helicity 0"""
        return trace_free(0.0, 0.0, self.F2_ker(), 0.0)  # khat khat F2 has only a zz component

    def dK_ker(self):
        """delta K_ij: delta(q) K_ij(p), symmetrised -> [TF(qhat qhat) + TF(phat phat)] / 2"""
        qq = sym_outer(self.qhat_x, self.qhat_z, self.qhat_x, self.qhat_z)
        pp = sym_outer(self.phat_x, self.phat_z, self.phat_x, self.phat_z)
        return trace_free(*((a + b) / 2 for a, b in zip(qq, pp)))

    def KK_ker(self):
        """TF(K_ik K_kj): K_ik(q) K_kj(p) = x qhat_i phat_j - qhat_i qhat_j / 3 - phat_i phat_j / 3 + delta_ij / 9,
        x = qhat . phat; symmetrised in q <-> p the first term becomes x (qhat_i phat_j + phat_i qhat_j) / 2,
        and the trace-free part drops delta_ij / 9"""
        qq = sym_outer(self.qhat_x, self.qhat_z, self.qhat_x, self.qhat_z)
        pp = sym_outer(self.phat_x, self.phat_z, self.phat_x, self.phat_z)
        qp = sym_outer(self.qhat_x, self.qhat_z, self.phat_x, self.phat_z)
        return trace_free(*(self.x * c - a / 3 - b / 3 for a, b, c in zip(qq, pp, qp)))

    def t_ker(self):
        """t_ij = TF(d_i d_j / nabla^2) (theta - delta), the velocity shear, starts at second order: TF(khat khat) (G2 - F2),
        with G2 = 3/7 + x (q/p + p/q) / 2 + 4/7 x^2, so G2 - F2 = 2/7 (x^2 - 1) (written out: the dipole terms cancel).
        Pure helicity 0 like K2_ker; same sign convention as FAST-PT's IA_ct."""
        return trace_free(0.0, 0.0, 2 / 7 * (self.x**2 - 1), 0.0)  # TF(khat khat) (G2 - F2), only zz before TF


class LoopIntegrals13:
    """Quadrature table for (13)+(31)-type one-loop integrals (Bakx et al. 2023, Eq. 2.40),
        J(k) = P(k) int d^3p / (2 pi)^3 K(k, p) P(p),
    at each k in k_out. These only enter helicity 0: the linear operators, delta and K_ij = TF(khat khat) delta, are
    pure helicity 0, so <O^(3) O^(1)> vanishes for m = 1, 2.

    p: Gauss-Legendre in ln p on two panels, [pmin, k] and [k, pmax], n_p nodes each. The kernels have 1 / |k - p|^2 and
    1 / |k + p|^2, which vanish at p = k (mu = 1 and mu = -1), so the split is there.
    mu = khat . phat: Gauss-Legendre on [-1, 1], nmu nodes; its nodes cluster at mu = +-1.

    Arrays have shape (len(k_out), 2 n_p, nmu); p broadcasts as (len(k_out), 2 n_p, 1) and mu as (nmu,).
    weight includes P(k) P(p), so J(k) = (weight * K).sum(axis=(-2, -1)).
    """

    def __init__(self, pk_lin, k_out, n_p: int = 200, nmu: int = 96, pmin: float = 1e-5, pmax: float = 1e2):
        '''pk_lin: callable, linear power spectrum P(k) [Mpc^3] for k [1/Mpc] (any 1D array of k)'''
        self.k = np.asarray(k_out, dtype=float)
        assert pmin < self.k.min() and self.k.max() < pmax, "k_out must lie inside (pmin, pmax)"
        k = self.k[:, None, None]

        # ln p on two panels split at p = k
        lnp_lo, w_lo = gauss_legendre(np.log(pmin), np.log(self.k), n_p)
        lnp_hi, w_hi = gauss_legendre(np.log(self.k), np.log(pmax), n_p)
        lnp = np.concatenate([lnp_lo, lnp_hi], axis=-1)[..., None]
        wlnp = np.concatenate([w_lo, w_hi], axis=-1)[..., None]
        self.p = np.exp(lnp)

        self.mu, wmu = np.polynomial.legendre.leggauss(nmu)
        self.kdotp = k * self.p * self.mu
        # |k - p|^2 and |k + p|^2, written so that they keep their digits where they vanish (p -> k, mu -> +-1)
        self.k_minus_p2 = (k - self.p)**2 + 2 * k * self.p * (1 - self.mu)
        self.k_plus_p2 = (k - self.p)**2 + 2 * k * self.p * (1 + self.mu)

        # d^3p / (2 pi)^3 = 2 pi p^3 dlnp dmu / (2 pi)^3
        Pk = pk_lin(self.k)[:, None, None]
        Pp = pk_lin(self.p.ravel()).reshape(self.p.shape)
        self.weight = self.p**3 * wlnp * wmu / (4 * np.pi**2) * Pk * Pp

    def integrate_13(self, ker):
        """J(k) = P(k) int d^3p / (2 pi)^3 K(k, p) P(p) for a kernel on the grid; returns an array (nk,)"""
        return (self.weight * ker).sum(axis=(-2, -1))

    def K1_ker(self):
        """K_1^J of Bakx et al. 2023, the kernel of J_1:
            [10 k^4 p^4 (k^2 + p^2) - (21 k^6 + 44 k^4 p^2 + 59 k^2 p^4) (k.p)^2 + 4 (19 k^2 + 7 p^2) (k.p)^4]
            / [42 k^2 p^4 |k + p|^2 |k - p|^2]"""
        k, p, kp = self.k[:, None, None], self.p, self.kdotp
        num = (10 * k**4 * p**4 * (k**2 + p**2) - (21 * k**6 + 44 * k**4 * p**2 + 59 * k**2 * p**4) * kp**2
               + 4 * (19 * k**2 + 7 * p**2) * kp**4)
        return num / (42 * k**2 * p**4 * self.k_plus_p2 * self.k_minus_p2)

    @cached_property
    def J1(self):
        """J_1(k), an array (nk,); half the matter P13 (delta^(3) and K_ij^(3) = TF(khat khat) delta^(3) give the same)"""
        return self.integrate_13(self.K1_ker())

    def term(self, i, j):
        """(13)+(31) part of the matrix element M_ij of the spectra, an array (N_ROWS, nk), as LoopIntegrals22.term.
        Only J_1 (Bakx et al. 2023), the terms of the linear biases b1^s (DELTA) and b1^g = b_K (K):
            [P_22^(0)]_(13)+(31) = 4/3 (b1^g)^2 J_1
            [P_02^(0)]_(13)+(31) = 2 sqrt(2/3) b1^s b1^g J_1     (half in M_DELTA,K, half in M_K,DELTA)
            [P_00^(0)]_(13)+(31) = 2 (b1^s)^2 J_1                (= the matter P13)
        Every other combination is zero here."""
        out = np.zeros((N_ROWS, len(self.k)))
        if i == K and j == K:
            out[P22_0] = 4 / 3 * self.J1
        elif {i, j} == {DELTA, K}:
            out[P02_0] = np.sqrt(2 / 3) * self.J1
        elif i == DELTA and j == DELTA:
            out[P00_0] = 2 * self.J1
        return out

class EFTTerms:
    def __init__(self, pk_lin, k_out, n_p: int = 200, nmu: int = 96, pmin: float = 1e-5, pmax: float = 1e2):
        self.k = np.asarray(k_out, dtype=float)
        self.P_lin = pk_lin(self.k)
        self.loopintegrals22 =LoopIntegrals22(pk_lin=pk_lin, k_out=k_out, nq=n_p, nmu=nmu, qmin=pmin, qmax=pmax)
        self.loopintegrals13 = LoopIntegrals13(pk_lin=pk_lin, k_out=k_out, n_p=n_p, nmu=nmu, pmin=pmin, pmax=pmax)

    def linear_term(self, i, j):
        """Linear part of the matrix element M_ij, an array (N_ROWS, nk), as LoopIntegrals22.term.
        Only delta and K_ij = TF(khat khat) delta are linear; with khat = z, K_ij has g0 = sqrt(3/2) K_zz = sqrt(2/3) delta:
            P_22^(0) = 2/3 (b1^g)^2 P_lin,    P_02^(0) = sqrt(2/3) b1^s b1^g P_lin,    P_00^(0) = (b1^s)^2 P_lin
        P_02 is split in half over M_DELTA,K and M_K,DELTA."""
        out = np.zeros((N_ROWS, len(self.k)))
        if i == K and j == K:
            out[P22_0] = 2 / 3 * self.P_lin
        elif {i, j} == {DELTA, K}:
            out[P02_0] = np.sqrt(2 / 3) / 2 * self.P_lin
        elif i == DELTA and j == DELTA:
            out[P00_0] = self.P_lin
        return out

    def stochastic_term(self, i, j):
        """Stochastic part of the matrix element M_ij (Bakx et al. 2023, Eq. 2.43): [P_00^(0)]_eps = 2 c^s and
        [P_22^(m)]_eps = 2 c^g for m = 0, 1, 2, as the cross terms of c with ONE: M_ONE,c = M_c,ONE = 1 gives 2 c."""
        out = np.zeros((N_ROWS, len(self.k)))
        if {i, j} == {ONE, CS}:
            out[P00_0] = np.ones(self.P_lin.shape, dtype=self.P_lin.dtype)
        if {i, j} == {ONE, CG}:
            out[P22_0] = np.ones(self.P_lin.shape, dtype=self.P_lin.dtype)
            out[P22_1] = np.ones(self.P_lin.shape, dtype=self.P_lin.dtype)
            out[P22_2] = np.ones(self.P_lin.shape, dtype=self.P_lin.dtype)
        return out

    def counter_term(self, i, j):
        """Counterterm (higher-derivative) part of the matrix element M_ij (Bakx et al. 2023, Eqs. 2.36-2.38).
        The linear bias becomes b1 + b_R k^2 (third order, but no loop integral), so to first order in b_R:
            P_22^(0) = 2/3 2 b1^g b_R^g k^2 P_lin,
            P_02^(0) = sqrt(2/3) (b1^s b_R^g + b1^g b_R^s) k^2 P_lin,
            P_00^(0) = 2 b1^s b_R^s k^2 P_lin.
        Bakx et al. write b_R R^2 k^2 with R = 1 h^-1 Mpc; here R is absorbed into b_R, which has units of 1 / k_out^2.
        Each b1 b_R pair is split in half over M_ij and M_ji; b_R b_R is O(k^4 P_lin) and dropped (Bakx footnote 10)."""
        out = np.zeros((N_ROWS, len(self.k)))
        k2P = self.k**2 * self.P_lin
        if {i, j} == {K, RG}:
            out[P22_0] = 2 / 3 * k2P
        elif {i, j} == {DELTA, RG} or {i, j} == {K, RS}:
            out[P02_0] = np.sqrt(2 / 3) / 2 * k2P
        elif {i, j} == {DELTA, RS}:
            out[P00_0] = k2P
        return out

    def all_terms(self):
        """M split by how it scales with the growth factor, an array (3, n, n, N_ROWS, nk) with n = len(bias_pars_idx):
        [0] stochastic (D^0), [1] linear + counter (D^2), [2] 22 + 13 (D^4), for pk_lin at the redshift where D = 1."""
        n = len(bias_pars_idx)
        all_terms = np.zeros((3, n, n, N_ROWS, len(self.k)))
        for i in bias_pars_idx:
            for j in bias_pars_idx:
                all_terms[0, i, j] += self.stochastic_term(i, j)
                all_terms[1, i, j] += self.linear_term(i, j) + self.counter_term(i, j)
                all_terms[2, i, j] += self.loopintegrals22.term(i, j) + self.loopintegrals13.term(i, j)
        return all_terms