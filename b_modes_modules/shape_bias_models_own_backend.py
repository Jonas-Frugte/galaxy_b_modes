from __future__ import annotations  # lets IaEft's type hints name SnapshotSetup, which is defined further down

import itertools
from dataclasses import astuple, dataclass, field, fields

import numpy as np
import pyccl as ccl
from fastpt import FASTPT
from fastpt.IA.IA_ct import P_IA_13F, P_IA_13G
from scipy.fft import fht, fhtoffset
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.optimize import least_squares

from b_modes_modules.cosmology_spec import CosmologySpec
from b_modes_modules.eft_ia_integrals import EFTTerms, ONE, DELTA, K, DK, KK, T, CS, CG, RS, RG, bias_pars_idx, bias_pars_idx_not_stoch, bias_pars_idx_stoch

# Rows of every term(i, j): the spectra in the order of the columns of p2g.kg2ps_shape (per real helicity component).
P22_0, P22_1, P22_2, P02_0, P00_0 = 0, 1, 2, 3, 4
N_ROWS = 5

EE, BB, DELTAE = 0, 1, 2

class IAModel:
    '''
    attributes:
    A (neft, nmodel)
    b_model (nz, npop, nmodel)
    b_eft (nz, npop, neft)
    fractions (nz, npop)
    zs (nz,) (CAN BE NONE)
    '''
    def __init__(self, A, b_model, b_eft_def=None, zs=None, weights=None):
        self.A = np.asarray(A)
        self.zs = zs
        weights = np.ones(1) if weights is None else np.asarray(weights)
        npop = weights.shape[-1]
        nz = len(zs) if zs is not None else 1
        neft, nmodel = self.A.shape
        if b_eft_def is None:
            b_eft_def = np.eye(neft)[ONE]
        b_eft_def = np.broadcast_to(b_eft_def, (nz, npop, neft))
        self.b_model = np.broadcast_to(b_model, (nz, npop, nmodel))
        weights = np.broadcast_to(weights, (nz, npop))
        self.fractions = weights / weights.sum(axis=1, keepdims=True)
        self.b_eft = np.where(np.any(self.A != 0, axis=1), self.b_model @ self.A.T, b_eft_def)

    def b_eft_wa(self, zsout=None):
        assert (zsout is None and self.zs is None) or (zsout is not None and self.zs is not None)
        if zsout is None:
            b, f = self.b_eft, self.fractions
        else:
            b, f = self.at_z(zsout)
        return np.einsum("qx,qxi->qi", f, b)

    def process_der(self, der_v: np.ndarray):
        return np.einsum('ji,j...->i...', self.A, der_v)

    def interp_weights(self, zsout):
        '''
        Return (nzout, nz) shaped matrix. 
        '''
        return make_interp_spline(self.zs, np.eye(len(self.zs)), k=min(2, len(self.zs) - 1))(zsout, extrapolate=False)

    def at_z(self, zsout):
        W = self.interp_weights(zsout)
        return np.einsum("qn,nxi->qxi", W, self.b_eft), W @ self.fractions

class LimberSetup():
    """Limber projection onto C_ell.
    dndz_1, dndz_2: tuples (z, n(z)) of the TRUE redshifts; gE correlates positions of bin 1 with shapes of bin 2."""

    def __init__(self, ells, dndz_1, dndz_2=None, num_z_samples=100, k=np.logspace(-4, 2, 1000), zmax=None):
        self.ells = np.asarray(ells)
        self.num_z_samples = num_z_samples
        self.zmax = zmax

        if dndz_2 is None:
            dndz_2 = dndz_1

        # galaxies above zmax are left out of the model. CCL normalizes the cut n(z) again, so the C_ell are scaled
        # back by the kept fractions: the galaxies below zmax keep their weight in the full sample
        self.kept = 1.0
        if zmax is not None:
            cut = []
            for i, (z, nz) in enumerate((dndz_1, dndz_2)):
                z, nz = np.asarray(z), np.asarray(nz)
                kept = np.trapezoid(nz[z <= zmax], z[z <= zmax]) / np.trapezoid(nz, z)
                print(f"zmax = {zmax}: throwing away {100 * (1 - kept):.2f}% of the galaxies in bin {i + 1}")
                self.kept *= kept
                cut.append((z[z <= zmax], nz[z <= zmax]))
            dndz_1, dndz_2 = cut

        self.z_1, self.nz_1 = dndz_1
        self.z_2, self.nz_2 = dndz_2

    def get_zs(self):
        return np.linspace(0, max(self.z_1.max(), self.z_2.max()), self.num_z_samples)

    def project(self, cosmo, all_Pzk_terms, zs, ks):
        self.shape_tracer_1 = ccl.WeakLensingTracer(cosmo, dndz=(self.z_1, self.nz_1), has_shear=False,
                                                    ia_bias=(self.z_1, np.ones_like(self.z_1)), use_A_ia=False)
        self.shape_tracer_2 = ccl.WeakLensingTracer(cosmo, dndz=(self.z_2, self.nz_2), has_shear=False,
                                                    ia_bias=(self.z_2, np.ones_like(self.z_2)), use_A_ia=False)
        self.density_tracer_1 = ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(self.z_1, self.nz_1),
                                                       bias=(self.z_1, np.ones_like(self.z_1)))

        self.tracers = {EE: (self.shape_tracer_1, self.shape_tracer_2),
                        BB: (self.shape_tracer_1, self.shape_tracer_2),
                        DELTAE: (self.density_tracer_1, self.shape_tracer_2)}

        Cl =np.zeros([*all_Pzk_terms.shape[:3], self.ells.shape[0]])
        for corr in (EE, BB, DELTAE):
            for par1, par2 in itertools.combinations_with_replacement(bias_pars_idx, 2):
                Pzk = all_Pzk_terms[par1, par2, corr, :, :]
                Cl[par1, par2, corr, :] = self.project_one(cosmo, corr, Pzk, zs, ks)
                Cl[par2, par1, corr, :] = Cl[par1, par2, corr, :]
        return Cl

    def project_one(self, cosmo, corr, Pzk, zs, ks):
        pk2D = ccl.Pk2D(a_arr=1 / (1 + zs[::-1]), lk_arr=np.log(ks), pk_arr=Pzk[::-1], is_logp=False)
        return self.kept * np.asarray(ccl.angular_cl(cosmo, *self.tracers[corr], self.ells, p_of_k_a=pk2D))


def get_D_mat(cosmo, zs):
    # convenience function
    D = ccl.growth_factor(cosmo, 1 / (1 + np.atleast_1d(zs)))  # atleast_1d: a scalar z gives shape (1,)
    D_mat = np.zeros([3, *D.shape])
    D_mat[0] += np.ones(D.shape)
    D_mat[1] += D**2
    D_mat[2] += D**4
    return D_mat

class IaEft:
    def __init__(self, k_out, cosmology: CosmologySpec, limber_setup: LimberSetup | None = None, snapshot_setup: SnapshotSetup | None = None):
        # set up cosmology and get linear powerspectrum callable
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
        self.P_lin = ccl.linear_matter_power(self.cosmo, k_out, 1.0)

        # EFTTerms evaluates P_lin on its whole quadrature grid (q, p), not only on k_out, so it needs a callable
        self.eftTerms = EFTTerms(lambda k: ccl.linear_matter_power(self.cosmo, k, 1.0), k_out)
        self.all_terms_3D = self.eftTerms.all_terms() # (3, npar, npar, 5, nk)
        all_terms_shape = list(self.all_terms_3D.shape)
        self.all_terms_EB = np.zeros([*all_terms_shape[:-2], 3, all_terms_shape[-1]]) # (3, npar, npar, 3, nk)
        self.all_terms_EB[..., EE, :] = 0.375 * self.all_terms_3D[..., P22_0, :] + 0.125 * self.all_terms_3D[..., P22_2, :]
        self.all_terms_EB[..., BB, :] = 0.5 * self.all_terms_3D[..., P22_1, :]
        self.all_terms_EB[..., DELTAE, :] = np.sqrt(0.375) * self.all_terms_3D[..., P02_0, :]

        # at this point we set up everything for 3d helicity powerspectra and derivatives
        # now we set up limber and 2d w projection stuff

        self.limber_setup = limber_setup
        self.snapshot_setup = snapshot_setup
        
        if limber_setup is not None:
            self.zs_limber = limber_setup.get_zs()
            self.D_mat_limber = get_D_mat(self.cosmo, self.zs_limber)
            self.k_out = k_out
            all_terms_EB_for_limber = np.einsum("ab,aijrk->ijrbk", self.D_mat_limber, self.all_terms_EB) # (npar, npar, 3, nz, nk)
            self.all_terms_limber = limber_setup.project(self.cosmo, all_terms_EB_for_limber, self.zs_limber, k_out) # (npar, npar, 3, nell)

    def get_ps_3D(self, zs, iamodel: IAModel, which_ps: np.ndarray = np.ones(5, dtype=bool)):
        '''
        shape of result without flattening: (n_z, n_powerspectra, n_k)
        '''
        ns, s = bias_pars_idx_not_stoch, bias_pars_idx_stoch
        terms = self.all_terms_3D[..., which_ps, :]
        v = iamodel.b_eft_wa()[0, ns]
        b, f = iamodel.b_eft[0], iamodel.fractions[0]
        D_mat = get_D_mat(self.cosmo, zs)
        result = np.einsum("ab,i,j,aijrk->brk", D_mat, v, v, terms[:, ns][:, :, ns])
        result += 2 * np.einsum("ab,x,xi,xj,aijrk->brk", D_mat, f**2, b[:, ns], b[:, s], terms[:, ns][:, :, s])
        return result.reshape(-1)

    def get_der_3D(self, zs, iamodel: IAModel, which_ps: np.ndarray = np.ones(5, dtype=bool)):
        '''
        shape of result without flattening: (n_eft, n_z, n_powerspectra, n_k)
        '''
        assert iamodel.fractions.shape == (1, 1), "Can't accept multiple populations when taking derivatives"
        v = iamodel.b_eft_wa()[0]
        D_mat = get_D_mat(self.cosmo, zs)
        ders = 2 * np.einsum("ab,i,aijrk->jbrk", D_mat, v, self.all_terms_3D[..., which_ps, :])
        return iamodel.process_der(ders.reshape(ders.shape[0], -1))

    def get_ps_angular_fast(self, iamodel: IAModel, which_ps: np.ndarray = np.ones(3, dtype=bool)):
        assert self.limber_setup is not None, "Must provide LimberSetup object"
        ns, s = bias_pars_idx_not_stoch, bias_pars_idx_stoch
        terms = self.all_terms_limber[..., which_ps, :]
        v = iamodel.b_eft_wa()[0, ns]
        b, f = iamodel.b_eft[0], iamodel.fractions[0]
        result = np.einsum("i,j,ijrl->rl", v, v, terms[ns][:, ns])
        result += 2 * np.einsum("x,xi,xj,ijrl->rl", f**2, b[:, ns], b[:, s], terms[ns][:, s])
        return result.reshape(-1)

    def get_ps_angular_z_dep(self, iamodel: IAModel, which_ps: np.ndarray = np.ones(3, dtype=bool)):
        assert self.limber_setup is not None, "Must provide LimberSetup object"
        assert iamodel.zs.min() <= self.zs_limber.min() and iamodel.zs.max() >= self.zs_limber.max(), "IAModel zs must cover the Limber z range"
        ns, s = bias_pars_idx_not_stoch, bias_pars_idx_stoch
        terms = self.all_terms_EB[..., which_ps, :]
        b, f = iamodel.at_z(self.zs_limber)
        v = np.einsum("bx,bxi->bi", f, b[..., ns])
        Pzk = np.einsum("ab,bi,bj,aijrk->rbk", self.D_mat_limber, v, v, terms[:, ns][:, :, ns], optimize=True)
        Pzk += 2 * np.einsum("ab,bx,bxi,bxj,aijrk->rbk", self.D_mat_limber, f**2, b[..., ns], b[..., s], terms[:, ns][:, :, s], optimize=True)
        result = [self.limber_setup.project_one(self.cosmo, corr, P, self.zs_limber, self.k_out) for corr, P in zip(np.flatnonzero(which_ps), Pzk)]
        return np.array(result).reshape(-1)

    def get_der_angular(self, iamodel: IAModel, which_ps: np.ndarray = np.ones(3, dtype=bool)):
        assert self.limber_setup is not None, "Must provide LimberSetup object"
        assert iamodel.fractions.shape == (1, 1), "Can't accept multiple populations when taking derivatives"
        v = iamodel.b_eft_wa()[0]
        ders = 2 * np.einsum("i,ijrl->jrl", v, self.all_terms_limber[..., which_ps, :])
        return iamodel.process_der(ders.reshape(ders.shape[0], -1))

# TODO: incorporate this into IaEft
class SnapshotSetup():
    """Snapshot at a single redshift, projected onto w(r_p) [cMpc] for Pi_max -> infinity (only mu = 0 contributes)."""

    def __init__(self, cosmology: CosmologySpec, z, r_p, k=np.logspace(-4, 2, 1000), k_damp=20.0):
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

def fit_3D(model: IaEft, z: float, iamodel: IAModel, Pk: np.ndarray, Pk_cov: np.ndarray, which_ps_idx, kmin: float, kmax: float, starts=()):
    assert iamodel.fractions.shape == (1, 1), "fit_3D meant for fitting single population at single redshift"
    k = model.eftTerms.k
    which_ps_bool = np.isin(np.arange(N_ROWS), which_ps_idx)
    which_ps_idx = np.flatnonzero(which_ps_bool)
    in_k_mask = (k > kmin) & (k < kmax)
    data = Pk[in_k_mask][:, which_ps_idx].T # (nrows, nk)

    W = np.linalg.inv(np.linalg.cholesky(Pk_cov[in_k_mask][:, which_ps_idx][:, :, which_ps_idx]))
    b_eft_def = iamodel.b_eft[0, 0] # default pars that don't get changed when fitting

    def residuals(pars):
        P = model.get_ps_3D(z, IAModel(iamodel.A, pars, b_eft_def), which_ps_bool).reshape(len(which_ps_idx), -1)[:, in_k_mask]
        return np.einsum("kab,bk->ak", W, P - data).ravel()

    def jacobian(pars):
        der = model.get_der_3D(z, IAModel(iamodel.A, pars, b_eft_def), which_ps_bool).reshape(len(pars), len(which_ps_idx), -1)[:, :, in_k_mask]
        return np.einsum("kab,pbk->akp", W, der).reshape(-1, len(pars))

    fits = [least_squares(residuals, x0, jac=jacobian) for x0 in [iamodel.b_model[0, 0], *starts]]
    fit = min(fits, key=lambda f: f.cost) # scientists reveal the huh?
    cov = np.linalg.inv(fit.jac.T @ fit.jac)
    return fit.x, cov, 2 * fit.cost, fit.fun.size - fit.x.size
