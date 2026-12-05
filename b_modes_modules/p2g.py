import numpy as np
from numba import njit
from typing import Literal
from scipy.fft import rfftn, fftfreq, rfftfreq

@njit(nogil=True)
def p2g(nside: int, lbox: float, ppos: np.ndarray, pval: np.ndarray, scheme: Literal["CIC",] = "CIC") -> np.ndarray:
    '''
    Straight up just sums particle contributions to each grid point. Normalization is left up to user
    '''
    gval = np.zeros((nside, nside, nside, np.shape(pval)[-1]), dtype=np.float32)
    dgrid = lbox / nside
    for pindex in range(ppos.shape[0]):
        x, y, z = ppos[pindex, 0] / dgrid, ppos[pindex, 1] / dgrid, ppos[pindex, 2] / dgrid
        i, j, k = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
        dx, dy, dz = x - i, y - j, z - k
        for ox in range(2):
            wx = dx if ox else 1 - dx
            for oy in range(2):
                wy = dy if oy else 1 - dy
                for oz in range(2):
                    wz = dz if oz else 1 - dz

                    w = wx * wy * wz
                    ii, jj, kk = (i + ox) % nside, (j + oy) % nside, (k + oz) % nside
                    for c in range(pval.shape[1]):
                        gval[ii, jj, kk, c] += w * pval[pindex, c]
    return gval

def calc_kgrid(lbox: float, nside: int):
    dgrid = lbox / nside
    kxy = 2 * np.pi * fftfreq(nside, dgrid) # kx = ky
    kz = 2 * np.pi * rfftfreq(nside, dgrid)
    kgridmag = np.sqrt(kxy[:, None, None]**2 + kxy[None, :, None]**2 + kz[None, None, :]**2)
    return kxy, kz, kgridmag


def g2kg(gval: np.ndarray) -> np.ndarray:
    nside = gval.shape[0]
    kfield = np.asarray(rfftn(gval, axes=(0, 1, 2), workers=-1))
    # deconvolve CIC smoothing, TODO: adjust for other schemes
    wxy = np.sinc(fftfreq(nside))**2
    wz = np.sinc(rfftfreq(nside))**2
    window = wxy[:, None, None] * wxy[None, :, None] * wz[None, None, :]
    kfield /= window[..., None]
    return kfield

def kg2ps_dens(nside: int, lbox: float, kfield: np.ndarray, kminmaxlog: tuple[float, float], kbinnum: int, kfield2: np.ndarray | None = None):
    '''
    we expect kfield.shape[-1] == 1
    with kfield2 (same shape) the cross power of kfield and kfield2, otherwise the auto power of kfield
    '''
    kfield2 = kfield if kfield2 is None else kfield2
    _, _, kgridmag = calc_kgrid(lbox, nside)
    normalized_power = np.real(kfield[..., 0] * np.conj(kfield2[..., 0])) * lbox**3 / nside**6

    # TODO: shot noise

    # each stored mode also stands for its mirror image at -k,
    # only the kz=0 and nyquist mode (in case of even amount of grid points) are already equal to their -k counterpart
    modeweight = np.full(kgridmag.shape, 2.0)
    modeweight[..., 0] = 1.0
    if nside % 2 == 0:
        modeweight[..., -1] = 1.0

    # bin borders
    kbins = np.logspace(kminmaxlog[0], kminmaxlog[1], kbinnum + 1)
    # calc which modes in bins
    binindex = np.digitize(kgridmag.ravel(), kbins) - 1
    inrange = (binindex >= 0) & (binindex < kbinnum)
    # only keep modes indexes of modes in bins
    binindex = binindex[inrange]
    modeweight_flat = modeweight.ravel()[inrange]

    nmodes = np.bincount(binindex, weights=modeweight_flat, minlength=kbinnum)
    Pk = np.bincount(binindex, weights=normalized_power.ravel()[inrange] * modeweight_flat, minlength=kbinnum) / nmodes
    kbinmeanmag = np.bincount(binindex, weights=kgridmag.ravel()[inrange] * modeweight_flat, minlength=kbinnum) / nmodes

    return kbinmeanmag, Pk, nmodes

def kg2ps_shape(nside: int, lbox: float, kfield: np.ndarray, kminmaxlog: tuple[float, float], kbinnum: int, kfielddens: np.ndarray | None = None, shapenoise: float = 0.0):
    '''
    we expect kfield.shape[-1] == 6: trace-free shape tensor (see remove_trace) order xx, yy, zz, xy, xz, yz
    if kfielddens is provided (kfielddens.shape[-1] == 1) we also calculate cross correlations between density and shape
    Pk columns: P_22^(0), P_22^(pm 1), P_22^(pm 2), and with kfielddens also P_02^(0), P_00^(0)
    shapenoise (see shape_noise) is subtracted from the three P_22 columns; the shot noise of the density field is not subtracted
    Pk_cov[b] is the gaussian covariance between the columns of Pk in bin b (different bins are uncorrelated)
    '''
    kxy, kz, kgridmag = calc_kgrid(lbox, nside)

    # each stored mode also stands for its mirror image at -k,
    # only the kz=0 and nyquist mode (in case of even amount of grid points) are already equal to their -k counterpart
    modeweight = np.full(kgridmag.shape, 2.0)
    modeweight[..., 0] = 1.0
    if nside % 2 == 0:
        modeweight[..., -1] = 1.0

    # bin borders
    kbins = np.logspace(kminmaxlog[0], kminmaxlog[1], kbinnum + 1)
    # calc which modes in bins
    binindex = np.digitize(kgridmag.ravel(), kbins) - 1
    inrange = (binindex >= 0) & (binindex < kbinnum)
    # only keep modes indexes of modes in bins
    binindex = binindex[inrange]
    modeweight_flat = modeweight.ravel()[inrange]

    nmodes = np.bincount(binindex, weights=modeweight_flat, minlength=kbinnum)
    Pk = bin_helicity(kfield, kxy, kz, kbins, kfielddens=kfielddens) * lbox**3 / nside**6 / nmodes[:, None]
    kbinmeanmag = np.bincount(binindex, weights=kgridmag.ravel()[inrange] * modeweight_flat, minlength=kbinnum) / nmodes

    # gaussian covariance from the measured (signal + noise) power: Cov(P_ab, P_cd) = (P_ac P_bd + P_ad P_bc) / nmodes, nmodes counting k and -k.
    # different helicities are uncorrelated (Bakx Eq. 2.28), pm 1 and pm 2 each average two independent components
    P22_0, P22_1, P22_2 = Pk[:, 0], Pk[:, 1], Pk[:, 2]
    Pk_cov = np.zeros((kbinnum, Pk.shape[1], Pk.shape[1]))
    Pk_cov[:, 0, 0] = 2 * P22_0**2
    Pk_cov[:, 1, 1] = P22_1**2
    Pk_cov[:, 2, 2] = P22_2**2
    if kfielddens is not None:
        P02, P00 = Pk[:, 3], Pk[:, 4]
        Pk_cov[:, 3, 3] = P00 * P22_0 + P02**2
        Pk_cov[:, 4, 4] = 2 * P00**2
        Pk_cov[:, 0, 3] = Pk_cov[:, 3, 0] = 2 * P02 * P22_0
        Pk_cov[:, 0, 4] = Pk_cov[:, 4, 0] = 2 * P02**2
        Pk_cov[:, 3, 4] = Pk_cov[:, 4, 3] = 2 * P02 * P00
    Pk_cov /= nmodes[:, None, None]

    Pk[:, :3] -= shapenoise

    return kbinmeanmag, Pk, Pk_cov, nmodes

def measure_helicity_ps(mass_grid: np.ndarray, gal_pos: np.ndarray, gal_in: np.ndarray, lbox: float, kbinnum: int = 20, kminmaxlog: tuple[float, float] | None = None):
    nside = mass_grid.shape[0]
    if kminmaxlog is None:
        kminmaxlog = (np.log10(0.99 * 2 * np.pi / lbox), np.log10(np.pi * nside / lbox / 2))

    dens_grid = mass_grid.reshape(nside, nside, nside, 1).copy() # rest of module requires this shape
    dens_grid /= dens_grid.mean(dtype=np.float64)
    kdens = g2kg(dens_grid)
    del dens_grid

    g = remove_trace(gal_in.astype(np.float64)).astype(np.float32)
    shapes = p2g(nside, lbox, gal_pos, g)
    shapes /= g.shape[0] / nside**3
    kshapes = g2kg(shapes)
    del shapes

    return kg2ps_shape(nside, lbox, kshapes, kminmaxlog, kbinnum, kfielddens=kdens, shapenoise=shape_noise(g, lbox))

def remove_trace(I: np.ndarray) -> np.ndarray:
    trace = I[:, 0] + I[:, 1] + I[:, 2]
    g = I / trace[:, None]
    g[:, :3] -= 1 / 3
    return g

def shape_noise(g: np.ndarray, lbox: float) -> float:
    '''Poisson shape noise per helicity component, <g_ij g_ij> / (5 nbar), from trace-free tensors (see remove_trace)'''
    gg = (g[:, :3]**2).sum(axis=1) + 2 * (g[:, 3:]**2).sum(axis=1) # off-diagonals count twice
    return gg.mean(dtype=np.float64) / 5 * lbox**3 / g.shape[0]

@njit(nogil=True)
def contract(ax, ay, az, gxx, gyy, gzz, gxy, gxz, gyz, bx, by, bz):
    """a_i G_ij b_j for a symmetric G stored as xx, yy, zz, xy, xz, yz"""
    return (ax * (gxx * bx + gxy * by + gxz * bz)
            + ay * (gxy * bx + gyy * by + gyz * bz)
            + az * (gxz * bx + gyz * by + gzz * bz))

@njit(nogil=True)
def bin_helicity(kfield, kxy, kz, kbins, kfielddens = None):
    nbin = kbins.shape[0] - 1
    nside, nkz = kxy.shape[0], kz.shape[0]
    nmodes = np.zeros(nbin)
    ksum = np.zeros(nbin)
    # columns: P_22^(0), P_22^(pm 1), P_22^(pm 2), and with a density field also P_02^(0), P_00^(0)
    psum = np.zeros((nbin, 3 if kfielddens is None else 5))
    for ix in range(nside):
        for iy in range(nside):
            for iz in range(nkz):
                kmag = np.sqrt(kxy[ix]**2 + kxy[iy]**2 + kz[iz]**2)
                b = np.searchsorted(kbins, kmag, side="right") - 1
                if b < 0 or b >= nbin or kmag == 0.0:
                    continue

                wz = 1.0 if (iz == 0 or (nside % 2 == 0 and iz == nkz - 1)) else 2.0
                kxhat, kyhat, kzhat = kxy[ix] / kmag, kxy[iy] / kmag, kz[iz] / kmag

                # choose e1
                if ix == 0 and iy == 0:
                    # khat is along z
                    e1x, e1y, e1z = 1.0, 0.0, 0.0
                else:
                    e1x, e1y, e1z = kyhat / np.sqrt(kxhat**2 + kyhat**2), -kxhat / np.sqrt(kxhat**2 + kyhat**2), 0.0

                # choose e2
                e2x, e2y, e2z = kyhat * e1z - kzhat * e1y, kzhat * e1x - kxhat * e1z, kxhat * e1y - kyhat * e1x

                # load shape tensor components
                gxx, gyy, gzz = kfield[ix, iy, iz, 0], kfield[ix, iy, iz, 1], kfield[ix, iy, iz, 2]
                gxy, gxz, gyz = kfield[ix, iy, iz, 3], kfield[ix, iy, iz, 4], kfield[ix, iy, iz, 5]

                # components of G in the (khat, e1, e2) basis
                Gkk = contract(kxhat, kyhat, kzhat, gxx, gyy, gzz, gxy, gxz, gyz, kxhat, kyhat, kzhat)
                Gk1 = contract(kxhat, kyhat, kzhat, gxx, gyy, gzz, gxy, gxz, gyz, e1x, e1y, e1z)
                Gk2 = contract(kxhat, kyhat, kzhat, gxx, gyy, gzz, gxy, gxz, gyz, e2x, e2y, e2z)
                G11 = contract(e1x, e1y, e1z, gxx, gyy, gzz, gxy, gxz, gyz, e1x, e1y, e1z)
                G22 = contract(e2x, e2y, e2z, gxx, gyy, gzz, gxy, gxz, gyz, e2x, e2y, e2z)
                G12 = contract(e1x, e1y, e1z, gxx, gyy, gzz, gxy, gxz, gyz, e2x, e2y, e2z)

                # helicity components
                g0 = np.sqrt(1.5) * Gkk
                g1a, g1b = np.sqrt(2.0) * Gk1, np.sqrt(2.0) * Gk2
                g2a, g2b = (G11 - G22) / np.sqrt(2.0), np.sqrt(2.0) * G12

                psum[b, 0] += wz * abs(g0)**2 # P_22^(0)
                psum[b, 1] += wz * (abs(g1a)**2 + abs(g1b)**2) / 2 # P_22^(pm 1)
                psum[b, 2] += wz * (abs(g2a)**2 + abs(g2b)**2) / 2 # P_22^(pm 2)

                if kfielddens is not None:
                    d = kfielddens[ix, iy, iz, 0]
                    psum[b, 3] += wz * (d.real * g0.real + d.imag * g0.imag) # P_02^(0), Re(d* g0)
                    psum[b, 4] += wz * abs(d)**2 # P_00^(0)
    return psum


