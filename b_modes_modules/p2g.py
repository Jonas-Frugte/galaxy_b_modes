import numpy as np
from numba import njit
from typing import Literal
from scipy.fft import rfftn, fftfreq, rfftfreq

@njit(nogil=True)
def p2g(nside: int, lbox: float, ppos: np.ndarray, pval: np.ndarray, scheme: Literal["CIC", "TSC"] = "CIC") -> np.ndarray:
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

def p2kg(nside: int, lbox: float, ppos: np.ndarray, pval: np.ndarray, scheme: Literal["CIC",] = "CIC") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gval = p2g(nside=nside, lbox=lbox, ppos=ppos, pval=pval, scheme=scheme)
    gval /= ppos.shape[0] / nside**3
    kfield = rfftn(gval, axes=(0, 1, 2), workers=-1)
    dgrid = lbox / nside
    kxy = 2 * np.pi * fftfreq(nside, dgrid) # kx = ky
    kz = 2 * np.pi * rfftfreq(nside, dgrid)
    # deconvolve CIC smoothing, TODO: adjust for other schemes
    wxy = np.sinc(fftfreq(nside))**2
    wz = np.sinc(rfftfreq(nside))**2
    window = wxy[:, None, None] * wxy[None, :, None] * wz[None, None, :]
    kfield /= window[..., None] 
    kgridmag = np.sqrt(kxy[:, None, None]**2 + kxy[None, :, None]**2 + kz[None, None, :]**2)
    return kxy, kz, kgridmag, kfield


def p2ps_dens(kminmaxlog: tuple[float, float], kbinnum: int, nside: int, lbox: float, ppos: np.ndarray, pval: np.ndarray, scheme: Literal["CIC", "TSC"] = "CIC"):
    _, _, kgridmag, kfield = p2kg(nside=nside, lbox=lbox, ppos=ppos, pval=pval, scheme=scheme)
    normalized_power = np.abs(kfield[..., 0])**2 * lbox**3 / nside**6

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

def remove_trace(I: np.ndarray) -> np.ndarray:
    trace = I[:, 0] + I[:, 1] + I[:, 2]
    g = I / trace[:, None]
    g[:, :3] -= 1 / 3
    return g

@njit(nogil=True)
def contract(ax, ay, az, gxx, gyy, gzz, gxy, gxz, gyz, bx, by, bz):
    """a_i G_ij b_j for a symmetric G stored as xx, yy, zz, xy, xz, yz"""
    return (ax * (gxx * bx + gxy * by + gxz * bz)
            + ay * (gxy * bx + gyy * by + gyz * bz)
            + az * (gxz * bx + gyz * by + gzz * bz))

@njit(nogil=True)
def bin_helicity(kfield, kxy, kz, kbins):
    nbin = kbins.shape[0] - 1
    nside, nkz = kxy.shape[0], kz.shape[0]
    nmodes = np.zeros(nbin)
    ksum = np.zeros(nbin)
    psum = np.zeros((nbin, 4))
    for ix in range(nside):
        for iy in range(nside):
            for iz in range(nside):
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
                gxx, gyy, gzz = kfield[ix, iy, iz, 1], kfield[ix, iy, iz, 2], kfield[ix, iy, iz, 3]
                gxy, gxz, gyz = kfield[ix, iy, iz, 4], kfield[ix, iy, iz, 5], kfield[ix, iy, iz, 6]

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
    return psum

def p2ps_shape(kminmaxlog: tuple[float, float], kbinnum: int, nside: int, lbox: float, ppos: np.ndarray, pval: np.ndarray, scheme: Literal["CIC", "TSC"] = "CIC"):
    pval = remove_trace(pval)
    kxy, kz, kgridmag, kfield = p2kg(nside=nside, lbox=lbox, ppos=ppos, pval=pval, scheme=scheme)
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
    Pk = bin_helicity(kfield, kxy, kz, kbins) / nmodes[:, None]
    kbinmeanmag = np.bincount(binindex, weights=kgridmag.ravel()[inrange] * modeweight_flat, minlength=kbinnum) / nmodes

    return kbinmeanmag, Pk, nmodes

