from dataclasses import dataclass, field, replace
from typing import Literal
import numpy as np
import h5py
import healpy as hp
import pymaster as nmt

from b_modes_modules.cls_spec import ClSpec
from b_modes_modules.dataset import get_datasets, DataSet
    
def shape_noise_coupled(shapes, mask, count, n_mean, npix):
    """
    Coupled (pseudo-Cl) shape noise, NaMaster eq 37.
    """
    #TODO: pass intrinsic shape of galaxies, not the lensed shapes. decent approximation for now
    # float64 accumulator: numpy sums float16 input in float16, which saturates at 2048
    sigma_e_sq = np.mean(np.std(shapes, axis=0, dtype=np.float64)**2)
    omega_pix = 4 * np.pi / npix
    # map = sum(e) / n_mean per pixel, so Var(map_pix) = sigma_e^2 * count / n_mean^2
    return omega_pix * np.sum(mask**2 * sigma_e_sq * count / n_mean**2) / npix

def shot_noise_coupled(mask, n_mean, npix):
    """
    Coupled (pseudo-Cl) shot noise of the overdensity map, NaMaster eq 37. Poisson counts
    give Var(delta_pix) = 1 / n_mean in every observed pixel.
    """
    omega_pix = 4 * np.pi / npix
    return omega_pix * np.sum(mask**2 / n_mean) / npix

def build_field(dataset: DataSet, nside: int, field_mask=None):
    """dataset -> (NmtField, its analytic noise level): shape noise for a shape field,
    shot noise for a density field. Split out of calc_cl so a single dataset's field
    can be built once and reused across every pairing it participates in, instead of
    rebuilt from scratch per pair. field_mask: optional boolean array over the
    dataset's galaxies, True = keep."""
    dataset.convert_to_array()
    npix = hp.nside2npix(nside)
    pix, count = dataset.pix_count(nside)

    if field_mask is None:
        field_mask = np.ones(len(pix), dtype=bool)
    else:
        pix = pix[field_mask]
        count = np.bincount(pix, minlength=npix)

    # geometric ("pure") mask, 1 on the observed sky, evaluated at the pixel centres. It must not depend on
    # the galaxies: NaMaster deconvolves the mask as if it were independent of the field
    pix_centres = np.array(hp.pix2vec(nside, np.arange(npix))).T    # (npix, 3)
    mask = dataset.mask.in_mask(pix_centres).astype(float)
    observed = mask > 0
    n_mean = count[observed].mean()  # mean count per observed pixel

    if dataset.field_type == "density":
        delta_map = np.zeros(npix)
        delta_map[observed] = count[observed] / n_mean - 1

        field = nmt.NmtField(mask, [delta_map], beam=hp.pixwin(nside))  # spin-0 pixel window
        noise = shot_noise_coupled(mask, n_mean, npix)
        return field, noise
    elif dataset.field_type == "shape":
        # density-weighted shapes: sum(e) / n_mean per pixel = (1 + delta_g) * mean shape,
        # the same field as sum(g) / nbar per cell in the 3D box
        sum_e1 = np.bincount(pix, weights=dataset.shape[field_mask, 0], minlength=npix)
        sum_e2 = np.bincount(pix, weights=dataset.shape[field_mask, 1], minlength=npix)

        field = nmt.NmtField(mask, [sum_e1 / n_mean, sum_e2 / n_mean], purify_e=False, purify_b=False, beam=hp.pixwin(nside, pol=True)[1])
        noise = shape_noise_coupled(dataset.shape[field_mask], mask, count, n_mean, npix)
        return field, noise
    else:
        raise ValueError

def combine_fields(field_1, field_2, nside, nlb, cl_noise=None):
    lmax = 3 * nside - 1 # NaMaster straight up won't let us use anything else
    b = nmt.NmtBin.from_lmax_linear(lmax, nlb=nlb)
    w = nmt.NmtWorkspace.from_fields(field_1, field_2, b)
    cl = w.decouple_cell(nmt.workspaces.compute_coupled_cell(field_1, field_2), cl_noise=cl_noise)

    export_data = np.zeros((np.shape(cl)[0]+1, np.shape(cl)[1]))
    export_data[:np.shape(cl)[0], :] = cl
    export_data[-1, :] = b.get_effective_ells()
    return export_data

def cl_noise_for(clspec: ClSpec, is_auto: bool, noise: float):
    if not is_auto or not clspec.subtract_noise:
        return None

    lmax = 3 * clspec.nside - 1

    if clspec.tracer_1.field_type == "density":
        return np.full((1, lmax + 1), noise)

    # self-pair (i = j) noise of the density-weighted shape sum, sigma_e^2 / nbar: present whether the shapes are
    # intrinsic or pure lensing (IA off), and zero for unlensed circular galaxies since then sigma_e = 0
    cl_noise = np.zeros((4, lmax + 1))
    cl_noise[0] = noise
    cl_noise[3] = noise
    return cl_noise

def calc_cl(clspec: ClSpec, field_1_mask=None, field_2_mask=None, dataset1=None, dataset2=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (cl, zs_1, zs_2): the decoupled C_ell's (last row: effective ells) and the
    redshifts of the galaxies in tracer 1 and tracer 2. The redshifts have the photo-z
    scatter of clspec.sigma_z applied. Pass dataset1/dataset2 (from get_dataset) to
    skip loading them, e.g. when computing many masked spectra of the same data."""
    # TODO: consider returning the entire DataSet objects here instead of just the redshifts

    # unpack for convenience
    if dataset1 is None:
        dataset1, dataset2, clspec = get_datasets(clspec)
    elif dataset2 is None:
        raise ValueError("pass dataset2 too (the same object as dataset1 for an auto-spectrum)")
    nside = clspec.nside

    field_1, noise_1 = build_field(dataset1, nside, field_1_mask)
    if dataset2 is dataset1 and field_2_mask is field_1_mask:
        field_2, noise_2 = field_1, noise_1
    else:
        field_2, noise_2 = build_field(dataset2, nside, field_2_mask)

    # TODO: allow for different tracers to have different noises
    cl_noise = cl_noise_for(clspec, clspec.tracer_1 == clspec.tracer_2, noise_1)
    cl = combine_fields(field_1, field_2, nside, clspec.nlb, cl_noise=cl_noise)
    return cl, dataset1.zs, dataset2.zs