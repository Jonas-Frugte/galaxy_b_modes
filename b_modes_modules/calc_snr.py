from functools import cache
import itertools
import numpy as np

from b_modes_modules.cls_spec import ClSpec, Tracer, Mask
from b_modes_modules.filepaths import FilePaths
from b_modes_modules.dataset import get_dataset
from b_modes_modules.calc_cls import build_field, combine_fields, cl_noise_for

ARCMIN2_PER_STERADIAN = (180 / np.pi)**2 * 3600

def shape_noise_euclid(sigma_e, n_gal_per_arcmin2, num_z_bins, gal_fraction=1.0):
    # Euclid noise sigma_e^2 / n is in shear units (e ~ gamma); our shapes are distortions (e ~ 2 gamma), so x4
    n_per_sr = gal_fraction * n_gal_per_arcmin2 * ARCMIN2_PER_STERADIAN / num_z_bins
    return 4 * sigma_e**2 / n_per_sr

def bin_pairs(num_z_bins):
    return list(itertools.combinations_with_replacement(range(num_z_bins), 2))

# cached: calc_snr is typically called for several lmax with the same settings
@cache
def bin_pair_cls(observer, lens_order, IA, num_z_bins, sigma_z, nside, nlb, subtract_noise, mask=Mask()):
    """BB bandpowers for every z-bin pair: ells (n_ells,) and cls (n_ells, n_pairs)."""
    filepaths = FilePaths(CAT_NAME=f"real_cat_{observer}")
    tracers = [Tracer(bin_num=i, filepaths=filepaths, lens_order=lens_order, IA=IA) for i in range(num_z_bins)]
    # we only need the spec object once, we refer to the tracers directly
    spec = ClSpec(tracer_1=tracers[0], tracer_2=tracers[0], num_z_bins=num_z_bins, sigma_z=sigma_z,
                  nside=nside, nlb=nlb, subtract_noise=subtract_noise, mask=mask)

    fields, noises = [], []
    for tracer in tracers:
        dataset, _ = get_dataset(tracer, spec)
        field, noise = build_field(dataset, nside)
        fields.append(field)
        noises.append(noise)

    cls = []
    for i, j in bin_pairs(num_z_bins):
        cl_noise = cl_noise_for(spec, i == j, noises[i])
        cl = combine_fields(fields[i], fields[j], nside, nlb, cl_noise=cl_noise)
        cls.append(cl[3])
    ells = cl[-1]
    return ells, np.array(cls).T # .T makes cls.append go from n_pairs x n_ells to n_ells x n_pairs

def calc_snr(lmax, observers=range(8), lens_order=2, IA="real", num_z_bins=6, sigma_z=0.05, nside=512, nlb=32,
             subtract_noise=True, f_sky=0.36, n_gal_per_arcmin2=30.0, sigma_e=0.30, mask=Mask(), gal_fraction=1.0, lmin=0):
    results = [bin_pair_cls(observer, lens_order, IA, num_z_bins, sigma_z, nside, nlb, subtract_noise, mask)
               for observer in observers]
    ells = results[0][0]
    cls = np.mean([cls for _, cls in results], axis=0)

    keep = (ells >= lmin) & (ells <= lmax)  # cuts on the bandpower's effective ell
    ells, cls = ells[keep], cls[keep]

    pairs = bin_pairs(num_z_bins)
    pair_index = {pair: idx for idx, pair in enumerate(pairs)}
    noise = shape_noise_euclid(sigma_e, n_gal_per_arcmin2, num_z_bins, gal_fraction=gal_fraction)

    def C_tot(a, b):
        signal = cls[:, pair_index[(min(a, b), max(a, b))]]
        return signal + noise if a == b else signal

    denom = (2 * ells + 1) * f_sky * nlb
    cov = np.zeros((len(ells), len(pairs), len(pairs)))
    for p1, (a, b) in enumerate(pairs):
        for p2, (c, d) in enumerate(pairs):
            cov[:, p1, p2] = (C_tot(a, c) * C_tot(b, d) + C_tot(a, d) * C_tot(b, c)) / denom

    x = np.linalg.solve(cov, cls[:, :, np.newaxis])[:, :, 0]
    return np.sqrt(np.sum(cls * x))

if __name__ == "__main__":
    for lmax in [200, 500, 1000]:
        print(f"lmax={lmax}: SNR={calc_snr(lmax):.3f}")
