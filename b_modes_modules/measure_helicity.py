import h5py
import numpy as np

from b_modes_modules.p2g import p2g, g2kg, kg2ps_shape, kg2ps_cross, remove_trace, shape_noise


def load_galaxies(path):
    '''
    galaxies of one snapshot file (snapshots/snap_*.hdf5): pos (ngal, 3) comoving Mpc, g (ngal, 6) trace-free shapes I / Tr I - 1/3
    (order xx, yy, zz, xy, xz, yz), log_mass log10 host M_200m [M_sun], log_mstar log10 stellar mass [M_sun], is_central, n_star,
    and lbox [Mpc] and redshift of the snapshot
    '''
    with h5py.File(path) as f:
        return dict(
            pos=f["position"][:],
            g=remove_trace(f["stellar_inertia_tensor"][:].astype(np.float64)).astype(np.float32),
            log_mass=np.log10(f["host_halo_mass_200m"][:] * 1e10),  # masses are stored in units of 10^10 M_sun
            log_mstar=np.log10(f["stellar_mass"][:] * 1e10),
            is_central=f["is_central"][:].astype(bool),
            n_star=f["n_star_particles"][:],
            lbox=float(f.attrs["box_size"][0]),
            redshift=float(f.attrs["redshift"][0]),
        )


def load_matter(path):
    '''
    matter field of one density grid file (density_grids/nside*/snap_*.hdf5): kfield, the fourier transform of 1 + delta_m
    with the CIC window deconvolved, shape (nside, nside, nside // 2 + 1, 1), and lbox [Mpc] and redshift of the grid
    '''
    with h5py.File(path) as f:
        assert f.attrs["scheme"] == "CIC"  # g2kg deconvolves CIC
        mass = f["mass"][:][..., None]
        lbox, redshift = float(f.attrs["box_size"]), float(f.attrs["redshift"])
    mass /= mass.mean(dtype=np.float64)
    return dict(kfield=g2kg(mass), lbox=lbox, redshift=redshift)


def measure(gal, matter, mask=None, kbinnum=20):
    '''
    power spectra of the galaxies gal[mask] (gal from load_galaxies, mask a boolean array over the galaxies, None for all of them)
    and the matter field (from load_matter), in kbinnum log k bins from just below the fundamental mode to half the nyquist frequency.
    the shape field is the sum of the shapes per cell over the mean number of galaxies per cell (so density weighted), the galaxy
    field is 1 + delta_g. returns a dict with
    k (kbinnum,): mean |k| per bin [1/Mpc], nmodes: modes per bin, counting k and -k, ngal, nbar [1/Mpc^3]
    Pk (kbinnum, 5) [Mpc^3]: P_22^(0), P_22^(pm 1), P_22^(pm 2) (shape x shape, per real helicity component, shape noise
        subtracted), P_02^(0) (matter x shape) and P_00^(0) (matter x matter), the columns of p2g.kg2ps_shape
    Pk_cov (kbinnum, 5, 5): gaussian covariance of the columns of Pk, different bins are uncorrelated
    Pgm (kbinnum,): galaxy x matter [Mpc^3], Pgm_err its gaussian error sqrt((Pgg Pmm + Pgm^2) / nmodes)
    Pgg (kbinnum,): galaxy x galaxy [Mpc^3], shot noise 1 / nbar not subtracted
    shapenoise: the shape noise subtracted from the P_22 [Mpc^3]
    '''
    lbox, kmatter = gal["lbox"], matter["kfield"]
    assert np.isclose(matter["lbox"], lbox) and np.isclose(matter["redshift"], gal["redshift"])
    nside = kmatter.shape[0]
    kfund, knyq = 2 * np.pi / lbox, np.pi * nside / lbox
    kminmaxlog = (np.log10(0.99 * kfund), np.log10(knyq / 2))

    sel = np.ones(len(gal["pos"]), dtype=bool) if mask is None else mask
    pos, g = gal["pos"][sel], gal["g"][sel]
    ngal = len(pos)

    # shape field: sum of the galaxy shapes per cell over the mean number of galaxies per cell
    grid = p2g(nside, lbox, pos, g)
    grid /= ngal / nside**3
    kshape = g2kg(grid)
    del grid
    shapenoise = shape_noise(g, lbox)
    k, Pk, Pk_cov, nmodes = kg2ps_shape(nside, lbox, kshape, kminmaxlog, kbinnum, kfielddens=kmatter, shapenoise=shapenoise)
    del kshape

    # galaxy field: number of galaxies per cell over the mean number per cell
    grid = p2g(nside, lbox, pos, np.ones((ngal, 1), dtype=np.float32))
    grid /= ngal / nside**3
    kgal = g2kg(grid)
    del grid
    _, Pgm, _ = kg2ps_cross(nside, lbox, kgal, kmatter, kminmaxlog, kbinnum)
    _, Pgg, _ = kg2ps_cross(nside, lbox, kgal, kgal, kminmaxlog, kbinnum)
    Pmm = Pk[:, 4]

    return dict(k=k, nmodes=nmodes, ngal=ngal, nbar=ngal / lbox**3, Pk=Pk, Pk_cov=Pk_cov, shapenoise=shapenoise,
                Pgm=Pgm, Pgm_err=np.sqrt((Pgg * Pmm + Pgm**2) / nmodes), Pgg=Pgg)


def measure_files(snapshot_path, matter_path, selections, kbinnum=20):
    '''
    measure() for several selections of the galaxies of one snapshot: selections maps a label to a function that takes the
    galaxies (from load_galaxies) and returns the mask, e.g. {"centrals": lambda gal: gal["is_central"]}. returns {label: spectra}
    '''
    gal = load_galaxies(snapshot_path)
    matter = load_matter(matter_path)
    return {label: measure(gal, matter, select(gal), kbinnum) for label, select in selections.items()}
