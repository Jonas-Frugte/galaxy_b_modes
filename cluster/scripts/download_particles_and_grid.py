"""Download galaxy shapes and the 1% downsampled FLAMINGO particles, and put the mass on a grid.

For each snapshot this writes, under DATA_ROOT / BOX_NAME (on /scratch on gemini):

    snapshots/snap_{NUM}.hdf5
        galaxy positions and stellar inertia tensors, see data_download_snapshots.py
    particles/snap_{NUM}/{type}.hdf5
        /position   (N, 3) float32, comoving Mpc
        /mass       (N,)   float32, 10^10 M_sun
    density_grids/nside{NSIDE}/snap_{NUM}.hdf5
        /mass       (NSIDE, NSIDE, NSIDE) float32, CIC mass per cell in 10^10 M_sun,
                    summed over the particle types in PART_TYPES

The particle files are kept, so the grid can be remade at another NSIDE without
downloading again. Every step skips files that already exist.

Usage:
    python download_particles_and_grid.py                  all 41 snapshots with 0 <= z <= 2
    python download_particles_and_grid.py L2p8_m9 78 74    only these snapshots
"""

import sys
import time

import h5py
import hdfstream
import numpy as np

from b_modes_modules.data_download_snapshots import SNAPSHOTS, download_snapshot
from b_modes_modules.filepaths import FilePaths
from b_modes_modules.lens_spec import LensSpec
from b_modes_modules.p2g import p2g

NSIDE = 512
CHUNK = 2**24  # particles per request / per p2g call (~400 MB of float64 coordinates)

# particle type -> name of its mass dataset. Neutrinos are left out: this is the cdm + baryon field.
PART_TYPES = {
    "DMParticles": "Masses",
    "GasParticles": "Masses",
    "StarsParticles": "Masses",
    "BHParticles": "DynamicalMasses",
}


def fetch(dset, start: int, stop: int, tries: int = 5) -> np.ndarray:
    """dset[start:stop], retried so one dropped connection doesn't lose a whole particle type"""
    for attempt in range(tries):
        try:
            return dset[start:stop]
        except Exception as error:
            if attempt == tries - 1:
                raise
            print(f"    request [{start}:{stop}] failed ({error}), retrying")
            time.sleep(30)


def download_particles(filepaths: FilePaths, snapshot: int):
    root_dir = hdfstream.open("cosma", "/")
    snap_file = root_dir[f"FLAMINGO/{filepaths.BOX_NAME}/{filepaths.BOX_NAME}/snapshots_downsampled/flamingo_{snapshot:04d}.hdf5"]
    out_dir = filepaths.PARTICLES / f"snap_{snapshot:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ptype, mass_name in PART_TYPES.items():
        out_path = out_dir / f"{ptype}.hdf5"
        if out_path.exists():
            print(f"  {ptype} already downloaded, skipping")
            continue

        coords = snap_file[f"{ptype}/Coordinates"]
        masses = snap_file[f"{ptype}/{mass_name}"]
        n = coords.shape[0]
        print(f"  {ptype}: downloading {n:,} particles")

        tmp_path = out_path.with_name(out_path.name + ".tmp")
        with h5py.File(tmp_path, "w") as out:
            # float32 resolves 2800 Mpc to 0.2 kpc, far below the grid cell, and halves the file size
            pos_out = out.create_dataset("position", shape=(n, 3), dtype=np.float32)
            mass_out = out.create_dataset("mass", shape=(n,), dtype=np.float32)
            for start in range(0, n, CHUNK):
                stop = min(start + CHUNK, n)
                pos_out[start:stop] = fetch(coords, start, stop)
                mass_out[start:stop] = fetch(masses, start, stop)
                print(f"    {stop:,} / {n:,}")

            out.attrs["snapshot"] = snapshot
            out.attrs["redshift"] = snap_file["Header"].attrs["Redshift"][0]
            out.attrs["box_size"] = snap_file["Header"].attrs["BoxSize"][0]
            out.attrs["downsample_fraction"] = snap_file["Header"].attrs["Downsample_fraction"]
        tmp_path.rename(out_path)


def make_grid(filepaths: FilePaths, snapshot: int):
    out_dir = filepaths.DENSITY_GRIDS / f"nside{NSIDE}"
    out_path = out_dir / f"snap_{snapshot:04d}.hdf5"
    if out_path.exists():
        print(f"  grid already done, skipping")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    # p2g returns a float32 grid per chunk, the chunks are added up in float64
    grid = np.zeros((NSIDE, NSIDE, NSIDE), dtype=np.float64)
    total_mass = 0.0
    for ptype in PART_TYPES:
        with h5py.File(filepaths.PARTICLES / f"snap_{snapshot:04d}" / f"{ptype}.hdf5", "r") as particles:
            lbox = float(particles.attrs["box_size"])
            redshift = float(particles.attrs["redshift"])
            n = particles["mass"].shape[0]
            for start in range(0, n, CHUNK):
                stop = min(start + CHUNK, n)
                mass = particles["mass"][start:stop]
                grid += p2g(NSIDE, lbox, particles["position"][start:stop], mass[:, None])[..., 0]
                total_mass += mass.sum(dtype=np.float64)
        print(f"  {ptype}: gridded {n:,} particles")

    print(f"  mass on grid / mass of particles - 1 = {grid.sum() / total_mass - 1:.1e}")

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with h5py.File(tmp_path, "w") as out:
        out.create_dataset("mass", data=grid.astype(np.float32))
        out.attrs["snapshot"] = snapshot
        out.attrs["redshift"] = redshift
        out.attrs["box_size"] = lbox
        out.attrs["nside"] = NSIDE
        out.attrs["scheme"] = "CIC"
        out.attrs["part_types"] = list(PART_TYPES)
        out.attrs["total_mass"] = total_mass
    tmp_path.rename(out_path)


if __name__ == "__main__":
    BOX_NAME = sys.argv[1] if len(sys.argv) > 1 else "L2p8_m9"
    snapshots = [int(arg) for arg in sys.argv[2:]] or SNAPSHOTS
    filepaths = FilePaths(BOX_NAME=BOX_NAME)
    for snapshot in snapshots:
        print(f"--- snapshot {snapshot} ---")
        download_snapshot(filepaths, snapshot, LensSpec().min_particles)
        download_particles(filepaths, snapshot)
        make_grid(filepaths, snapshot)
