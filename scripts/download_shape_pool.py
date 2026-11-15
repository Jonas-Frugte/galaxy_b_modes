"""Run from your Mac. Downloads a pool of real stellar shape tensors from one
SOAP snapshot, for bootstrap-sampling mock intrinsic galaxy shapes (see
gen_3d_mock.py) instead of drawing from an assumed idealized shape model.

Snapshot 63 (z=0.75) is used -- close to the peak of the assumed source
redshift distribution (generate_mock_galaxies.gal_dens_z).

Particle counts are downloaded first (cheap, one scalar per halo) and used to
build the same n_star_particles > min_particles cut used everywhere else in
the pipeline; only shapes for galaxies passing that cut are then downloaded,
via a remote fancy-indexed read -- the shape tensor is the only thing actually
needed here, so nothing else about these halos is fetched or stored.

Usage: python3 scripts/download_shape_pool.py [box_name]
"""
import sys

import h5py
import hdfstream
import numpy as np

from b_modes_modules.filepaths import FilePaths
from b_modes_modules.lens_spec import LensSpec

SNAPSHOT = 63  # z=0.75, near the peak of the assumed source n(z)

BOX_NAME = sys.argv[1] if len(sys.argv) > 1 else "L2p8_m9"


def download_shape_pool(filepaths: FilePaths, min_particles: int):
    root_dir = hdfstream.open("cosma", "/")
    soap_dir = root_dir[f"FLAMINGO/{filepaths.BOX_NAME}/{filepaths.BOX_NAME}/SOAP-HBT"]
    snap_file = soap_dir[f"halo_properties_{SNAPSHOT:04d}.hdf5"]

    print(f"snapshot {SNAPSHOT}: downloading particle counts...")
    n_star = snap_file["BoundSubhalo/NumberOfStarParticles"][:]
    keep = np.where(n_star > min_particles)[0]
    print(f"  {len(keep):,} / {len(n_star):,} galaxies pass n_star_particles > {min_particles}")

    print(f"snapshot {SNAPSHOT}: downloading shapes for kept galaxies...")
    shapes = snap_file["BoundSubhalo/StellarInertiaTensor"][keep]

    out_path = filepaths.SHAPE_POOL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with h5py.File(tmp_path, "w") as out:
        out.create_dataset("stellar_inertia_tensor", data=shapes)
        out.attrs["snapshot"] = SNAPSHOT
        out.attrs["min_particles"] = min_particles
    tmp_path.rename(out_path)
    print(f"wrote {len(keep):,} shapes to {out_path}")


if __name__ == "__main__":
    download_shape_pool(FilePaths(BOX_NAME=BOX_NAME), LensSpec().min_particles)
