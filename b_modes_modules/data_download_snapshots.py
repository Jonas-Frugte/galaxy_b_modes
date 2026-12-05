import sys
import time

import h5py
import hdfstream
import numpy as np

from b_modes_modules.filepaths import FilePaths
from b_modes_modules.lens_spec import LensSpec

# every snapshot with 0 <= z <= 2: z = 0.0, 0.05, ..., 2.0 (snapshot i is at z = 0.05 * (78 - i))
SNAPSHOTS = list(range(78, 37, -1))

FIELDS = {
    "InputHalos/HaloCentre": "position",
    "BoundSubhalo/StellarInertiaTensor": "stellar_inertia_tensor",
    "BoundSubhalo/NumberOfStarParticles": "n_star_particles",
    "BoundSubhalo/StellarMass": "stellar_mass",
    "InputHalos/IsCentral": "is_central",
}


def retry(func, *args, give_up_after: float = 12 * 3600):
    """func(*args), retried with waits of 1, 2, 4, ... up to 30 minutes, so a COSMA outage of
    a few hours doesn't kill the job. Raises the last error once give_up_after seconds have passed."""
    start, wait = time.time(), 60
    while True:
        try:
            return func(*args)
        except Exception as error:
            if time.time() - start + wait > give_up_after:
                raise
            print(f"    {getattr(func, '__name__', 'request')} failed ({type(error).__name__}: {str(error)[:200]}), "
                  f"retrying in {wait // 60} min", flush=True)
            time.sleep(wait)
            wait = min(2 * wait, 1800)


def write_dataset(out, name, data, src):
    dset = out.create_dataset(name, data=data)
    for key, value in src.attrs.items():
        dset.attrs[key] = value


def download_snapshot(filepaths: FilePaths, snapshot: int, min_particles: int):
    out_path = filepaths.SNAPSHOTS / f"snap_{snapshot:04d}.hdf5"
    if out_path.exists():
        print(f"snapshot {snapshot} already done, skipping")
        return

    root_dir = hdfstream.open("cosma", "/")
    soap_file = root_dir[f"FLAMINGO/{filepaths.BOX_NAME}/{filepaths.BOX_NAME}/SOAP-HBT/halo_properties_{snapshot:04d}.hdf5"]

    n_star = soap_file["BoundSubhalo/NumberOfStarParticles"][:]
    rows = np.where(n_star > min_particles)[0]
    print(f"snapshot {snapshot}: {len(rows):,} / {len(n_star):,} galaxies with n_star_particles > {min_particles}")

    host_index = soap_file["SOAP/HostHaloIndex"][rows]
    host_rows = np.where(host_index == -1, rows, host_index)
    unique_host_rows, inverse = np.unique(host_rows, return_inverse=True)

    filepaths.SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with h5py.File(tmp_path, "w") as out:
        for path, name in FIELDS.items():
            write_dataset(out, name, soap_file[path][rows], soap_file[path])

        halo_mass = soap_file["SO/200_mean/TotalMass"]
        write_dataset(out, "host_halo_mass_200m", halo_mass[unique_host_rows][inverse], halo_mass)
        out.create_dataset("soap_index", data=rows)

        out.attrs["snapshot"] = snapshot
        out.attrs["redshift"] = soap_file["Cosmology"].attrs["Redshift"]
        out.attrs["box_size"] = soap_file["Header"].attrs["BoxSize"]
        out.attrs["min_particles"] = min_particles

    tmp_path.rename(out_path)
    print(f"snapshot {snapshot} done")


if __name__ == "__main__":
    BOX_NAME = sys.argv[1] if len(sys.argv) > 1 else "L2p8_m9"
    for snapshot in SNAPSHOTS:
        download_snapshot(FilePaths(BOX_NAME=BOX_NAME), snapshot, LensSpec().min_particles)
