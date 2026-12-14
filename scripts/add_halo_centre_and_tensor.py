"""For each observer's shells_resolved.hdf5, streams only the needed rows of
SOAP's HaloCentre (3D comoving position, most bound particle) and
StellarInertiaTensor (3D, packed xx, yy, zz, xy, xz, yz) off COSMA and writes
them to shells_resolved_3d.hdf5 next to it (same row order).

Snapshot reads are shared across observers and cached per snapshot, so an
interrupted run resumes where it stopped.

Usage: python add_halo_centre_and_tensor.py [box_name] [first_lc] [last_lc] [snapshot ...]
  last_lc is inclusive; optional trailing snapshots restrict the download (for tests).
"""
import sys

import h5py
import hdfstream
import numpy as np

from b_modes_modules.filepaths import FilePaths

BOX_NAME = sys.argv[1] if len(sys.argv) > 1 else "L2p8_m9"
FIRST_LC = int(sys.argv[2]) if len(sys.argv) > 2 else 0
LAST_LC = int(sys.argv[3]) if len(sys.argv) > 3 else 7
ONLY_SNAPSHOTS = [int(s) for s in sys.argv[4:]]

paths = [FilePaths(BOX_NAME=BOX_NAME, CAT_NAME=f"real_cat_{lc}") for lc in range(FIRST_LC, LAST_LC + 1)]
cache_dir = paths[0].DATA.parent / "halo_3d_cache"
cache_dir.mkdir(exist_ok=True)

soap_dir = hdfstream.open("cosma", "/")[f"FLAMINGO/{BOX_NAME}/{BOX_NAME}/SOAP-HBT"]
soap_files = [soap_dir[f"halo_properties_{i:04d}.hdf5"] for i in range(paths[0].NSHELLS_LIGHTCONE)]
z_snap = np.array([float(np.atleast_1d(s["Cosmology"].attrs["Redshift"])[0]) for s in soap_files])

data = []
for fp in paths:
    with h5py.File(fp.SHELLS_RESOLVED, "r") as f:
        z, rows, track_id = f["redshifts"][:], f["SOAP_indexes"][:], f["track_id"][:]
    prefix_min = np.minimum.accumulate(z)
    suffix_max = np.maximum.accumulate(z[::-1])[::-1]
    edges = np.r_[0, np.where(prefix_min[:-1] > suffix_max[1:])[0] + 1, len(z)]
    snaps = np.empty(len(z), dtype=np.int16)
    for start, end in zip(edges[:-1], edges[1:]):
        snaps[start:end] = np.argmin(np.abs(z_snap - np.median(z[start:end])))
    data.append((rows, track_id, snaps))
    print(f"{fp.CAT_NAME}: {len(z):,} galaxies, {len(edges) - 1} shells")

rng = np.random.default_rng(0)
for snap in np.unique(np.concatenate([snaps for _, _, snaps in data])):
    if ONLY_SNAPSHOTS and snap not in ONLY_SNAPSHOTS:
        continue
    cache_path = cache_dir / f"snapshot_{snap:04d}.npz"
    if cache_path.exists():
        continue
    uniq = np.unique(np.concatenate([rows[snaps == snap] for rows, _, snaps in data]))
    src = soap_files[snap]

    check = rng.choice(len(uniq), size=min(500, len(uniq)), replace=False)
    check.sort()
    soap_ids = src["InputHalos/HBTplus/TrackId"][uniq[check]]
    for (rows, track_id, snaps), fp in zip(data, paths):
        sel = np.flatnonzero((snaps == snap) & np.isin(rows, uniq[check]))
        if not np.array_equal(soap_ids[np.searchsorted(uniq[check], rows[sel])], track_id[sel]):
            raise ValueError(f"{fp.CAT_NAME}: TrackIds don't match SOAP snapshot {snap}")

    centre = src["InputHalos/HaloCentre"][uniq]
    tensor = src["BoundSubhalo/StellarInertiaTensor"][uniq]
    np.savez(cache_path.with_suffix(".tmp.npz"), rows=uniq, centre=centre, tensor=tensor)
    cache_path.with_suffix(".tmp.npz").rename(cache_path)
    print(f"snapshot {snap} (z={z_snap[snap]:.3f}): {len(uniq):,} rows downloaded", flush=True)

if ONLY_SNAPSHOTS:
    sys.exit()

for fp, (rows, _, snaps) in zip(paths, data):
    centre = np.empty((len(rows), 3))
    tensor = np.empty((len(rows), 6), dtype=np.float32)
    for snap in np.unique(snaps):
        mask = snaps == snap
        cache = np.load(cache_dir / f"snapshot_{snap:04d}.npz")
        idx = np.searchsorted(cache["rows"], rows[mask])
        centre[mask] = cache["centre"][idx]
        tensor[mask] = cache["tensor"][idx]
    out_path = fp.DATA / "shells_resolved_3d.hdf5"
    with h5py.File(out_path, "w") as f:
        f.create_dataset("halo_centre", data=centre)
        f.create_dataset("inertia_tensor_3d", data=tensor)
    print(f"{fp.CAT_NAME}: wrote {out_path}")
