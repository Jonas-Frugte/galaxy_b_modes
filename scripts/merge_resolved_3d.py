import sys
import h5py
from b_modes_modules.filepaths import FilePaths

BOX_NAME = sys.argv[1] if len(sys.argv) > 1 else "L2p8_m9"
FIRST_LC = int(sys.argv[2]) if len(sys.argv) > 2 else 0
LAST_LC = int(sys.argv[3]) if len(sys.argv) > 3 else 7

for lc in range(FIRST_LC, LAST_LC + 1):
    fp = FilePaths(BOX_NAME=BOX_NAME, CAT_NAME=f"real_cat_{lc}")
    out_path = fp.DATA / "shells_resolved_merged.hdf5"
    if out_path.exists():
        print(f"{fp.CAT_NAME}: already merged, skipping")
        continue
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with h5py.File(fp.SHELLS_RESOLVED) as a, h5py.File(fp.DATA / "shells_resolved_3d.hdf5") as b, h5py.File(tmp_path, "w") as out:
        for src in (a, b):
            for name in src:
                src.copy(name, out)
    tmp_path.rename(out_path)
    print(f"{fp.CAT_NAME}: wrote {out_path}", flush=True)
