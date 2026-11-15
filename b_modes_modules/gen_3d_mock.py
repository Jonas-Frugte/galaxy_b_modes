import h5py
import numpy as np

from b_modes_modules.filepaths import FilePaths

def sample_dist(N: int, filepaths: FilePaths = FilePaths()) -> np.ndarray:
    """N real stellar shape tensors, bootstrap-sampled with replacement from
    filepaths.SHAPE_POOL (see scripts/download_shape_pool.py), packed as the 6
    independent symmetric components in the order project_tensors expects."""
    with h5py.File(filepaths.SHAPE_POOL, "r") as f:
        pool = f["stellar_inertia_tensor"][:]
    idx = np.random.default_rng().integers(len(pool), size=N)
    return pool[idx].astype(np.float16)
