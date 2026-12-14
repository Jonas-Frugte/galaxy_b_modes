from dataclasses import dataclass, field, replace
from typing import Literal
import numpy as np
import h5py
import healpy as hp


from b_modes_modules.cls_spec import ClSpec, Tracer, Mask
from b_modes_modules.calculate_gal_shape_pos import get_gal_shape_pos

@dataclass
class DataSet:
    zs: list[float] = field(default_factory=list) # ngal
    pos: list[list[float]] = field(default_factory=list) # ngal 3
    shape: list[list[float]] = field(default_factory=list) # ngal 2
    field_type: Literal["shape", "density"] = "shape"
    bin_num: int = -1
    mask: Mask = Mask() # include explicit mask. this is implicitely included in case of shape measurements but in case of density measurement we need to include explicit mask
    _pix_count: dict = field(default_factory=dict, repr=False, compare=False) # nside -> (pix, count) of all galaxies, see pix_count

    def convert_to_list(self):
        self.zs = list(self.zs)
        self.pos = list(self.pos)
        if self.field_type == "shape":
            self.shape = list(self.shape)

    def convert_to_array(self):
        if isinstance(self.zs, np.ndarray):
            return
        self.zs = np.concatenate(self.zs)
        self.pos = np.concatenate(self.pos, axis=0)
        if self.field_type == "shape":
            self.shape = np.concatenate(self.shape, axis=0)

    def pix_count(self, nside: int):
        """Pixel of every galaxy (unmasked) and the resulting count map, cached per
        nside so a dataset reused for many masks (e.g. jackknife) only does this once."""
        if nside not in self._pix_count:
            self.convert_to_array()
            pix = hp.vec2pix(nside, self.pos[:, 0], self.pos[:, 1], self.pos[:, 2])
            self._pix_count[nside] = pix, np.bincount(pix, minlength=hp.nside2npix(nside))
        return self._pix_count[nside]

def get_binned_zs(cls_spec: ClSpec, which: Literal[1, 2]) -> np.ndarray:
    """Redshifts (with scatter applied) of galaxies selected by tracer `which`'s bin(s)."""
    tracer = cls_spec.tracer_1 if which == 1 else cls_spec.tracer_2
    with h5py.File(tracer.filepaths.SHELLS_RESOLVED, "r") as f:
        zs = f["redshifts"][:]
    zs_w_err, z_bins = cls_spec.process_zs(zs)
    return zs_w_err[tracer.is_in_bins(zs_w_err, z_bins)]

def get_dataset(tracer: Tracer, cls_spec: ClSpec) -> tuple[DataSet, np.ndarray]:
    """One tracer's selected/binned data. Split out of get_datasets so a
    single tracer's dataset (and the NmtField built from it, see calc_cls.py)
    can be built once and reused across many pairings -- e.g. one observer's
    field combined with every other observer's, rather than rebuilt from
    scratch for each pair.

    Also returns the z-bin edges used (computed from this tracer's own
    redshifts -- each tracer may point at a different catalogue, so it bins
    on its own zs), since get_datasets records tracer_1's edges on the
    returned ClSpec."""

    # TODO: we should get lensed positions, not only lensed shapes

    if tracer.is_noise != None:
        assert tracer.lens_order == 0, "lensing of noise dataset not supported yet"
        assert tracer.IA == "real", "IA is already turned off for noise"
    
    if tracer.field_type == "density":
        assert tracer.lens_order == 0, "lensed positions not yet implemented"
        assert tracer.is_noise == None

    dataset = DataSet(field_type=tracer.field_type, bin_num=tracer.bin_num, mask=cls_spec.mask)
    src_path = tracer.filepaths.SHELLS_NOISE if tracer.is_noise != None else tracer.filepaths.SHELLS_RESOLVED

    with h5py.File(src_path, "r") as f:
        zs = f["redshifts"][:]
        pos_all = f["halo_coords"][:]
        if tracer.field_type == "shape" and tracer.lens_order == 0 and tracer.is_noise == None:
            shape_all = f[cls_spec.lens.shape_type][:] if tracer.IA == "real" else np.zeros((len(pos_all), 2))
        if tracer.field_type == "shape" and tracer.is_noise != None:
            shape_all = f[f"proj_tensors_{tracer.is_noise}"][:]

    zs_w_err, z_bins = cls_spec.process_zs(zs)

    if tracer.field_type == "shape" and tracer.lens_order > 0:
        suffix = "1o" if tracer.lens_order == 1 else "2o"
        with h5py.File(tracer.filepaths.LENSED_SHELLS, "r") as f:
            psi_ij = f[f"psi_ij_{suffix}"][:]
            delta_angle = f[f"delta_angle_{suffix}"][:]
        shape_all, pos_all = get_gal_shape_pos(psi_ij, delta_angle, tracer, cls_spec.lens)

    in_bin_mask = tracer.is_in_bins(zs_w_err, z_bins) & cls_spec.mask.in_mask(pos_all)

    dataset.zs.append(zs_w_err[in_bin_mask])
    dataset.pos.append(pos_all[in_bin_mask])

    if tracer.field_type == "shape":
        dataset.shape.append(shape_all[in_bin_mask])

    return dataset, z_bins

def get_datasets(cls_spec: ClSpec) -> tuple[DataSet, DataSet, ClSpec]:
    dataset1, z_bins = get_dataset(cls_spec.tracer_1, cls_spec)
    cls_spec = replace(cls_spec, z_bin_edges=tuple(z_bins))
    dataset2 = dataset1 if cls_spec.tracer_2 == cls_spec.tracer_1 else get_dataset(cls_spec.tracer_2, cls_spec)[0]
    return dataset1, dataset2, cls_spec