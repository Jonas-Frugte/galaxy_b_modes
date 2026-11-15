from dataclasses import dataclass
from astropy.cosmology import FlatLambdaCDM, z_at_value
import astropy.units as u

@dataclass(frozen=True)
class CosmologySpec:
    # FLAMINGO fiducial cosmology (Schaye et al. 2023; Herle et al. 2026, Table 1):
    # Omega_m = 0.306 including one massive neutrino of 0.06 eV
    omega_c: float = 0.2560
    omega_b: float = 0.0486
    h0: float = 68.1
    sigma8: float = 0.807
    As: float = 2.099e-9
    ns: float = 0.967
    c: float = 299792.458 # km / s
    mnu: float = 0.06

    @property
    def omega_nu(self) -> float:
        return self.mnu / (93.14 * (self.h0 / 100)**2)

    @property
    def omega_m(self) -> float:
        return self.omega_c + self.omega_b + self.omega_nu

    @property
    def astropy_cosmo(self) -> FlatLambdaCDM:
        return FlatLambdaCDM(H0=self.h0, Om0=self.omega_m)

    def z_at_chi(self, chi):
        return z_at_value(self.astropy_cosmo.comoving_distance, chi * u.Mpc).value
