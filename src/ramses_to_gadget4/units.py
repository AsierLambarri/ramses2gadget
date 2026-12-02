"""GADGET-4 unit system, cosmological conversions, and dataset attribute specs.

Unit conventions match GADGET-4's default parameter file and I/O implementation
(``documentation/05_parameterfile.md``, ``src/io/snap_io.cc``, ``src/io/io.cc``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Standard GADGET-4 CGS constants (src/data/constants.h & 05_parameterfile.md).
KPC_IN_CM: float = 3.085678e21
MPC_IN_CM: float = 3.085678e24
MSUN_IN_G: float = 1.989e33
UNIT_MASS_1E10_MSUN_IN_G: float = 1.989e43
KM_PER_S_IN_CM_PER_S: float = 1.0e5
HUBBLE_CGS: float = 3.2407789e-18  # 100 km/s/Mpc in s^-1

# VINTERGATAN Asplund (2009) total metallicity weights (feedback.f90):
#   Z = 2.09 * Z_O + 1.06 * Z_Fe
ASPLUND_O_COEFF: float = 2.09
ASPLUND_FE_COEFF: float = 1.06

_LENGTH_UNIT_CM = {
    "kpc": KPC_IN_CM,
    "Mpc": MPC_IN_CM,
}


@dataclass(frozen=True, slots=True)
class Gadget4Units:
    """Internal code unit system written to ``/Parameters`` and dataset attributes."""

    unit_length_in_cm: float = KPC_IN_CM
    unit_mass_in_g: float = UNIT_MASS_1E10_MSUN_IN_G
    unit_velocity_in_cm_per_s: float = KM_PER_S_IN_CM_PER_S
    length_unit_name: str = "kpc"

    @classmethod
    def from_length_unit(cls, length_unit: str = "kpc") -> Gadget4Units:
        """Create standard cosmological GADGET-4 units for ``kpc`` or ``Mpc``."""
        if length_unit not in _LENGTH_UNIT_CM:
            raise ValueError(
                f"length_unit must be one of {sorted(_LENGTH_UNIT_CM)}, got {length_unit!r}"
            )
        return cls(
            unit_length_in_cm=_LENGTH_UNIT_CM[length_unit],
            unit_mass_in_g=UNIT_MASS_1E10_MSUN_IN_G,
            unit_velocity_in_cm_per_s=KM_PER_S_IN_CM_PER_S,
            length_unit_name=length_unit,
        )

    @property
    def unit_time_in_s(self) -> float:
        """Internal time unit in seconds (``UnitLength_in_cm / UnitVelocity_in_cm_per_s``)."""
        return self.unit_length_in_cm / self.unit_velocity_in_cm_per_s

    @property
    def hubble_internal(self) -> float:
        """Hubble constant in GADGET-4 internal units (0.1 for kpc/h, 100.0 for Mpc/h)."""
        return HUBBLE_CGS * self.unit_time_in_s

    @property
    def mass_scale_from_msun(self) -> float:
        """Multiplier converting Msun to internal mass units (1e-10 for default 1e10 Msun)."""
        return MSUN_IN_G / self.unit_mass_in_g

    @property
    def velocity_scale_from_kms(self) -> float:
        """Multiplier converting km/s to internal velocity units (1.0 for default km/s)."""
        return KM_PER_S_IN_CM_PER_S / self.unit_velocity_in_cm_per_s

    def yt_comoving_length_unit(self, is_cosmo: bool) -> str:
        """yt unit string matching GADGET-4 ``Coordinates`` / ``BoxSize``."""
        if is_cosmo:
            return f"{self.length_unit_name}cm/h"
        return self.length_unit_name


@dataclass(frozen=True, slots=True)
class DatasetUnitSpec:
    """Per-dataset scaling attributes written by GADGET-4 ``IO_Def::write_dataset_attributes``."""

    a_scaling: float
    h_scaling: float
    length_scaling: float
    mass_scaling: float
    velocity_scaling: float
    to_cgs: float

    def as_hdf5_attrs(self, is_cosmo: bool) -> dict[str, float]:
        """Attribute dictionary matching ``src/io/io.cc:2076-2101``."""
        return {
            "a_scaling": float(self.a_scaling if is_cosmo else 0.0),
            "h_scaling": float(self.h_scaling if is_cosmo else 0.0),
            "length_scaling": float(self.length_scaling),
            "mass_scaling": float(self.mass_scaling),
            "velocity_scaling": float(self.velocity_scaling),
            "to_cgs": float(self.to_cgs),
        }


def gadget4_unit_specs(units: Gadget4Units) -> dict[str, DatasetUnitSpec]:
    """Return exact GADGET-4 dataset unit specs for N-body fields (``src/io/snap_io.cc``)."""
    return {
        "Coordinates": DatasetUnitSpec(
            a_scaling=1.0,
            h_scaling=-1.0,
            length_scaling=1.0,
            mass_scaling=0.0,
            velocity_scaling=0.0,
            to_cgs=units.unit_length_in_cm,
        ),
        "Velocities": DatasetUnitSpec(
            a_scaling=0.5,
            h_scaling=0.0,
            length_scaling=0.0,
            mass_scaling=0.0,
            velocity_scaling=1.0,
            to_cgs=units.unit_velocity_in_cm_per_s,
        ),
        "Masses": DatasetUnitSpec(
            a_scaling=0.0,
            h_scaling=-1.0,
            length_scaling=0.0,
            mass_scaling=1.0,
            velocity_scaling=0.0,
            to_cgs=units.unit_mass_in_g,
        ),
        "InitialMass": DatasetUnitSpec(
            a_scaling=0.0,
            h_scaling=-1.0,
            length_scaling=0.0,
            mass_scaling=1.0,
            velocity_scaling=0.0,
            to_cgs=units.unit_mass_in_g,
        ),
        "GFM_InitialMass": DatasetUnitSpec(
            a_scaling=0.0,
            h_scaling=-1.0,
            length_scaling=0.0,
            mass_scaling=1.0,
            velocity_scaling=0.0,
            to_cgs=units.unit_mass_in_g,
        ),
        "Potential": DatasetUnitSpec(
            a_scaling=-1.0,
            h_scaling=0.0,
            length_scaling=0.0,
            mass_scaling=0.0,
            velocity_scaling=2.0,
            to_cgs=units.unit_velocity_in_cm_per_s**2,
        ),
    }


def wrap_periodic_coordinates(
    coords: np.ndarray,
    box_size: float,
    out_dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Wrap coordinates into ``[0, box_size)`` and preserve strict bounds after dtype casting."""
    dtype = np.dtype(out_dtype)
    arr = np.asarray(coords, dtype=np.float64)
    if box_size > 0.0:
        arr = np.mod(arr, box_size)
        arr[arr >= box_size] = 0.0
    out = arr.astype(dtype, copy=False)
    if box_size > 0.0:
        # float32 rounding can push box_size - eps up to float32(box_size); map back to 0.
        box_cast = dtype.type(box_size)
        out[out >= box_cast] = dtype.type(0.0)
        out[out < 0.0] = dtype.type(0.0)
    return out


def convert_velocities_to_gadget4(
    vel_kms: np.ndarray,
    *,
    a: float,
    is_cosmo: bool,
    units: Gadget4Units,
    out_dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Convert physical peculiar velocities [km/s] to GADGET-4 internal velocities.

    For cosmological runs (``ComovingIntegrationOn=1``), GADGET-4 stores
    ``u = v_pec / sqrt(a)`` so ``v_pec = u * sqrt(a)`` (``snap_io.h:228``).
    """
    arr = np.asarray(vel_kms, dtype=np.float64) * units.velocity_scale_from_kms
    if is_cosmo:
        arr = arr / np.sqrt(a)
    return arr.astype(np.dtype(out_dtype), copy=False)


def convert_masses_to_gadget4(
    mass_msun: np.ndarray,
    *,
    h: float,
    is_cosmo: bool,
    units: Gadget4Units,
    out_dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Convert physical masses [Msun] to GADGET-4 internal mass units [1e10 Msun/h]."""
    factor = (h if is_cosmo else 1.0) * units.mass_scale_from_msun
    arr = np.asarray(mass_msun, dtype=np.float64) * factor
    return arr.astype(np.dtype(out_dtype), copy=False)


def convert_potential_to_gadget4(
    phi_phys_kms2: np.ndarray,
    *,
    a: float,
    is_cosmo: bool,
    units: Gadget4Units,
    out_dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Convert physical gravitational potential [(km/s)^2] to GADGET-4 comoving potential.

    GADGET-4 stores ``Phi_G4 = a * Phi_phys`` in internal velocity^2 units
    (``snap_io.cc:161-163``: ``a_scaling = -1``, ``h_scaling = 0``, ``velocity_scaling = 2``).
    """
    scale = (a if is_cosmo else 1.0) * (units.velocity_scale_from_kms**2)
    arr = np.asarray(phi_phys_kms2, dtype=np.float64) * scale
    return arr.astype(np.dtype(out_dtype), copy=False)


def birth_time_to_scale_factor(
    t_birth_s: np.ndarray,
    *,
    a_snap: float,
    cosmology,
    a_min: float = 1e-4,
    n_grid: int = 16_384,
) -> np.ndarray:
    """Invert cosmic time ``t(a)`` to formation scale factor ``a_form in (0, a_snap]``.

    Uses a dense logarithmic scale-factor grid over ``cosmology.t_from_a(a)``
    so millions of star particles convert in milliseconds without per-particle
    root-finding.
    """
    t_arr = np.asarray(t_birth_s, dtype=np.float64)
    if t_arr.size == 0:
        return np.empty(0, dtype=np.float64)

    a_low = min(a_min, 0.5 * a_snap)
    a_grid = np.geomspace(a_low, a_snap, n_grid)
    t_grid = np.asarray(cosmology.t_from_a(a_grid).to("s").value, dtype=np.float64)

    # Ensure strictly increasing interpolation table.
    if not np.all(np.diff(t_grid) > 0):
        order = np.argsort(t_grid)
        t_grid = t_grid[order]
        a_grid = a_grid[order]

    a_form = np.interp(t_arr, t_grid, a_grid, left=a_grid[0], right=a_snap)
    return np.clip(a_form, a_low, a_snap)


def compute_total_metallicity(iron: np.ndarray, oxygen: np.ndarray) -> np.ndarray:
    """Compute linear total metal mass fraction ``Z`` from Fe and O (Asplund 2009)."""
    z_tot = ASPLUND_O_COEFF * np.asarray(oxygen, dtype=np.float64) + ASPLUND_FE_COEFF * np.asarray(
        iron, dtype=np.float64
    )
    return np.maximum(z_tot, 0.0)
