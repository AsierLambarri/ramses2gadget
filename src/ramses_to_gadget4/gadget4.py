"""GADGET-4 HDF5 (``SnapFormat = 3``) metadata/dataset writer and verifier.

Matches GADGET-4's C++ I/O implementation verbatim:
- ``/Header``: ``src/io/snap_io.cc:897-920`` (+ Gadget-2/3 compatibility attrs)
- ``/Parameters``: ``src/data/allvars.cc:58-136`` & ``src/io/io.cc:2110-2127``
- ``/Config``: ``buildsystem/config.py:85-113``
- Dataset unit attrs: ``src/io/io.cc:2076-2101`` & ``src/io/snap_io.cc:65-164``
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ramses_to_gadget4.ids import ResolvedIDs
from ramses_to_gadget4.ramses import CosmologySnapshot, DMResolutionSplit, RamsesOutputMetadata
from ramses_to_gadget4.units import DatasetUnitSpec, Gadget4Units

NTYPES: int = 6
GYR_IN_S: float = 3.15576e16
CONVERTER_VERSION: str = "0.1.0"


@dataclass(frozen=True, slots=True)
class SchemaConvention:
    """Output naming and header/config convention for GADGET-4 vs. AREPO-GFM schemas."""

    name: str
    default_length_unit: str
    is_arepo_gfm: bool
    star_formation_time_name: str
    metallicity_name: str
    initial_mass_name: str


SCHEMAS: dict[str, SchemaConvention] = {
    "gadget4": SchemaConvention(
        name="gadget4",
        default_length_unit="kpc",
        is_arepo_gfm=False,
        star_formation_time_name="StellarFormationTime",
        metallicity_name="Metallicity",
        initial_mass_name="InitialMass",
    ),
    "tng": SchemaConvention(
        name="tng",
        default_length_unit="kpc",
        is_arepo_gfm=True,
        star_formation_time_name="GFM_StellarFormationTime",
        metallicity_name="GFM_Metallicity",
        initial_mass_name="GFM_InitialMass",
    ),
    "auriga": SchemaConvention(
        name="auriga",
        default_length_unit="Mpc",
        is_arepo_gfm=True,
        star_formation_time_name="GFM_StellarFormationTime",
        metallicity_name="GFM_Metallicity",
        initial_mass_name="GFM_InitialMass",
    ),
}


def get_schema_convention(schema: str = "gadget4") -> SchemaConvention:
    """Return validated output schema convention (``gadget4``, ``tng``, or ``auriga``)."""
    if schema not in SCHEMAS:
        raise ValueError(f"Unknown output schema {schema!r}; expected one of {sorted(SCHEMAS)}.")
    return SCHEMAS[schema]

_REQUIRED_UNIT_ATTRS: tuple[str, ...] = (
    "a_scaling",
    "h_scaling",
    "length_scaling",
    "mass_scaling",
    "velocity_scaling",
    "to_cgs",
)


def write_dataset(
    group: h5py.Group,
    name: str,
    data: np.ndarray,
    *,
    unit_spec: DatasetUnitSpec | None = None,
    is_cosmo: bool = True,
    compression: str = "none",
    compression_level: int = 4,
) -> h5py.Dataset:
    """Write one HDF5 particle dataset and optional GADGET-4 scaling attributes."""
    arr = np.asarray(data)
    kwargs: dict[str, Any] = {}
    if compression == "gzip" and arr.size > 0:
        kwargs["compression"] = "gzip"
        kwargs["compression_opts"] = int(compression_level)
        kwargs["shuffle"] = True
    elif compression not in ("none", "gzip"):
        raise ValueError(f"compression must be 'none' or 'gzip', got {compression!r}")

    dset = group.create_dataset(name, data=arr, **kwargs)
    if unit_spec is not None:
        for attr_name, val in unit_spec.as_hdf5_attrs(is_cosmo).items():
            dset.attrs[attr_name] = np.float64(val)
    return dset


def write_header(
    hf: h5py.File,
    *,
    numpart: list[int] | np.ndarray,
    mass_table: list[float] | np.ndarray,
    cosmo: CosmologySnapshot,
    box_size: float,
    units: Gadget4Units,
    double_precision: bool = False,
    num_files: int = 1,
    git_commit: str = "",
    git_date: str = "",
    include_unit_attrs: bool = False,
) -> h5py.Group:
    """Write ``/Header`` matching GADGET-4 ``snap_io::write_header_fields``."""
    npart_u64 = np.asarray(numpart, dtype=np.uint64)
    mtab_f64 = np.asarray(mass_table, dtype=np.float64)
    if npart_u64.shape != (NTYPES,) or mtab_f64.shape != (NTYPES,):
        raise ValueError(f"numpart and mass_table must have shape ({NTYPES},)")

    time_val = (
        cosmo.a
        if cosmo.is_cosmo
        else (cosmo.time_gyr * GYR_IN_S / units.unit_time_in_s)
    )
    has_stars = int(npart_u64[4] > 0)

    h = hf.create_group("Header")

    # Native GADGET-4 attributes (src/io/snap_io.cc:902-911).
    h.attrs["NumPart_ThisFile"] = npart_u64
    h.attrs["NumPart_Total"] = npart_u64
    h.attrs["MassTable"] = mtab_f64
    h.attrs["Time"] = np.float64(time_val)
    h.attrs["Redshift"] = np.float64(cosmo.redshift if cosmo.is_cosmo else 0.0)
    h.attrs["BoxSize"] = np.float64(box_size)
    h.attrs["NumFilesPerSnapshot"] = np.int32(num_files)
    h.attrs["Git_commit"] = git_commit or f"ramses_to_gadget4-{CONVERTER_VERSION}"
    h.attrs["Git_date"] = git_date or "unknown"

    # Legacy Gadget-2/3 / yt / pynbody compatibility attributes (safely ignored
    # by GADGET-4's named-attribute reader in snap_io::read_header_fields).
    h.attrs["NumPart_Total_HighWord"] = np.zeros(NTYPES, dtype=np.uint32)
    h.attrs["Omega0"] = np.float64(cosmo.omega_m)
    h.attrs["OmegaLambda"] = np.float64(cosmo.omega_l)
    h.attrs["OmegaBaryon"] = np.float64(cosmo.omega_b)
    h.attrs["HubbleParam"] = np.float64(cosmo.h)
    h.attrs["Flag_Sfr"] = np.int32(has_stars)
    h.attrs["Flag_Cooling"] = np.int32(has_stars)
    h.attrs["Flag_StellarAge"] = np.int32(has_stars)
    h.attrs["Flag_Metals"] = np.int32(has_stars)
    h.attrs["Flag_Feedback"] = np.int32(has_stars)
    h.attrs["Flag_DoublePrecision"] = np.int32(1 if double_precision else 0)
    if include_unit_attrs:
        # AREPO / TNG / Auriga snapshots also expose base units directly on /Header.
        h.attrs["UnitLength_in_cm"] = np.float64(units.unit_length_in_cm)
        h.attrs["UnitMass_in_g"] = np.float64(units.unit_mass_in_g)
        h.attrs["UnitVelocity_in_cm_per_s"] = np.float64(units.unit_velocity_in_cm_per_s)

    return h


def write_parameters(
    hf: h5py.File,
    *,
    cosmo: CosmologySnapshot,
    box_size: float,
    units: Gadget4Units,
    snapshot_file_base: str = "snapshot",
    num_files: int = 1,
) -> h5py.Group:
    """Write ``/Parameters`` matching GADGET-4 ``allvars.cc:58-136``."""
    p = hf.create_group("Parameters")
    p.attrs["ComovingIntegrationOn"] = np.int32(1 if cosmo.is_cosmo else 0)
    p.attrs["Omega0"] = np.float64(cosmo.omega_m)
    p.attrs["OmegaBaryon"] = np.float64(cosmo.omega_b)
    p.attrs["OmegaLambda"] = np.float64(cosmo.omega_l)
    p.attrs["Hubble"] = np.float64(units.hubble_internal)
    p.attrs["HubbleParam"] = np.float64(cosmo.h)
    p.attrs["BoxSize"] = np.float64(box_size)
    p.attrs["UnitLength_in_cm"] = np.float64(units.unit_length_in_cm)
    p.attrs["UnitMass_in_g"] = np.float64(units.unit_mass_in_g)
    p.attrs["UnitVelocity_in_cm_per_s"] = np.float64(units.unit_velocity_in_cm_per_s)
    p.attrs["GravityConstantInternal"] = np.float64(0.0)
    p.attrs["SnapFormat"] = np.int32(3)
    p.attrs["ICFormat"] = np.int32(3)
    p.attrs["NumFilesPerSnapshot"] = np.int32(num_files)
    p.attrs["SnapshotFileBase"] = str(snapshot_file_base)
    p.attrs["TimeMax"] = np.float64(max(1.0, cosmo.a) if cosmo.is_cosmo else 1.0)
    return p


def write_config(
    hf: h5py.File,
    *,
    has_stars: bool,
    has_potential: bool,
    double_precision: bool,
    is_periodic: bool = True,
    is_arepo: bool = False,
) -> h5py.Group:
    """Write ``/Config`` matching GADGET-4 ``buildsystem/config.py:85-113``.

    Boolean options are stored as 1-byte empty C strings (``S1`` ``b""``) and
    valued options as ``float64``, matching GADGET-4's auto-generated
    ``write_compile_time_options_in_hdf5``.
    """
    flag = np.bytes_(b"")
    c = hf.create_group("Config")
    c.attrs["NTYPES"] = np.float64(NTYPES)
    c.attrs["SELFGRAVITY"] = flag
    c.attrs["IDS_64BIT"] = flag
    c.attrs["POSITIONS_IN_64BIT"] = flag
    c.attrs["FOF_PRIMARY_LINK_TYPES"] = np.float64(2.0)  # 1 << 1 (PartType1)
    if is_periodic:
        c.attrs["PERIODIC"] = flag
    if is_arepo:
        # Marks AREPO / TNG / Auriga SnapFormat=3 files (also used by yt ArepoHDF5Dataset).
        c.attrs["VORONOI"] = flag
    if has_stars:
        # Do not set STARFORMATION without COOLING (GADGET-4 constants.h:197 rejects it);
        # PartType4 stars are linked into FOF/Subfind via FOF_SECONDARY_LINK_TYPES=16.
        c.attrs["FOF_SECONDARY_LINK_TYPES"] = np.float64(16.0)  # 1 << 4 (PartType4)
    if has_potential:
        c.attrs["OUTPUT_POTENTIAL"] = flag
    if double_precision:
        c.attrs["OUTPUT_IN_DOUBLEPRECISION"] = flag
    return c


def write_conversion_metadata(
    hf: h5py.File,
    *,
    meta: RamsesOutputMetadata,
    cosmo: CosmologySnapshot,
    resolved_ids: ResolvedIDs,
    dm_split: DMResolutionSplit,
    classification_source: str,
    highres_dm_only: bool = False,
    omitted_lowres_dm: int = 0,
    schema: str = "gadget4",
) -> h5py.Group:
    """Write provenance metadata under ``/ConversionMetadata``."""
    g = hf.create_group("ConversionMetadata")
    g.attrs["ConverterPackage"] = "ramses_to_gadget4"
    g.attrs["ConverterVersion"] = CONVERTER_VERSION
    g.attrs["OutputSchema"] = schema
    g.attrs["SourceCode"] = "RAMSES"
    g.attrs["SourcePath"] = str(meta.info_file)
    g.attrs["RamsesTime_Gyr"] = np.float64(cosmo.time_gyr)
    g.attrs["RamsesConformalTime"] = np.float64(cosmo.conformal_time)
    g.attrs["HasPartDescriptor"] = np.int32(1 if meta.has_part_descriptor else 0)
    g.attrs["HasBirthFiles"] = np.int32(1 if meta.has_birth_files else 0)
    g.attrs["ClassificationSource"] = classification_source
    g.attrs["HighResDMOnly"] = np.int32(1 if highres_dm_only else 0)
    g.attrs["OmittedLowResDMCount"] = np.uint64(omitted_lowres_dm)
    g.attrs["ParticleIDOffset_DM"] = np.uint64(resolved_ids.dm_offset)
    g.attrs["ParticleIDOffset_Stars"] = np.uint64(resolved_ids.star_offset)
    if meta.compilation_info:
        for k, v in meta.compilation_info.items():
            attr_key = "Ramses_" + k.replace(" ", "_")
            g.attrs[attr_key] = str(v)
    written_levels = (
        [lvl for lvl in dm_split.levels if lvl.part_type != 2]
        if highres_dm_only
        else list(dm_split.levels)
    )
    if written_levels:
        g.attrs["DMMassLevels_Msun"] = np.array(
            [lvl.mass_msun for lvl in written_levels], dtype=np.float64
        )
        g.attrs["DMCountsPerLevel"] = np.array(
            [lvl.count for lvl in written_levels], dtype=np.uint64
        )
        g.attrs["DMPartTypePerLevel"] = np.array(
            [lvl.part_type for lvl in written_levels], dtype=np.int32
        )
    return g


def _max_coordinate_multiplicity(coords: np.ndarray) -> tuple[int, int]:
    """Return ``(max_multiplicity, n_duplicate_particles)`` for an ``(N, 3)`` array."""
    n = int(coords.shape[0])
    if n <= 1:
        return (n, 0)
    # Adding 0.0 normalizes -0.0 to +0.0 so bitwise void comparisons match arithmetic equality.
    contiguous = np.ascontiguousarray(coords + 0.0)
    row_view = contiguous.view(np.dtype((np.void, contiguous.dtype.itemsize * 3))).ravel()
    ordered = np.sort(row_view)
    same = ordered[1:] == ordered[:-1]
    n_dup_particles = int(np.count_nonzero(same))
    if n_dup_particles == 0:
        return (1, 0)
    change = np.flatnonzero(~same) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    max_mult = int((ends - starts).max())
    return (max_mult, n_dup_particles)


def verify_gadget4_snapshot(
    path: str | Path,
    *,
    expected_numpart: list[int] | np.ndarray | None = None,
    max_coord_multiplicity: int = 1,
) -> dict[str, Any]:
    """Validate structural, unit, dtype, and physical invariants of a GADGET-4 HDF5 file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {file_path}")

    summary: dict[str, Any] = {"path": str(file_path), "part_types": {}}

    with h5py.File(file_path, "r") as hf:
        for required_group in ("Header", "Parameters", "Config"):
            if required_group not in hf:
                raise AssertionError(f"Missing required GADGET-4 group '/{required_group}'")
        if "Units" in hf:
            raise AssertionError("Non-standard '/Units' group must not be present in GADGET-4 file")

        h_attrs = hf["Header"].attrs
        p_attrs = hf["Parameters"].attrs

        n_this = np.asarray(h_attrs["NumPart_ThisFile"])
        n_tot = np.asarray(h_attrs["NumPart_Total"])
        mass_table = np.asarray(h_attrs["MassTable"], dtype=np.float64)
        if n_this.dtype != np.uint64 or n_tot.dtype != np.uint64:
            raise AssertionError(
                f"NumPart_ThisFile/Total must be uint64, got {n_this.dtype}/{n_tot.dtype}"
            )
        if n_this.shape != (NTYPES,) or n_tot.shape != (NTYPES,):
            raise AssertionError(f"NumPart arrays must have shape ({NTYPES},)")
        if not np.array_equal(n_this, n_tot):
            raise AssertionError("Single-file snapshot must have NumPart_ThisFile == NumPart_Total")
        if expected_numpart is not None and not np.array_equal(
            n_tot, np.asarray(expected_numpart, dtype=np.uint64)
        ):
            raise AssertionError(
                f"Header NumPart_Total {n_tot.tolist()} != expected {list(expected_numpart)}"
            )

        is_cosmo = int(p_attrs["ComovingIntegrationOn"]) == 1
        time_val = float(h_attrs["Time"])
        redshift = float(h_attrs["Redshift"])
        box_size = float(h_attrs["BoxSize"])

        if is_cosmo:
            # Allow slight RAMSES final-timestep overshoot past a=1.0 (e.g. a=1.00002 at z~0).
            if not (0.0 < time_val <= 1.01):
                raise AssertionError(f"Cosmological Header/Time (a) out of range: {time_val}")
            expected_z = 1.0 / time_val - 1.0
            if abs(redshift - expected_z) > 1e-5 * max(1.0, abs(expected_z)):
                raise AssertionError(
                    f"Header/Redshift ({redshift}) inconsistent with 1/Time - 1 ({expected_z})"
                )

        for key in (
            "UnitLength_in_cm",
            "UnitMass_in_g",
            "UnitVelocity_in_cm_per_s",
            "HubbleParam",
            "Omega0",
            "OmegaLambda",
        ):
            if key not in p_attrs:
                raise AssertionError(f"Missing '/Parameters' attribute {key!r}")

        all_ids: list[np.ndarray] = []
        all_coords: list[np.ndarray] = []

        for ptype in range(NTYPES):
            gname = f"PartType{ptype}"
            count = int(n_this[ptype])
            if count == 0:
                if gname in hf:
                    raise AssertionError(f"Empty group '/{gname}' should not exist when NumPart=0")
                continue

            if gname not in hf:
                raise AssertionError(f"Missing group '/{gname}' for NumPart[{ptype}]={count}")
            grp = hf[gname]

            coords = grp["Coordinates"][:]
            vels = grp["Velocities"][:]
            pids = grp["ParticleIDs"][:]

            if coords.shape != (count, 3):
                raise AssertionError(f"{gname}/Coordinates shape {coords.shape} != ({count}, 3)")
            if vels.shape != (count, 3):
                raise AssertionError(f"{gname}/Velocities shape {vels.shape} != ({count}, 3)")
            if pids.shape != (count,) or pids.dtype != np.uint64:
                raise AssertionError(
                    f"{gname}/ParticleIDs must have shape ({count},) and dtype uint64, "
                    f"got {pids.shape}, {pids.dtype}"
                )
            if not (np.all(np.isfinite(coords)) and np.all(np.isfinite(vels))):
                raise AssertionError(f"Non-finite Coordinates or Velocities in {gname}")
            if box_size > 0.0 and (float(coords.min()) < 0.0 or float(coords.max()) >= box_size):
                raise AssertionError(
                    f"{gname}/Coordinates outside [0, BoxSize={box_size}): "
                    f"[{float(coords.min())}, {float(coords.max())}]"
                )

            for dname in ("Coordinates", "Velocities"):
                for attr in _REQUIRED_UNIT_ATTRS:
                    if attr not in grp[dname].attrs:
                        raise AssertionError(f"Missing unit attr {attr!r} on {gname}/{dname}")

            # GADGET-4 MassTable vs. Masses mutual exclusion (io.cc:1944).
            if mass_table[ptype] > 0.0:
                if "Masses" in grp:
                    raise AssertionError(
                        f"{gname}/Masses must not exist when MassTable[{ptype}] > 0"
                    )
            else:
                if "Masses" not in grp:
                    raise AssertionError(
                        f"{gname}/Masses is required when MassTable[{ptype}] == 0"
                    )
                masses = grp["Masses"][:]
                if masses.shape != (count,):
                    raise AssertionError(f"{gname}/Masses shape {masses.shape} != ({count},)")
                if not np.all(np.isfinite(masses)) or np.any(masses <= 0.0):
                    raise AssertionError(f"{gname}/Masses has non-finite or non-positive values")
                for attr in _REQUIRED_UNIT_ATTRS:
                    if attr not in grp["Masses"].attrs:
                        raise AssertionError(f"Missing unit attr {attr!r} on {gname}/Masses")

            ptype_info: dict[str, Any] = {
                "count": count,
                "datasets": sorted(grp.keys()),
                "id_min": int(pids.min()),
                "id_max": int(pids.max()),
            }

            if "Potential" in grp:
                pot = grp["Potential"][:]
                if pot.shape != (count,) or not np.all(np.isfinite(pot)):
                    raise AssertionError(f"{gname}/Potential has bad shape or non-finite values")
                for attr in _REQUIRED_UNIT_ATTRS:
                    if attr not in grp["Potential"].attrs:
                        raise AssertionError(f"Missing unit attr {attr!r} on {gname}/Potential")
                ptype_info["potential_min"] = float(pot.min())
                ptype_info["potential_median"] = float(np.median(pot))
                ptype_info["potential_max"] = float(pot.max())

            if ptype == 4:
                for sft_name in ("StellarFormationTime", "GFM_StellarFormationTime"):
                    if sft_name in grp:
                        sft = grp[sft_name][:]
                        if sft.shape != (count,) or not np.all(np.isfinite(sft)):
                            raise AssertionError(f"PartType4/{sft_name} invalid")
                        if is_cosmo and (
                            float(sft.min()) <= 0.0 or float(sft.max()) > time_val + 1e-6
                        ):
                            raise AssertionError(
                                f"PartType4/{sft_name} out of (0, {time_val}]: "
                                f"[{float(sft.min())}, {float(sft.max())}]"
                            )
                for met_name in ("Metallicity", "GFM_Metallicity"):
                    if met_name in grp:
                        met = grp[met_name][:]
                        if (
                            met.shape != (count,)
                            or not np.all(np.isfinite(met))
                            or np.any(met < 0.0)
                        ):
                            raise AssertionError(
                                f"PartType4/{met_name} has non-finite or negative values"
                            )
                for im_name in ("InitialMass", "GFM_InitialMass"):
                    if im_name in grp:
                        imass = grp[im_name][:]
                        if imass.shape != (count,) or not np.all(np.isfinite(imass)):
                            raise AssertionError(f"PartType4/{im_name} invalid")
                        for attr in _REQUIRED_UNIT_ATTRS:
                            if attr not in grp[im_name].attrs:
                                raise AssertionError(
                                    f"Missing unit attr {attr!r} on PartType4/{im_name}"
                                )

            all_ids.append(pids)
            all_coords.append(np.asarray(coords, dtype=np.float64))
            summary["part_types"][gname] = ptype_info

        if all_ids:
            combined_ids = np.concatenate(all_ids)
            if int(np.unique(combined_ids).size) != int(combined_ids.size):
                raise AssertionError("ParticleIDs are NOT globally unique across PartType groups")

        if all_coords:
            combined_coords = np.vstack(all_coords)
            max_mult, n_dup_coords = _max_coordinate_multiplicity(combined_coords)
            summary["coord_max_multiplicity"] = max_mult
            summary["coord_duplicate_particles"] = n_dup_coords
            if max_mult > max_coord_multiplicity:
                raise AssertionError(
                    f"Duplicate 3D Coordinates detected across PartType groups: "
                    f"max_multiplicity={max_mult} (limit={max_coord_multiplicity}), "
                    f"duplicate_particles={n_dup_coords}."
                )
        else:
            summary["coord_max_multiplicity"] = 0
            summary["coord_duplicate_particles"] = 0

        summary["numpart_total"] = n_tot.tolist()
        summary["mass_table"] = mass_table.tolist()
        summary["time"] = time_val
        summary["redshift"] = redshift
        summary["box_size"] = box_size

    return summary
