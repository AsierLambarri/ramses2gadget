"""Full-box streaming RAMSES-to-GADGET-4 N-body snapshot converter."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ramses_to_gadget4.gadget4 import (
    get_schema_convention,
    verify_gadget4_snapshot,
    write_config,
    write_conversion_metadata,
    write_dataset,
    write_header,
    write_parameters,
)
from ramses_to_gadget4.ids import resolve_unique_ids
from ramses_to_gadget4.ramses import (
    RamsesOutputMetadata,
    classify_nbody_particles,
    extract_cosmology,
    inspect_ramses_output,
    load_ramses_dataset,
    split_dm_resolutions,
)
from ramses_to_gadget4.units import (
    Gadget4Units,
    birth_time_to_scale_factor,
    compute_total_metallicity,
    convert_masses_to_gadget4,
    convert_potential_to_gadget4,
    convert_velocities_to_gadget4,
    gadget4_unit_specs,
    wrap_periodic_coordinates,
)

logger = logging.getLogger(__name__)

# Standard/handled ("io", field_name) fields so any unknown extra fields can be
# automatically forwarded without duplicating handled ones.
_HANDLED_IO_FIELDS: frozenset[str] = frozenset(
    {
        "particle_position_x",
        "particle_position_y",
        "particle_position_z",
        "particle_velocity_x",
        "particle_velocity_y",
        "particle_velocity_z",
        "particle_mass",
        "particle_identity",
        "particle_refinement_level",
        "particle_level",
        "particle_family",
        "particle_potential",
        "particle_birth_time",
        "conformal_birth_time",
        "particle_iron",
        "particle_oxygen",
        "particle_metallicity",
        "particle_birth_mass",
        "particle_kick",
    }
)


@dataclass(frozen=True, slots=True)
class ConversionConfig:
    """Configuration for a RAMSES-to-GADGET-4 N-body conversion."""

    schema: str = "gadget4"
    length_unit: str | None = None
    double_precision: bool = False
    compression: str = "none"
    compression_level: int = 4
    id_dtype: str = "auto"
    write_parttype1_masses: bool = False
    highres_dm_only: bool = False
    strict_counts: bool = True
    extra_particle_fields: list[tuple[str, str]] | None = None
    verify: bool = False

    @property
    def float_dtype(self) -> np.dtype:
        """On-disk floating dtype (GADGET-4 default ``float32`` unless ``double_precision``)."""
        return np.dtype(np.float64 if self.double_precision else np.float32)


def _to_pascal_case(yt_field_name: str) -> str:
    name = yt_field_name
    if name.startswith("particle_"):
        name = name[len("particle_") :]
    parts = [part for part in name.split("_") if part]
    return "".join(p[0].upper() + p[1:] for p in parts) if parts else "ExtraField"


def _is_dimensionless_yt_array(arr) -> bool:
    units = getattr(arr, "units", None)
    if units is None:
        return True
    return bool(getattr(units, "is_dimensionless", False))


def _array_in_msun(ds, raw_arr) -> np.ndarray:
    """Convert a yt particle mass array to Msun, attaching ``code_mass`` only if dimensionless."""
    if _is_dimensionless_yt_array(raw_arr):
        vals = raw_arr.value if hasattr(raw_arr, "value") else raw_arr
        raw_vals = np.asarray(vals, dtype=np.float64)
        return np.asarray(ds.arr(raw_vals, "code_mass").to("Msun").value, dtype=np.float64)
    return np.asarray(raw_arr.to("Msun").value, dtype=np.float64)


def _potential_in_phys_kms2(ds, raw_arr) -> np.ndarray:
    """Convert RAMSES ``particle_potential`` to physical ``(km/s)^2``."""
    if _is_dimensionless_yt_array(raw_arr):
        vals = raw_arr.value if hasattr(raw_arr, "value") else raw_arr
        raw_vals = np.asarray(vals, dtype=np.float64)
        return np.asarray(
            ds.arr(raw_vals, "code_velocity**2").to("km**2/s**2").value, dtype=np.float64
        )
    return np.asarray(raw_arr.to("km**2/s**2").value, dtype=np.float64)


def convert_loaded_dataset(
    ds,
    meta: RamsesOutputMetadata,
    output_path: str | Path,
    config: ConversionConfig | None = None,
) -> dict[str, Any]:
    """Convert an already-loaded yt RAMSES dataset ``ds`` into a GADGET-4 HDF5 file."""
    cfg = config or ConversionConfig()
    conv = get_schema_convention(cfg.schema)
    length_unit = cfg.length_unit or conv.default_length_unit
    units = Gadget4Units.from_length_unit(length_unit)
    unit_specs = gadget4_unit_specs(units)
    out_dtype = cfg.float_dtype

    cosmo = extract_cosmology(ds)
    length_yt_unit = units.yt_comoving_length_unit(cosmo.is_cosmo)
    box_size = float(ds.domain_width[0].to(length_yt_unit).value)

    ad = ds.all_data()
    field_set = set(ds.field_list) | set(ds.derived_field_list)

    # 1. Classify DM and Stars in a single read of IDs + birth/family arrays.
    masks = classify_nbody_particles(ds, ad, meta, strict_counts=cfg.strict_counts)
    dm_indices = np.flatnonzero(masks.is_dm)

    # 2. Read masses once and split DM into high-res (PartType1) & low-res (PartType2).
    raw_mass_msun = _array_in_msun(ds, ad[("io", "particle_mass")])
    dm_mass_msun = raw_mass_msun[dm_indices]
    dm_mass_g4 = convert_masses_to_gadget4(
        dm_mass_msun, h=cosmo.h, is_cosmo=cosmo.is_cosmo, units=units, out_dtype=np.float64
    )

    level_field: str | None = None
    for candidate in ("particle_refinement_level", "particle_level"):
        if ("io", candidate) in field_set:
            level_field = candidate
            break
    raw_levels = (
        np.asarray(ad[("io", level_field)].value, dtype=np.int32)
        if level_field is not None
        else None
    )
    dm_levels = raw_levels[dm_indices] if raw_levels is not None else None

    dm_split = split_dm_resolutions(
        dm_mass_g4,
        dm_mass_msun,
        dm_levels=dm_levels,
        force_parttype1_masses=cfg.write_parttype1_masses,
    )

    n_total_io = masks.raw_ids.size
    mask_hi = np.zeros(n_total_io, dtype=bool)
    mask_lo = np.zeros(n_total_io, dtype=bool)
    mask_hi[dm_indices[dm_split.is_hi_in_dm]] = True
    omitted_lo_dm = 0
    if cfg.highres_dm_only:
        omitted_lo_dm = int(np.count_nonzero(dm_split.is_lo_in_dm))
    else:
        mask_lo[dm_indices[dm_split.is_lo_in_dm]] = True
    mask_star = masks.is_star

    n_hi = int(np.count_nonzero(mask_hi))
    n_lo = int(np.count_nonzero(mask_lo))
    n_star = int(np.count_nonzero(mask_star))
    numpart = [0, n_hi, n_lo, 0, n_star, 0]
    mass_table = [
        0.0,
        dm_split.mass_table_hi,
        0.0 if cfg.highres_dm_only else dm_split.mass_table_lo,
        0.0,
        0.0,
        0.0,
    ]

    for lvl in dm_split.levels:
        omitted_tag = (
            " (omitted: --highres-dm-only)"
            if (cfg.highres_dm_only and lvl.part_type == 2)
            else ""
        )
        logger.info(
            "DM level -> PartType%d: N=%d, M=%.4e Msun (levelp=%s..%s)%s",
            lvl.part_type,
            lvl.count,
            lvl.mass_msun,
            lvl.level_min,
            lvl.level_max,
            omitted_tag,
        )
    logger.info(
        "Particle summary: PartType1 (hi-res DM)=%d, "
        "PartType2 (lo-res DM)=%d, PartType4 (stars)=%d",
        n_hi,
        n_lo,
        n_star,
    )

    # 3. Resolve globally unique uint64 ParticleIDs across PartType1, 2, 4.
    resolved_ids = resolve_unique_ids(
        masks.raw_ids[mask_hi],
        masks.raw_ids[mask_lo],
        masks.raw_ids[mask_star],
    )
    if resolved_ids.star_offset > 0 and n_star > 0:
        logger.info(
            "Applied star ParticleID offset +%d (= max DM ID; DM IDs kept verbatim; "
            "recover raw star IDs via PartType4/ParticleIDs - ParticleIDOffset_Stars).",
            resolved_ids.star_offset,
        )

    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    has_potential = ("io", "particle_potential") in field_set
    active_specs: list[tuple[int, np.ndarray]] = [
        (ptype, m)
        for ptype, count, m in ((1, n_hi, mask_hi), (2, n_lo, mask_lo), (4, n_star, mask_star))
        if count > 0
    ]

    try:
        with h5py.File(tmp_path, "w") as hf:
            groups: dict[int, h5py.Group] = {
                ptype: hf.create_group(f"PartType{ptype}") for ptype, _ in active_specs
            }

            def _write(grp: h5py.Group, name: str, data: np.ndarray, spec_key: str | None = None):
                write_dataset(
                    grp,
                    name,
                    data,
                    unit_spec=unit_specs.get(spec_key) if spec_key else None,
                    is_cosmo=cosmo.is_cosmo,
                    compression=cfg.compression,
                    compression_level=cfg.compression_level,
                )

            # 4a. ParticleIDs (offset documented in /ConversionMetadata).
            id_arrays = {1: resolved_ids.dm_hi, 2: resolved_ids.dm_lo, 4: resolved_ids.stars}
            for ptype, _ in active_specs:
                _write(groups[ptype], "ParticleIDs", id_arrays[ptype])

            # 4b. Masses (strictly following GADGET-4 MassTable mutual exclusion).
            for ptype, mask in active_specs:
                if mass_table[ptype] == 0.0:
                    m_g4 = convert_masses_to_gadget4(
                        raw_mass_msun[mask],
                        h=cosmo.h,
                        is_cosmo=cosmo.is_cosmo,
                        units=units,
                        out_dtype=out_dtype,
                    )
                    _write(groups[ptype], "Masses", m_g4, spec_key="Masses")
            del raw_mass_msun, dm_mass_msun, dm_mass_g4

            # 4c. RefinementLevel (already loaded if present).
            if raw_levels is not None:
                for ptype, mask in active_specs:
                    _write(groups[ptype], "RefinementLevel", raw_levels[mask])
                del raw_levels

            # 4d. Coordinates (always float64; full periodic box [0, BoxSize), no axis swap).
            pos_all = np.empty((n_total_io, 3), dtype=np.float64)
            for i, ax in enumerate("xyz"):
                pos_all[:, i] = np.asarray(
                    ad[("io", f"particle_position_{ax}")].to(length_yt_unit).value,
                    dtype=np.float64,
                )
            for ptype, mask in active_specs:
                coords = wrap_periodic_coordinates(
                    pos_all[mask], box_size=box_size, out_dtype=np.float64
                )
                _write(groups[ptype], "Coordinates", coords, spec_key="Coordinates")
            del pos_all

            # 4e. Velocities (always float64; u = v_pec / sqrt(a) for cosmological runs).
            vel_all = np.empty((n_total_io, 3), dtype=np.float64)
            for i, ax in enumerate("xyz"):
                vel_all[:, i] = np.asarray(
                    ad[("io", f"particle_velocity_{ax}")].to("km/s").value,
                    dtype=np.float64,
                )
            for ptype, mask in active_specs:
                vels = convert_velocities_to_gadget4(
                    vel_all[mask],
                    a=cosmo.a,
                    is_cosmo=cosmo.is_cosmo,
                    units=units,
                    out_dtype=np.float64,
                )
                _write(groups[ptype], "Velocities", vels, spec_key="Velocities")
            del vel_all

            # 4f. Potential (all N-body particle types).
            if has_potential:
                phi_phys_kms2 = _potential_in_phys_kms2(ds, ad[("io", "particle_potential")])
                for ptype, mask in active_specs:
                    pot = convert_potential_to_gadget4(
                        phi_phys_kms2[mask],
                        a=cosmo.a,
                        is_cosmo=cosmo.is_cosmo,
                        units=units,
                        out_dtype=out_dtype,
                    )
                    _write(groups[ptype], "Potential", pot, spec_key="Potential")
                del phi_phys_kms2

            # 4g. Star-specific fields (PartType4).
            if n_star > 0:
                g_star = groups[4]

                # StellarFormationTime (a_form for cosmo, code time for non-cosmo) + BirthTimeGyr.
                if ("io", "particle_birth_time") in field_set:
                    bt_yt = ad[("io", "particle_birth_time")]
                    bt_s = np.asarray(bt_yt.to("s").value, dtype=np.float64)[mask_star]
                    bt_gyr = np.asarray(bt_yt.to("Gyr").value, dtype=np.float64)[mask_star]
                    if cosmo.is_cosmo:
                        sft = birth_time_to_scale_factor(
                            bt_s, a_snap=cosmo.a, cosmology=ds.cosmology
                        ).astype(out_dtype)
                    else:
                        sft = (bt_s / units.unit_time_in_s).astype(out_dtype)
                    _write(g_star, conv.star_formation_time_name, sft)
                    _write(g_star, "BirthTimeGyr", bt_gyr.astype(out_dtype))
                    del bt_s, bt_gyr, sft

                if ("io", "conformal_birth_time") in field_set:
                    cbt = np.asarray(ad[("io", "conformal_birth_time")].value, dtype=np.float64)[
                        mask_star
                    ]
                    _write(g_star, "ConformalBirthTime", cbt.astype(out_dtype))
                    del cbt

                # Metallicity (linear Z) + Fe / O mass fractions.
                has_fe = ("io", "particle_iron") in field_set
                has_ox = ("io", "particle_oxygen") in field_set
                if has_fe and has_ox:
                    fe = np.asarray(ad[("io", "particle_iron")].value, dtype=np.float64)[mask_star]
                    ox = np.asarray(ad[("io", "particle_oxygen")].value, dtype=np.float64)[
                        mask_star
                    ]
                    z_tot = compute_total_metallicity(fe, ox)
                    _write(g_star, conv.metallicity_name, z_tot.astype(out_dtype))
                    _write(g_star, "IronMassFraction", np.maximum(fe, 0.0).astype(out_dtype))
                    _write(g_star, "OxygenMassFraction", np.maximum(ox, 0.0).astype(out_dtype))
                    del fe, ox, z_tot
                elif ("io", "particle_metallicity") in field_set:
                    z_raw = np.asarray(
                        ad[("io", "particle_metallicity")].value, dtype=np.float64
                    )[mask_star]
                    _write(g_star, conv.metallicity_name, np.maximum(z_raw, 0.0).astype(out_dtype))
                    del z_raw

                # Initial stellar mass (mpb / particle_birth_mass).
                if ("io", "particle_birth_mass") in field_set:
                    bm_msun = _array_in_msun(ds, ad[("io", "particle_birth_mass")])[mask_star]
                    bm_g4 = convert_masses_to_gadget4(
                        bm_msun,
                        h=cosmo.h,
                        is_cosmo=cosmo.is_cosmo,
                        units=units,
                        out_dtype=out_dtype,
                    )
                    _write(
                        g_star,
                        conv.initial_mass_name,
                        bm_g4,
                        spec_key=conv.initial_mass_name,
                    )
                    del bm_msun, bm_g4

                # Feedback kick variable.
                if ("io", "particle_kick") in field_set:
                    kick_all = np.asarray(ad[("io", "particle_kick")].value, dtype=np.float64)
                    _write(g_star, "Kick", kick_all[mask_star].astype(out_dtype))
                    if n_hi > 0 and np.any(kick_all[mask_hi] != 0.0):
                        _write(groups[1], "Kick", kick_all[mask_hi].astype(out_dtype))
                    if n_lo > 0 and np.any(kick_all[mask_lo] != 0.0):
                        _write(groups[2], "Kick", kick_all[mask_lo].astype(out_dtype))
                    del kick_all

            # 4h. Forward any additional unknown extra ("io", ...) fields on disk.
            extra_io_fields = sorted(
                fname
                for ftype, fname in ds.field_list
                if ftype == "io" and fname not in _HANDLED_IO_FIELDS
            )
            for fname in extra_io_fields:
                dname = _to_pascal_case(fname)
                raw = np.asarray(ad[("io", fname)].value)
                cast_dtype = out_dtype if np.issubdtype(raw.dtype, np.floating) else raw.dtype
                dm_has_values = (n_hi > 0 and np.any(raw[mask_hi] != 0)) or (
                    n_lo > 0 and np.any(raw[mask_lo] != 0)
                )
                for ptype, mask in active_specs:
                    if ptype in (1, 2) and not dm_has_values:
                        continue
                    _write(groups[ptype], dname, raw[mask].astype(cast_dtype, copy=False))
                del raw

            # 5. Write GADGET-4 metadata groups.
            write_header(
                hf,
                numpart=numpart,
                mass_table=mass_table,
                cosmo=cosmo,
                box_size=box_size,
                units=units,
                double_precision=cfg.double_precision,
                git_commit=meta.compilation_info.get("last commit", ""),
                git_date=meta.compilation_info.get("compile date", ""),
                include_unit_attrs=conv.is_arepo_gfm,
            )
            write_parameters(
                hf,
                cosmo=cosmo,
                box_size=box_size,
                units=units,
                snapshot_file_base=out_path.stem,
            )
            write_config(
                hf,
                has_stars=n_star > 0,
                has_potential=has_potential,
                double_precision=cfg.double_precision,
                is_periodic=True,
                is_arepo=conv.is_arepo_gfm,
            )
            write_conversion_metadata(
                hf,
                meta=meta,
                cosmo=cosmo,
                resolved_ids=resolved_ids,
                dm_split=dm_split,
                classification_source=masks.classification_source,
                highres_dm_only=cfg.highres_dm_only,
                omitted_lowres_dm=omitted_lo_dm,
                schema=conv.name,
            )

        verification: dict[str, Any] | None = None
        if cfg.verify:
            verification = verify_gadget4_snapshot(tmp_path, expected_numpart=numpart)
            verification["path"] = str(out_path)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    result: dict[str, Any] = {
        "output_path": str(out_path),
        "schema": conv.name,
        "numpart": numpart,
        "mass_table": mass_table,
        "box_size": box_size,
        "time": cosmo.a if cosmo.is_cosmo else cosmo.time_gyr,
        "redshift": cosmo.redshift,
        "dm_id_offset": resolved_ids.dm_offset,
        "star_id_offset": resolved_ids.star_offset,
        "highres_dm_only": cfg.highres_dm_only,
        "omitted_lowres_dm": omitted_lo_dm,
    }
    if verification is not None:
        result["verification"] = verification
    return result


def convert_snapshot(
    input_path: str | Path,
    output_path: str | Path,
    config: ConversionConfig | None = None,
) -> dict[str, Any]:
    """Inspect, load via runtime ``ytcfg``, and convert one RAMSES snapshot to GADGET-4 HDF5."""
    cfg = config or ConversionConfig()
    meta = inspect_ramses_output(
        input_path,
        id_dtype=cfg.id_dtype,
        extra_fields_override=cfg.extra_particle_fields,
    )
    logger.info(
        "Loading RAMSES snapshot %s (id_dtype=%r, descriptor=%s, birth_files=%s, extra_fields=%s)",
        meta.info_file,
        meta.id_dtype,
        meta.has_part_descriptor,
        meta.has_birth_files,
        meta.extra_particle_fields,
    )
    ds = load_ramses_dataset(meta)
    return convert_loaded_dataset(ds, meta, output_path, cfg)
