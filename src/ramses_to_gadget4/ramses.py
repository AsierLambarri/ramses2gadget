"""RAMSES snapshot metadata inspection, runtime ``ytcfg`` setup, and N-body classification.

Replaces the manual ``site-packages`` patch to
``yt/frontends/ramses/particle_handlers.py`` with a scoped runtime
``ytcfg["ramses-particles", "fields"]`` override, and aligns
``extra_particle_fields`` 1-to-1 with VINTERGATAN RAMSES's ``backup_part``
binary layout (``output_part.f90`` / ``header_*.txt``).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Exact 6 extra binary particle fields after levelp in VINTERGATAN output_part.f90:
#   pos vel mass iord level | phi tform metal birthmass kick metal_ox
# Putting ("particle_birth_time", "d") at slot 2 matches `tp` on disk AND lets yt's
# DefaultParticleFileHandler auto-alias ("io", "conformal_birth_time") to the same
# offset while reading birth_*.out* (if present) or converting tp -> physical time.
VINTERGATAN_EXTRA_FIELDS: list[tuple[str, str]] = [
    ("particle_potential", "d"),
    ("particle_birth_time", "d"),
    ("particle_iron", "d"),
    ("particle_birth_mass", "d"),
    ("particle_kick", "d"),
    ("particle_oxygen", "d"),
]

_RAMSES_BASE_FIELDS_TEMPLATE = """\
particle_position_x, d
particle_position_y, d
particle_position_z, d
particle_velocity_x, d
particle_velocity_y, d
particle_velocity_z, d
particle_mass, d
particle_identity, {id_dtype}
particle_refinement_level, i
"""

_OUTPUT_NUM_RE = re.compile(r"(?:output|info)_(\d+)")
_BASE_HEADER_TOKENS = ("pos", "vel", "mass", "iord", "level")


@contextmanager
def configure_yt_ramses_particles(id_dtype: str = "q") -> Iterator[None]:
    """Configure yt's RAMSES particle base fields via ``ytcfg`` at runtime.

    Parameters
    ----------
    id_dtype : {"q", "i"}, default="q"
        Python ``struct`` type code for ``particle_identity`` (``"q"`` for
        int64 ``-DLONGINT`` RAMSES runs such as VINTERGATAN; ``"i"`` for int32).
    """
    if id_dtype not in ("q", "i"):
        raise ValueError(f"id_dtype must be 'q' (int64) or 'i' (int32), got {id_dtype!r}")

    from yt.config import ytcfg

    section = "ramses-particles"
    had_section = ytcfg.has_section(section)
    had_fields = had_section and ytcfg.has_option(section, "fields")
    old_fields = ytcfg.get(section, "fields") if had_fields else None

    if not had_section:
        ytcfg.add_section(section)
    ytcfg[section, "fields"] = _RAMSES_BASE_FIELDS_TEMPLATE.format(id_dtype=id_dtype)
    try:
        yield
    finally:
        if old_fields is not None:
            ytcfg[section, "fields"] = old_fields
        elif not had_section:
            ytcfg.remove_section(section)
        elif had_section and not had_fields:
            ytcfg.remove_option(section, "fields")


@dataclass(frozen=True, slots=True)
class RamsesOutputMetadata:
    """Metadata discovered from a RAMSES ``output_XXXXX`` directory before loading."""

    output_dir: Path
    info_file: Path
    snapshot_number: int | None
    has_part_descriptor: bool
    has_birth_files: bool
    id_dtype: str
    extra_particle_fields: list[tuple[str, str]] | None
    expected_counts: dict[str, int] | None = None
    header_field_tokens: tuple[str, ...] = ()
    compilation_info: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CosmologySnapshot:
    """Cosmology and timing extracted directly from a yt RAMSES ``ds``."""

    is_cosmo: bool
    a: float
    redshift: float
    h: float
    omega_m: float
    omega_l: float
    omega_b: float
    time_gyr: float
    conformal_time: float


@dataclass(frozen=True, slots=True)
class ParticleMasks:
    """Boolean masks partitioning raw ``("io", ...)`` particles into DM and Stars."""

    is_dm: np.ndarray
    is_star: np.ndarray
    raw_ids: np.ndarray
    n_debris: int = 0
    n_other: int = 0
    classification_source: str = ""


@dataclass(frozen=True, slots=True)
class DMMassLevel:
    """Summary of one discrete dark-matter mass level in a zoom-in simulation."""

    mass_g4: float
    mass_msun: float
    count: int
    part_type: int
    level_min: int | None = None
    level_max: int | None = None


@dataclass(frozen=True, slots=True)
class DMResolutionSplit:
    """Partition of DM particles into high-res (PartType1) and low-res (PartType2)."""

    is_hi_in_dm: np.ndarray
    is_lo_in_dm: np.ndarray
    mass_table_hi: float
    mass_table_lo: float
    levels: tuple[DMMassLevel, ...]


def _resolve_info_path(path: str | Path) -> tuple[Path, Path, int | None]:
    p = Path(path).expanduser().resolve()
    if p.is_file():
        output_dir = p.parent
        info_file = p
    elif p.is_dir():
        output_dir = p
        candidates = sorted(p.glob("info_*.txt"))
        if not candidates:
            # Handle RAMSES IOGROUPSIZEREP layouts (output_XXXXX/group_00001/info_XXXXX.txt).
            candidates = sorted(p.glob("group_00001/info_*.txt"))
        if not candidates:
            raise FileNotFoundError(f"No info_*.txt found in RAMSES directory: {p}")
        info_file = candidates[0]
    else:
        raise FileNotFoundError(f"RAMSES snapshot path not found: {path}")

    match = _OUTPUT_NUM_RE.search(info_file.stem) or _OUTPUT_NUM_RE.search(output_dir.name)
    snap_num = int(match.group(1)) if match else None
    return output_dir, info_file, snap_num


def parse_header_txt(header_path: Path) -> tuple[dict[str, int], tuple[str, ...]]:
    """Parse RAMSES ``header_XXXXX.txt`` for particle counts and field tokens."""
    lines = [line.strip() for line in header_path.read_text().splitlines() if line.strip()]
    counts: dict[str, int] = {}
    tokens: tuple[str, ...] = ()

    label_map = {
        "total number of particles": "total",
        "total number of dark matter particles": "dm",
        "total number of star particles": "star",
        "total number of sink particles": "sink",
    }

    i = 0
    while i < len(lines):
        key = lines[i].lower()
        if key in label_map and i + 1 < len(lines):
            counts[label_map[key]] = int(lines[i + 1])
            i += 2
            continue
        if key == "particle fields" and i + 1 < len(lines):
            tokens = tuple(lines[i + 1].split())
            i += 2
            continue
        i += 1

    return counts, tokens


def map_header_tokens_to_extra_fields(tokens: tuple[str, ...]) -> list[tuple[str, str]]:
    """Map RAMSES ``header_*.txt`` field tokens after ``level`` to yt extra fields."""
    if not tokens:
        return list(VINTERGATAN_EXTRA_FIELDS)

    lower_tokens = [t.lower() for t in tokens]
    if "level" in lower_tokens:
        extra_tokens = lower_tokens[lower_tokens.index("level") + 1 :]
    elif len(lower_tokens) > len(_BASE_HEADER_TOKENS):
        extra_tokens = lower_tokens[len(_BASE_HEADER_TOKENS) :]
    else:
        extra_tokens = []

    has_two_metals = "metal" in extra_tokens and "metal_ox" in extra_tokens
    token_map: dict[str, tuple[str, str]] = {
        "phi": ("particle_potential", "d"),
        "potential": ("particle_potential", "d"),
        "tform": ("particle_birth_time", "d"),
        "age": ("particle_birth_time", "d"),
        "birth_time": ("particle_birth_time", "d"),
        "metal": ("particle_iron", "d") if has_two_metals else ("particle_metallicity", "d"),
        "metallicity": ("particle_metallicity", "d"),
        "fe": ("particle_iron", "d"),
        "iron": ("particle_iron", "d"),
        "metal_ox": ("particle_oxygen", "d"),
        "ox": ("particle_oxygen", "d"),
        "oxygen": ("particle_oxygen", "d"),
        "birthmass": ("particle_birth_mass", "d"),
        "birth_mass": ("particle_birth_mass", "d"),
        "kick": ("particle_kick", "d"),
        "family": ("particle_family", "b"),
        "tag": ("particle_tag", "b"),
    }

    fields: list[tuple[str, str]] = []
    for tok in extra_tokens:
        if tok in token_map:
            fields.append(token_map[tok])
        else:
            name = tok if tok.startswith("particle_") else f"particle_{tok}"
            fields.append((name, "d"))
    return fields


def _parse_compilation_txt(path: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    if not path.is_file():
        return info
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k.strip()] = v.strip()
    return info


def _detect_id_dtype(output_dir: Path, id_dtype: str) -> str:
    if id_dtype in ("q", "i"):
        return id_dtype
    if id_dtype != "auto":
        raise ValueError(f"id_dtype must be 'auto', 'q', or 'i', got {id_dtype!r}")

    makefile = output_dir / "makefile.txt"
    if makefile.is_file():
        text = makefile.read_text(errors="ignore")
        # Look only at non-commented lines for -DLONGINT.
        active_lines = [
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        ]
        if any("-DLONGINT" in line for line in active_lines):
            return "q"
        if any("FFLAGS" in line for line in active_lines):
            return "i"
    # Default to int64 ("q") for VINTERGATAN/PRACE2020 and large modern zoom runs.
    return "q"


def inspect_ramses_output(
    path: str | Path,
    *,
    id_dtype: str = "auto",
    extra_fields_override: list[tuple[str, str]] | None = None,
) -> RamsesOutputMetadata:
    """Inspect a RAMSES output folder to determine ID width and extra particle fields."""
    output_dir, info_file, snap_num = _resolve_info_path(path)
    base_dir = info_file.parent

    has_part_descriptor = (base_dir / "part_file_descriptor.txt").is_file()
    has_birth_files = any(base_dir.glob("birth_*.out00001"))
    resolved_id_dtype = _detect_id_dtype(output_dir, id_dtype)
    compilation_info = _parse_compilation_txt(base_dir / "compilation.txt")

    expected_counts: dict[str, int] | None = None
    header_tokens: tuple[str, ...] = ()
    header_candidates = sorted(base_dir.glob("header_*.txt"))
    if header_candidates:
        expected_counts, header_tokens = parse_header_txt(header_candidates[0])

    if extra_fields_override is not None:
        extra_fields: list[tuple[str, str]] | None = list(extra_fields_override)
    elif has_part_descriptor:
        # yt reads field names and dtypes directly from part_file_descriptor.txt.
        extra_fields = None
    elif header_tokens:
        extra_fields = map_header_tokens_to_extra_fields(header_tokens)
    else:
        extra_fields = list(VINTERGATAN_EXTRA_FIELDS)

    return RamsesOutputMetadata(
        output_dir=output_dir,
        info_file=info_file,
        snapshot_number=snap_num,
        has_part_descriptor=has_part_descriptor,
        has_birth_files=has_birth_files,
        id_dtype=resolved_id_dtype,
        extra_particle_fields=extra_fields,
        expected_counts=expected_counts,
        header_field_tokens=header_tokens,
        compilation_info=compilation_info,
    )


def load_ramses_dataset(meta: RamsesOutputMetadata):
    """Open a RAMSES snapshot with yt using runtime ``ytcfg`` and exact extra fields."""
    import yt

    with configure_yt_ramses_particles(meta.id_dtype):
        kwargs = {}
        if meta.extra_particle_fields is not None:
            kwargs["extra_particle_fields"] = meta.extra_particle_fields
        ds = yt.load(str(meta.info_file), **kwargs)
        # Force particle handler initialization while ytcfg override is active.
        _ = ds.field_list
    return ds


def extract_cosmology(ds) -> CosmologySnapshot:
    """Extract cosmology and timing directly from a yt RAMSES dataset."""
    is_cosmo = bool(ds.cosmological_simulation)
    if is_cosmo:
        a = float(ds.parameters.get("aexp", 1.0 / (1.0 + float(ds.current_redshift))))
        redshift = float(1.0 / a - 1.0)
        h = float(ds.hubble_constant)
        omega_m = float(ds.omega_matter)
        omega_l = float(ds.omega_lambda)
        omega_b = float(ds.parameters.get("omega_b", 0.0))
        time_gyr = float(ds.current_time.to("Gyr").value)
        conformal_time = float(ds.parameters.get("time", 0.0))
    else:
        a = 1.0
        redshift = 0.0
        h = 1.0
        omega_m = 0.0
        omega_l = 0.0
        omega_b = 0.0
        time_gyr = float(ds.current_time.to("Gyr").value)
        conformal_time = float(ds.parameters.get("time", 0.0))

    return CosmologySnapshot(
        is_cosmo=is_cosmo,
        a=a,
        redshift=redshift,
        h=h,
        omega_m=omega_m,
        omega_l=omega_l,
        omega_b=omega_b,
        time_gyr=time_gyr,
        conformal_time=conformal_time,
    )


def classify_nbody_particles(
    ds,
    ad,
    meta: RamsesOutputMetadata,
    *,
    strict_counts: bool = True,
) -> ParticleMasks:
    """Partition raw ``("io", ...)`` particles into DM and Stars in a single read."""
    raw_ids = np.asarray(ad[("io", "particle_identity")].value, dtype=np.int64)
    if raw_ids.size > 1 and np.unique(raw_ids).size == 1:
        raise RuntimeError(
            "yt returned identical particle IDs for all particles "
            f"(value={int(raw_ids[0])}). Check --id-dtype ('q' for 64-bit iord, "
            f"'i' for 32-bit iord); currently using {meta.id_dtype!r}."
        )

    field_set = set(ds.field_list) | set(ds.derived_field_list)

    if ("io", "particle_family") in field_set:
        from yt.frontends.ramses.definitions import particle_families

        family = np.asarray(ad[("io", "particle_family")].value, dtype=np.int32)
        is_dm = family == particle_families["DM"]
        is_star = family == particle_families["star"]
        n_other = int(np.count_nonzero(~(is_dm | is_star)))
        n_debris = 0
        source = "particle_family"
    else:
        if ("io", "conformal_birth_time") in field_set:
            tform = np.asarray(ad[("io", "conformal_birth_time")].value, dtype=np.float64)
            source = "conformal_birth_time"
        elif ("io", "particle_birth_time") in field_set:
            tform = np.asarray(ad[("io", "particle_birth_time")].value, dtype=np.float64)
            source = "particle_birth_time"
        else:
            # DM-only simulation with no birth time field.
            tform = np.zeros(raw_ids.size, dtype=np.float64)
            source = "dm_only"

        # Exact VINTERGATAN RAMSES convention (patches.txt:1841, 1858):
        #   stars:  tp != 0 and idp > 0
        #   debris: tp != 0 and idp <= 0 (when f_w > 0)
        #   DM:     tp == 0
        is_star = (tform != 0.0) & (raw_ids > 0)
        is_debris = (tform != 0.0) & (raw_ids <= 0)
        is_dm = tform == 0.0
        n_debris = int(np.count_nonzero(is_debris))
        n_other = 0

    if n_debris > 0:
        logger.warning("Excluding %d RAMSES debris particles (tform != 0, idp <= 0).", n_debris)
    if n_other > 0:
        logger.warning("Excluding %d non-DM/non-star family particles.", n_other)

    n_dm = int(np.count_nonzero(is_dm))
    n_star = int(np.count_nonzero(is_star))

    if meta.expected_counts:
        exp_dm = meta.expected_counts.get("dm")
        exp_star = meta.expected_counts.get("star")
        exp_sink = meta.expected_counts.get("sink", 0)
        if exp_sink and exp_sink > 0:
            logger.warning(
                "RAMSES header reports %d sink particles; sink files are not yet converted.",
                exp_sink,
            )
        mismatches = []
        if exp_dm is not None and n_dm != exp_dm:
            mismatches.append(f"DM count mismatch: got {n_dm}, header has {exp_dm}")
        if exp_star is not None and n_star != exp_star:
            mismatches.append(f"star count mismatch: got {n_star}, header has {exp_star}")
        if mismatches:
            msg = "; ".join(mismatches)
            if strict_counts:
                raise ValueError(
                    f"Particle classification disagrees with header_*.txt ({msg}). "
                    "Verify extra_particle_fields ordering or pass strict_counts=False."
                )
            logger.warning("Header count mismatch (non-strict): %s", msg)

    return ParticleMasks(
        is_dm=is_dm,
        is_star=is_star,
        raw_ids=raw_ids,
        n_debris=n_debris,
        n_other=n_other,
        classification_source=source,
    )


def _summarize_mass_levels(
    dm_mass_g4: np.ndarray,
    dm_mass_msun: np.ndarray,
    is_hi: np.ndarray,
    dm_levels: np.ndarray | None,
    *,
    cluster_rtol: float = 1e-3,
) -> tuple[DMMassLevel, ...]:
    if dm_mass_g4.size == 0:
        return ()

    order = np.argsort(dm_mass_g4)
    m_sorted = dm_mass_g4[order]
    msun_sorted = dm_mass_msun[order]
    hi_sorted = is_hi[order]
    lvl_sorted = dm_levels[order] if dm_levels is not None else None

    # Split sorted masses wherever relative jump exceeds cluster_rtol.
    rel_diff = np.diff(m_sorted) / np.maximum(m_sorted[:-1], 1e-300)
    breaks = np.flatnonzero(rel_diff > cluster_rtol) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [m_sorted.size]])

    summary: list[DMMassLevel] = []
    for s, e in zip(starts, ends, strict=True):
        ptype = 1 if bool(hi_sorted[s]) else 2
        lvl_min = int(lvl_sorted[s:e].min()) if lvl_sorted is not None else None
        lvl_max = int(lvl_sorted[s:e].max()) if lvl_sorted is not None else None
        summary.append(
            DMMassLevel(
                mass_g4=float(np.median(m_sorted[s:e])),
                mass_msun=float(np.median(msun_sorted[s:e])),
                count=int(e - s),
                part_type=ptype,
                level_min=lvl_min,
                level_max=lvl_max,
            )
        )
    return tuple(summary)


def split_dm_resolutions(
    dm_mass_g4: np.ndarray,
    dm_mass_msun: np.ndarray,
    dm_levels: np.ndarray | None = None,
    *,
    hi_res_factor: float = 1.5,
    uniform_rtol: float = 1e-4,
    force_parttype1_masses: bool = False,
) -> DMResolutionSplit:
    """Split DM into high-res (``PartType1``) and low-res boundary (``PartType2``).

    Follows GADGET-4's default ``MassTable`` convention (``src/io/io.cc:1944``):
    uniform-mass groups store their constant mass in ``Header/MassTable[t]`` and
    omit ``PartType<t>/Masses``; variable-mass groups set ``MassTable[t] = 0.0``
    and write individual ``Masses``.
    """
    masses = np.asarray(dm_mass_g4, dtype=np.float64)
    masses_msun = np.asarray(dm_mass_msun, dtype=np.float64)

    if masses.size == 0:
        empty = np.zeros(0, dtype=bool)
        return DMResolutionSplit(
            is_hi_in_dm=empty,
            is_lo_in_dm=empty,
            mass_table_hi=0.0,
            mass_table_lo=0.0,
            levels=(),
        )

    if np.any(masses <= 0.0) or not np.all(np.isfinite(masses)):
        raise ValueError("Dark matter masses must be finite and strictly positive.")

    m_min = float(masses.min())
    is_hi = masses < hi_res_factor * m_min
    is_lo = ~is_hi

    def _uniform_mass_or_zero(vals: np.ndarray, force_zero: bool = False) -> float:
        if vals.size == 0 or force_zero:
            return 0.0
        med = float(np.median(vals))
        spread = float(vals.max() - vals.min()) / med if med > 0 else np.inf
        return med if spread <= uniform_rtol else 0.0

    mass_table_hi = _uniform_mass_or_zero(masses[is_hi], force_zero=force_parttype1_masses)
    mass_table_lo = _uniform_mass_or_zero(masses[is_lo], force_zero=False)
    levels = _summarize_mass_levels(masses, masses_msun, is_hi, dm_levels)

    return DMResolutionSplit(
        is_hi_in_dm=is_hi,
        is_lo_in_dm=is_lo,
        mass_table_hi=mass_table_hi,
        mass_table_lo=mass_table_lo,
        levels=levels,
    )
