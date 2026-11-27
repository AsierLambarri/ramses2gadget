"""Automatic globally unique uint64 ParticleID resolution for GADGET-4 snapshots.

In VINTERGATAN RAMSES (``star_formation.f90``), newly spawned star particles
receive sequential ``idp = 1..nstar_tot``, which overlaps with dark matter
``idp = 1..n_dm``.  GADGET-4 requires globally unique ``ParticleIDs`` across all
``PartType*`` groups (``06_snapshotformat.md``).

When overlap (or non-positive DM IDs) is detected, dark matter IDs (``PartType1``
and ``PartType2``) are shifted by a clean power-of-10 offset above the maximum
star ID so that:
1. All ``ParticleIDs`` across ``PartType1``, ``PartType2``, and ``PartType4``
   are strictly unique ``uint64`` integers.
2. ``PartType4/ParticleIDs`` stays identical to the raw RAMSES star ``idp``
   used in ``ibad``/``roadrunner`` stellar catalogues.
3. Original RAMSES DM IDs are preserved in ``OriginalParticleIDs`` (``int64``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_MIN_DM_OFFSET: int = 10**12


@dataclass(frozen=True, slots=True)
class ResolvedIDs:
    """Globally unique ``uint64`` IDs and optional original RAMSES DM IDs."""

    dm_hi: np.ndarray
    dm_lo: np.ndarray
    stars: np.ndarray
    dm_offset: int
    star_offset: int
    dm_hi_original: np.ndarray | None
    dm_lo_original: np.ndarray | None


def _has_duplicates(arr: np.ndarray) -> bool:
    if arr.size <= 1:
        return False
    return int(np.unique(arr).size) != int(arr.size)


def _next_power_of_ten_above(value: int, minimum: int = DEFAULT_MIN_DM_OFFSET) -> int:
    offset = max(1, int(minimum))
    while offset <= value:
        offset *= 10
    return offset


def resolve_unique_ids(
    dm_hi_raw: np.ndarray,
    dm_lo_raw: np.ndarray,
    star_raw: np.ndarray,
    *,
    min_offset: int = DEFAULT_MIN_DM_OFFSET,
) -> ResolvedIDs:
    """Resolve raw RAMSES ``int64`` IDs into globally unique GADGET-4 ``uint64`` IDs."""
    dm_hi_i64 = np.asarray(dm_hi_raw, dtype=np.int64)
    dm_lo_i64 = np.asarray(dm_lo_raw, dtype=np.int64)
    star_i64 = np.asarray(star_raw, dtype=np.int64)

    dm_all_i64 = np.concatenate([dm_hi_i64, dm_lo_i64]) if dm_lo_i64.size else dm_hi_i64

    if _has_duplicates(dm_all_i64):
        raise ValueError("Duplicate particle IDs found within RAMSES dark matter particles.")
    if _has_duplicates(star_i64):
        raise ValueError("Duplicate particle IDs found within RAMSES star particles.")
    if star_i64.size > 0 and int(star_i64.min()) <= 0:
        raise ValueError(
            f"Star particle IDs must be strictly positive, got min={int(star_i64.min())}."
        )

    dm_has_non_positive = dm_all_i64.size > 0 and int(dm_all_i64.min()) <= 0
    has_overlap = False
    if dm_all_i64.size > 0 and star_i64.size > 0:
        # Fast bounding check before exact intersection.
        dm_min, dm_max = int(dm_all_i64.min()), int(dm_all_i64.max())
        st_min, st_max = int(star_i64.min()), int(star_i64.max())
        if not (dm_max < st_min or st_max < dm_min):
            has_overlap = bool(np.any(np.isin(star_i64, dm_all_i64)))

    if not dm_has_non_positive and not has_overlap:
        return ResolvedIDs(
            dm_hi=dm_hi_i64.astype(np.uint64),
            dm_lo=dm_lo_i64.astype(np.uint64),
            stars=star_i64.astype(np.uint64),
            dm_offset=0,
            star_offset=0,
            dm_hi_original=None,
            dm_lo_original=None,
        )

    # Choose a clean power-of-10 offset so that shifted DM IDs are strictly
    # positive and strictly greater than max(star_id).
    min_dm = int(dm_all_i64.min()) if dm_all_i64.size > 0 else 0
    max_star = int(star_i64.max()) if star_i64.size > 0 else 0
    needed_floor = max(max_star, 0) - min(min_dm, 0) + 1
    dm_offset = _next_power_of_ten_above(needed_floor, minimum=min_offset)

    dm_hi_shifted = (dm_hi_i64 + dm_offset).astype(np.uint64)
    dm_lo_shifted = (dm_lo_i64 + dm_offset).astype(np.uint64)
    stars_u64 = star_i64.astype(np.uint64)

    # Sanity check: shifted DM min must strictly exceed star max.
    if stars_u64.size > 0:
        dm_min_u64 = min(
            int(dm_hi_shifted.min()) if dm_hi_shifted.size else 2**64 - 1,
            int(dm_lo_shifted.min()) if dm_lo_shifted.size else 2**64 - 1,
        )
        if dm_min_u64 <= int(stars_u64.max()):
            raise RuntimeError(
                f"ID offset resolution failed: min shifted DM ID ({dm_min_u64}) "
                f"<= max star ID ({int(stars_u64.max())})."
            )

    return ResolvedIDs(
        dm_hi=dm_hi_shifted,
        dm_lo=dm_lo_shifted,
        stars=stars_u64,
        dm_offset=dm_offset,
        star_offset=0,
        dm_hi_original=dm_hi_i64,
        dm_lo_original=dm_lo_i64 if dm_lo_i64.size else None,
    )
