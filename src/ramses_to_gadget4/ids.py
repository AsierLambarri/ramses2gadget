"""Deterministic globally unique uint64 ParticleID mapping for GADGET-4 snapshots.

Dark matter particles (across all zoom resolution levels: ``PartType1`` and
``PartType2``) never spawn or vanish between snapshots, so their RAMSES IDs
are kept verbatim (``dm_offset = 0``).  Star particles (``PartType4``) can
spawn at any snapshot and in RAMSES receive sequential ``idp = 1..nstar_tot``
that overlaps with DM IDs.

To guarantee global uniqueness across all ``PartType*`` groups with identical,
snapshot-invariant behavior for DM-only, star-only, and DM+star snapshots:

- ``PartType1/ParticleIDs`` and ``PartType2/ParticleIDs`` keep raw RAMSES DM IDs.
- ``PartType4/ParticleIDs`` is shifted unconditionally by
  ``star_offset = max(dm_ids)`` (or ``0`` when there are no DM particles),
  placing stars strictly above the DM ID range ``[max(dm_ids) + 1, ...]``.
- Raw RAMSES star IDs are preserved in ``PartType4/OriginalParticleIDs``
  (``int64``) whenever ``star_offset > 0``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ResolvedIDs:
    """Globally unique ``uint64`` IDs and optional original RAMSES star IDs."""

    dm_hi: np.ndarray
    dm_lo: np.ndarray
    stars: np.ndarray
    dm_offset: int
    star_offset: int
    stars_original: np.ndarray | None


def _has_duplicates(arr: np.ndarray) -> bool:
    if arr.size <= 1:
        return False
    return int(np.unique(arr).size) != int(arr.size)


def resolve_unique_ids(
    dm_hi_raw: np.ndarray,
    dm_lo_raw: np.ndarray,
    star_raw: np.ndarray,
) -> ResolvedIDs:
    """Map raw RAMSES ``int64`` IDs to globally unique GADGET-4 ``uint64`` IDs.

    DM particles keep their raw RAMSES IDs across all resolutions.  Stars are
    always shifted by ``star_offset = max(dm_ids)`` (``0`` if no DM particles
    are present), avoiding any conditional overlap heuristic or hardcoded
    ceiling on star counts.
    """
    dm_hi_i64 = np.asarray(dm_hi_raw, dtype=np.int64)
    dm_lo_i64 = np.asarray(dm_lo_raw, dtype=np.int64)
    star_i64 = np.asarray(star_raw, dtype=np.int64)

    dm_all_i64 = np.concatenate([dm_hi_i64, dm_lo_i64]) if dm_lo_i64.size else dm_hi_i64

    if _has_duplicates(dm_all_i64):
        raise ValueError("Duplicate particle IDs found within RAMSES dark matter particles.")
    if _has_duplicates(star_i64):
        raise ValueError("Duplicate particle IDs found within RAMSES star particles.")
    if dm_all_i64.size > 0 and int(dm_all_i64.min()) < 0:
        raise ValueError(
            f"Dark matter particle IDs must be non-negative, got min={int(dm_all_i64.min())}."
        )
    if star_i64.size > 0 and int(star_i64.min()) <= 0:
        raise ValueError(
            f"Star particle IDs must be strictly positive, got min={int(star_i64.min())}."
        )

    star_offset = int(dm_all_i64.max()) if dm_all_i64.size > 0 else 0

    dm_hi_u64 = dm_hi_i64.astype(np.uint64)
    dm_lo_u64 = dm_lo_i64.astype(np.uint64)
    stars_u64 = star_i64.astype(np.uint64) + np.uint64(star_offset)

    return ResolvedIDs(
        dm_hi=dm_hi_u64,
        dm_lo=dm_lo_u64,
        stars=stars_u64,
        dm_offset=0,
        star_offset=star_offset,
        stars_original=star_i64 if (star_offset > 0 and star_i64.size > 0) else None,
    )
