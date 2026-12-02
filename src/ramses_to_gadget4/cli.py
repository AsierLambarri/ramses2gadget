"""Command-line interface for ``ramses-to-gadget4``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from ramses_to_gadget4.converter import ConversionConfig, convert_snapshot
from ramses_to_gadget4.ramses import inspect_ramses_output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ramses-to-gadget4",
        description=(
            "Convert full-box cosmological RAMSES snapshots (DM high/low-res + stars) "
            "into GADGET-4 HDF5 (SnapFormat=3) files."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more RAMSES output_XXXXX directories or info_XXXXX.txt files.",
    )
    out_group = parser.add_mutually_exclusive_group(required=True)
    out_group.add_argument(
        "-o",
        "--output",
        help="Output HDF5 file path (single-input mode).",
    )
    out_group.add_argument(
        "--out-dir",
        help="Output directory for batch conversion (writes snapshot_XXXXX.hdf5 per input).",
    )
    schema_group = parser.add_mutually_exclusive_group()
    schema_group.add_argument(
        "--tng",
        action="store_true",
        help=(
            "Use IllustrisTNG / AREPO-GFM conventions: GFM_StellarFormationTime, "
            "GFM_Metallicity, GFM_InitialMass, VORONOI in /Config, unit attrs in /Header "
            "(default length unit: kpc/h)."
        ),
    )
    schema_group.add_argument(
        "--auriga",
        action="store_true",
        help=(
            "Use Auriga / AREPO-GFM conventions: GFM_StellarFormationTime, "
            "GFM_Metallicity, GFM_InitialMass, VORONOI in /Config, unit attrs in /Header "
            "(default length unit: Mpc/h)."
        ),
    )
    parser.add_argument(
        "--length-unit",
        choices=("kpc", "Mpc"),
        default=None,
        help=(
            "GADGET-4 internal length unit "
            "(default: kpc -> 1 kpc/h, Hubble=0.1; Mpc -> 1 Mpc/h, Hubble=100 under --auriga)."
        ),
    )
    parser.add_argument(
        "--double-precision",
        action="store_true",
        help=(
            "Write float64 for all float particle datasets "
            "(Coordinates and Velocities are always float64; others default to float32)."
        ),
    )
    parser.add_argument(
        "--compression",
        choices=("none", "gzip"),
        default="none",
        help="HDF5 dataset compression (default: none, matching native GADGET-4).",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=4,
        help="Gzip compression level when --compression gzip (default: 4).",
    )
    parser.add_argument(
        "--id-dtype",
        choices=("auto", "q", "i"),
        default="auto",
        help=(
            "RAMSES particle_identity struct code via ytcfg "
            "('q'=int64, 'i'=int32, default: auto)."
        ),
    )
    parser.add_argument(
        "--write-parttype1-masses",
        action="store_true",
        help=(
            "Write PartType1/Masses explicitly with MassTable[1]=0 "
            "instead of uniform MassTable[1]."
        ),
    )
    parser.add_argument(
        "--highres-dm-only",
        action="store_true",
        help=(
            "Write only high-resolution dark matter (PartType1) and stars (PartType4), "
            "omitting low-resolution boundary dark matter (PartType2)."
        ),
    )
    parser.add_argument(
        "--no-strict-counts",
        action="store_true",
        help="Warn instead of failing if classified DM/star counts differ from header_*.txt.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run structural and physical verification on each written HDF5 snapshot.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose INFO logging.",
    )
    return parser


def _default_output_name(input_path: str) -> str:
    meta = inspect_ramses_output(input_path)
    if meta.snapshot_number is not None:
        return f"snapshot_{meta.snapshot_number:05d}.hdf5"
    return f"snapshot_{meta.output_dir.name}.hdf5"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.output and len(args.inputs) != 1:
        parser.error("-o/--output accepts exactly one input snapshot; use --out-dir for multiple.")

    schema = "tng" if args.tng else ("auriga" if args.auriga else "gadget4")
    cfg = ConversionConfig(
        schema=schema,
        length_unit=args.length_unit,
        double_precision=args.double_precision,
        compression=args.compression,
        compression_level=args.compression_level,
        id_dtype=args.id_dtype,
        write_parttype1_masses=args.write_parttype1_masses,
        highres_dm_only=args.highres_dm_only,
        strict_counts=not args.no_strict_counts,
        verify=args.verify,
    )

    pairs: list[tuple[str, Path]] = []
    if args.output:
        pairs.append((args.inputs[0], Path(args.output)))
    else:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for inp in args.inputs:
            pairs.append((inp, out_dir / _default_output_name(inp)))

    for inp, out_path in pairs:
        res = convert_snapshot(inp, out_path, cfg)
        n = res["numpart"]
        print(
            f"Wrote {res['output_path']} | "
            f"PartType1={n[1]} PartType2={n[2]} PartType4={n[4]} | "
            f"z={res['redshift']:.4f} BoxSize={res['box_size']:.3f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
