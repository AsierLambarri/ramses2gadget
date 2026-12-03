#!/usr/bin/env python3
"""Resumable parallel batch converter for the 8 PRACE2020 VINTERGATAN simulations.

Converts high-res DM (PartType1) + stars (PartType4) into default GADGET-4/AREPO
SnapFormat=3 HDF5 files (snapshot_XXX.hdf5, float64 Coordinates/Velocities,
uncompressed, with full --verify before atomic rename).

Each snapshot runs in an isolated subprocess so long-lived yt caches never leak
memory across thousands of snapshots.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DEFAULT_SIMS: tuple[str, ...] = (
    "halo685x095",
    "halo685x11",
    "halo685x09",
    "halo715",
    "halo666",
    "halo685x12",
    "halo599",
    "halo685",
)
DEFAULT_SRC_ROOT = Path("/data1/agertz/PRACE2020/sims")
DEFAULT_DST_ROOT = Path("/data3/asier/gadget4_conversions/PRACE2020")
DEFAULT_CLI = Path("/home/asier/miniconda3/envs/ramses_to_gadget4/bin/ramses-to-gadget4")

_SNAP_NUM_RE = re.compile(r"output_(\d+)$")


@dataclass(frozen=True, slots=True)
class SnapshotJob:
    sim: str
    snap_num: int
    src_dir: Path
    dst_file: Path


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _fmt_duration(seconds: float) -> str:
    if seconds < 0 or seconds != seconds:
        return "n/a"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h > 0 else f"{m:d}m{s:02d}s"


def discover_jobs(
    src_root: Path,
    dst_root: Path,
    sims: list[str],
    snap_filter: set[int] | None = None,
) -> list[SnapshotJob]:
    jobs: list[SnapshotJob] = []
    for sim in sims:
        sim_src = src_root / sim
        if not sim_src.is_dir():
            raise FileNotFoundError(f"Simulation directory not found: {sim_src}")
        sim_dst = dst_root / sim
        sim_dst.mkdir(parents=True, exist_ok=True)
        for out_dir in sorted(p for p in sim_src.glob("output_*") if p.is_dir()):
            m = _SNAP_NUM_RE.search(out_dir.name)
            if not m:
                continue
            snap_num = int(m.group(1))
            if snap_filter is not None and snap_num not in snap_filter:
                continue
            dst_file = sim_dst / f"snapshot_{snap_num:03d}.hdf5"
            jobs.append(SnapshotJob(sim=sim, snap_num=snap_num, src_dir=out_dir, dst_file=dst_file))
    return jobs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Parallel, resumable PRACE2020 VINTERGATAN -> GADGET-4/AREPO batch converter."
    )
    p.add_argument("--src-root", type=Path, default=DEFAULT_SRC_ROOT)
    p.add_argument("--dst-root", type=Path, default=DEFAULT_DST_ROOT)
    p.add_argument("--sims", nargs="+", default=list(DEFAULT_SIMS))
    p.add_argument(
        "--snaps",
        nargs="+",
        type=int,
        default=None,
        help="Optional explicit snapshot numbers to convert (for smoke tests or targeted reruns).",
    )
    p.add_argument("--workers", type=int, default=8, help="Parallel subprocesses (default: 8).")
    p.add_argument("--cli", type=Path, default=DEFAULT_CLI, help="Path to ramses-to-gadget4 CLI.")
    p.add_argument("--overwrite", action="store_true", help="Re-convert existing HDF5 files.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.cli.is_file():
        raise FileNotFoundError(f"CLI binary not found: {args.cli}")

    snap_filter = set(args.snaps) if args.snaps else None
    all_jobs = discover_jobs(args.src_root, args.dst_root, args.sims, snap_filter=snap_filter)

    log_dir = args.dst_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    main_log = log_dir / "conversion.log"
    tsv_log = log_dir / "completed.tsv"
    fail_log = log_dir / "failures.log"

    if not tsv_log.exists():
        tsv_log.write_text("timestamp\tsim\tsnap\tstatus\telapsed_s\tsize_bytes\tdetail\n")

    todo: list[SnapshotJob] = []
    skipped = 0
    for job in all_jobs:
        if not args.overwrite and job.dst_file.is_file() and job.dst_file.stat().st_size > 0:
            skipped += 1
        else:
            todo.append(job)

    log_lock = threading.Lock()
    stop_event = threading.Event()

    def _log(msg: str) -> None:
        line = f"[{_now()}] {msg}"
        with log_lock:
            print(line, flush=True)
            with main_log.open("a") as fh:
                fh.write(line + "\n")

    def _handle_sig(signum, _frame) -> None:
        stop_event.set()
        _log(f"Received signal {signum}; draining active workers and stopping...")

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    total = len(all_jobs)
    _log(
        f"Starting PRACE2020 conversion: total={total}, skipped={skipped}, "
        f"todo={len(todo)}, workers={args.workers}, sims={args.sims}"
    )
    if not todo:
        _log("All requested snapshots already converted. Nothing to do.")
        return 0

    sub_env = os.environ.copy()
    sub_env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )

    def _run_one(job: SnapshotJob) -> tuple[SnapshotJob, bool, float, int, str]:
        if stop_event.is_set():
            return (job, False, 0.0, 0, "CANCELLED")
        t0 = time.monotonic()
        cmd = [
            str(args.cli),
            str(job.src_dir),
            "-o",
            str(job.dst_file),
            "--highres-dm-only",
            "--verify",
        ]
        proc = subprocess.run(cmd, env=sub_env, capture_output=True, text=True)
        dt = time.monotonic() - t0
        if proc.returncode == 0 and job.dst_file.is_file():
            size_b = job.dst_file.stat().st_size
            summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "OK"
            return (job, True, dt, size_b, summary)
        err_text = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
        return (job, False, dt, 0, err_text)

    t_start = time.monotonic()
    n_ok = 0
    n_fail = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_run_one, job) for job in todo]
        for fut in as_completed(futures):
            job, ok, dt, size_b, detail = fut.result()
            if detail == "CANCELLED":
                continue
            done_run = n_ok + n_fail + 1
            done_all = skipped + done_run
            elapsed_wall = time.monotonic() - t_start
            rate = done_run / elapsed_wall if elapsed_wall > 0 else 0.0
            remaining = len(todo) - done_run
            eta_s = remaining / rate if rate > 0 else -1.0

            if ok:
                n_ok += 1
                size_gib = size_b / (1024**3)
                _log(
                    f"[{done_all}/{total} ({100.0 * done_all / total:5.1f}%) | "
                    f"ok={n_ok} fail={n_fail} skip={skipped} | "
                    f"{rate * 60:.2f} snap/min | ETA {_fmt_duration(eta_s)}] "
                    f"OK {job.sim}/snapshot_{job.snap_num:03d}.hdf5 "
                    f"({size_gib:.2f} GiB in {dt:.1f}s)"
                )
                with log_lock, tsv_log.open("a") as tf:
                    clean = detail.replace("\t", " ").replace("\n", " ")
                    tf.write(
                        f"{_now()}\t{job.sim}\t{job.snap_num:03d}\tOK\t{dt:.1f}\t{size_b}\t{clean}\n"
                    )
            else:
                n_fail += 1
                short_err = detail.splitlines()[-1] if detail else "unknown error"
                _log(
                    f"[{done_all}/{total} ({100.0 * done_all / total:5.1f}%) | "
                    f"ok={n_ok} fail={n_fail} skip={skipped}] "
                    f"FAIL {job.sim}/snapshot_{job.snap_num:03d}.hdf5 ({dt:.1f}s): {short_err}"
                )
                with log_lock:
                    with tsv_log.open("a") as tf:
                        clean = short_err.replace("\t", " ")
                        tf.write(
                            f"{_now()}\t{job.sim}\t{job.snap_num:03d}\tFAIL\t{dt:.1f}\t0\t{clean}\n"
                        )
                    with fail_log.open("a") as ff:
                        ff.write(
                            f"=== [{_now()}] FAIL {job.sim}/output_{job.snap_num:05d} "
                            f"-> {job.dst_file} ({dt:.1f}s) ===\n{detail}\n\n"
                        )

    wall_total = time.monotonic() - t_start
    _log(
        f"Finished batch: ok={n_ok}, fail={n_fail}, skipped={skipped}, "
        f"total={total}, wall={_fmt_duration(wall_total)}"
    )
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
