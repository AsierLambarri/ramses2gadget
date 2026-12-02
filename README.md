# `ramses_to_gadget4`

Convert full-box cosmological **RAMSES** snapshots into strictly compliant **GADGET-4 HDF5 (`SnapFormat = 3`)** files using `yt`, ready for **FOF / SUBFIND** and GADGET-4–based post-processing.

Currently targets **N-body particles**: high-resolution dark matter (`PartType1`), low-resolution boundary dark matter (`PartType2`), and stars (`PartType4`).

---

## Highlights

- **Stock `yt`, zero patching:** configures 64-bit RAMSES `particle_identity` (`-DLONGINT`) at runtime via `ytcfg`.
- **Subfind-safe precision:** `Coordinates` and `Velocities` are always written in `float64` (preventing `float32` coordinate collisions in dense zoom regions), with optional `--double-precision` for all remaining float datasets.
- **Native GADGET-4 layout & units:** `/Header`, `/Parameters`, `/Config` (`IDS_64BIT`, `POSITIONS_IN_64BIT`), per-dataset scaling attributes (`a_scaling`, `h_scaling`, `*_scaling`, `to_cgs`), uniform `MassTable[1]` for hi-res DM, and `Masses` for variable boundary DM and stars.
- **Snapshot-invariant IDs:** DM particles (`PartType1` & `PartType2`) keep their raw RAMSES IDs verbatim; stars (`PartType4`) are shifted unconditionally by `star_offset = max(dm_ids)` (documented in `/ConversionMetadata`).
- **Full extra-field preservation:** converts and preserves `Potential`, `StellarFormationTime` ($a_{\rm form}$), `Metallicity` (Asplund 2009 $Z$), `InitialMass`, `RefinementLevel`, `BirthTimeGyr`, `ConformalBirthTime`, `IronMassFraction`, `OxygenMassFraction`, `Kick`, and any additional on-disk N-body fields.
- **Built-in verification (`--verify`):** checks HDF5 structure, `MassTable` mutual exclusion, periodic bounds, finite values, global `ParticleID` uniqueness, and global 3D coordinate uniqueness.

---

## Installation

Recommended with a dedicated Python 3.12 conda environment:

```bash
conda create -n ramses_to_gadget4 python=3.12 numpy scipy f90nml h5py yt pytest ruff -c conda-forge
conda activate ramses_to_gadget4
pip install --no-build-isolation --no-deps -e .
```

---

## Usage

Convert a single snapshot with post-write compliance verification:

```bash
ramses-to-gadget4 /path/to/output_00185 -o snapshot_00185.hdf5 --verify
```

Batch-convert multiple snapshots (optionally with gzip compression or full `float64`):

```bash
ramses-to-gadget4 /path/to/output_00180 /path/to/output_00185 \
    --out-dir ./gadget4_snaps --compression gzip --verify
```

Run `ramses-to-gadget4 --help` for all options (`--highres-dm-only`, `--tng`, `--auriga`, `--length-unit`, `--double-precision`, `--write-parttype1-masses`, `--id-dtype`, `--no-strict-counts`).

### AREPO / IllustrisTNG / Auriga Compatibility

- **`--tng`**: writes IllustrisTNG / AREPO-GFM stellar dataset names (`GFM_StellarFormationTime`, `GFM_Metallicity`, `GFM_InitialMass`), mirrors base unit attributes onto `/Header`, and sets `VORONOI` in `/Config` (default `kpc/h`).
- **`--auriga`**: same AREPO-GFM conventions with Auriga's default **`Mpc/h`** length unit (`Hubble = 100.0`; overridable with `--length-unit kpc`). Both modes dispatch cleanly to `yt`'s `ArepoHDF5Dataset`.

---

## Output Conventions

| Aspect | Convention |
|---|---|
| **Units** | GADGET-4 default: `1 kpc/h` comoving (`--length-unit Mpc` supported), `1e10 Msun/h`, `1 km/s`, `Hubble = 0.1` |
| **Cosmological scalings** | `Coordinates` in `[0, BoxSize)` (`kpccm/h`), `Velocities` $= v_{\rm pec}/\sqrt{a}$, `Potential` $= a\,\Phi_{\rm phys}$, `StellarFormationTime` $= a_{\rm form}$ |
| **Particle types** | `PartType1`: uniform hi-res DM (`MassTable[1] > 0`) · `PartType2`: multi-mass boundary DM · `PartType4`: stars |
| **Particle IDs (`uint64`)** | DM verbatim · Stars $= \mathrm{id}_{\rm RAMSES} + \max(\mathrm{id}_{\rm DM})$ · Recover raw star IDs via `PartType4/ParticleIDs - ConversionMetadata.attrs["ParticleIDOffset_Stars"]` |
| **Precision** | `Coordinates` & `Velocities`: always `float64` · Other floats: `float32` (`float64` with `--double-precision`) |

---

## Development & Tests

The test suite runs on contained synthetic data (no real simulation snapshots required):

```bash
ruff check src tests
pytest -v
```
