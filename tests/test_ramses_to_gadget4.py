"""Contained feature tests for ``ramses_to_gadget4`` (synthetic data only, fast)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import unyt as u
import yt
from yt.config import ytcfg
from yt.utilities.cosmology import Cosmology

from ramses_to_gadget4.cli import main as cli_main
from ramses_to_gadget4.converter import ConversionConfig, convert_loaded_dataset
from ramses_to_gadget4.gadget4 import verify_gadget4_snapshot
from ramses_to_gadget4.ids import resolve_unique_ids
from ramses_to_gadget4.ramses import (
    VINTERGATAN_EXTRA_FIELDS,
    configure_yt_ramses_particles,
    inspect_ramses_output,
)
from ramses_to_gadget4.units import ASPLUND_FE_COEFF, ASPLUND_O_COEFF


class _SyntheticContainer:
    """Minimal dict-backed stand-in for ``ds.all_data()`` returning ``unyt_array``s."""

    def __init__(self, fields: dict[tuple[str, str], u.unyt_array]) -> None:
        self._fields = fields

    def __getitem__(self, key: tuple[str, str]) -> u.unyt_array:
        return self._fields[key]


class _SyntheticRamsesDataset:
    """Minimal stand-in for a loaded yt ``RAMSESDataset`` with real ``unyt`` & ``Cosmology``."""

    def __init__(
        self,
        *,
        fields: dict[tuple[str, str], u.unyt_array],
        is_cosmo: bool = True,
        a: float = 0.43,
        h: float = 0.6727,
        omega_m: float = 0.3139,
        omega_l: float = 0.6861,
        omega_b: float = 0.045,
        box_ckpc_h: float = 50_000.0,
    ) -> None:
        self.cosmological_simulation = is_cosmo
        self.hubble_constant = h if is_cosmo else 0.0
        self.omega_matter = omega_m if is_cosmo else 0.0
        self.omega_lambda = omega_l if is_cosmo else 0.0
        self.current_redshift = (1.0 / a - 1.0) if is_cosmo else 0.0
        self.use_conformal_time = is_cosmo

        self._reg = u.UnitRegistry()
        kpc_in_m = float((1.0 * u.kpc).to("m").value)
        msun_in_kg = float((1.0 * u.Msun).to("kg").value)
        if is_cosmo:
            self.cosmology = Cosmology(
                hubble_constant=h, omega_matter=omega_m, omega_lambda=omega_l
            )
            self.current_time = self.cosmology.t_from_a(a).to("Gyr")
            self._reg.add("h", h, u.dimensions.dimensionless)
            self._reg.add("a", a, u.dimensions.dimensionless)
            self._reg.add("cmcm", a * 1.0e-2, u.dimensions.length)
            self._reg.add("kpccm", a * kpc_in_m, u.dimensions.length)
            self._reg.add("Mpccm", a * 1.0e3 * kpc_in_m, u.dimensions.length)
            box_phys_kpc = box_ckpc_h * a / h
        else:
            self.cosmology = None
            self.current_time = u.unyt_quantity(1.5, "Gyr")
            box_phys_kpc = box_ckpc_h

        # Register realistic RAMSES code units in SI base units (m, kg, s) matching unyt MKS.
        self._reg.add("code_length", box_phys_kpc * kpc_in_m, u.dimensions.length)
        self._reg.add("code_mass", 1.0e15 * msun_in_kg, u.dimensions.mass)
        self._reg.add("code_velocity", 500.0e3, u.dimensions.velocity)
        self._reg.add("code_time", 1.0e17, u.dimensions.time)

        self.domain_width = self.arr([box_phys_kpc] * 3, "kpc")
        self.parameters = {
            "aexp": a if is_cosmo else 1.0,
            "time": -1.4685 if is_cosmo else 1.5,
            "omega_b": omega_b if is_cosmo else 0.0,
            "omega_m": omega_m if is_cosmo else 0.0,
            "omega_l": omega_l if is_cosmo else 0.0,
            "H0": (100.0 * h) if is_cosmo else 1.0,
        }
        self._container = _SyntheticContainer(fields)
        self.field_list = list(fields.keys())
        self.derived_field_list: list[tuple[str, str]] = []

    def arr(self, values, unit_str: str) -> u.unyt_array:
        return u.unyt_array(values, unit_str, registry=self._reg)

    def all_data(self) -> _SyntheticContainer:
        return self._container


def _make_vintergatan_fixture(tmp_path: Path):
    """Build synthetic VINTERGATAN metadata files and a matching 60-particle dataset."""
    out_dir = tmp_path / "output_00060"
    out_dir.mkdir()
    (out_dir / "info_00060.txt").write_text("ncpu = 1\n")
    (out_dir / "birth_00060.out00001").write_bytes(b"")
    (out_dir / "makefile.txt").write_text(
        "# commented line\nFFLAGS = -cpp -DLONGINT -DOUTPUT_PARTICLE_POTENTIAL\n"
    )
    (out_dir / "compilation.txt").write_text(
        "compile date = 04/13/21-20:42:46\n"
        "patch dir = ../patch/cosmo_prace/\n"
        "last commit = fb976b0a46a7188a683c1de75c2fbddfdd6dc04e\n"
    )

    n_hi, n_lo1, n_lo2, n_star = 30, 10, 5, 15
    n_dm = n_hi + n_lo1 + n_lo2
    n_tot = n_dm + n_star
    (out_dir / "header_00060.txt").write_text(
        " Total number of particles\n"
        f" {n_tot}\n"
        " Total number of dark matter particles\n"
        f" {n_dm}\n"
        " Total number of star particles\n"
        f" {n_star}\n"
        " Total number of sink particles\n"
        " 0\n"
        " Particle fields\n"
        "pos vel mass iord level phi tform metal birthmass kick metal_ox custom_tag\n"
    )

    a, h, box_ckpc_h = 0.43, 0.6727, 50_000.0
    cosmo = Cosmology(hubble_constant=h, omega_matter=0.3139, omega_lambda=0.6861)
    rng = np.random.default_rng(42)

    # Deliberately overlap star IDs (1..n_star) with DM IDs (0..n_dm-1), matching VINTERGATAN
    # (where boundary DM includes id=0 and zoom levels have non-contiguous ID ranges).
    dm_ids = np.concatenate(
        [
            np.arange(1000, 1000 + n_hi, dtype=np.int64),
            np.arange(0, n_lo1 + n_lo2, dtype=np.int64),
        ]
    )
    star_ids = np.arange(1, n_star + 1, dtype=np.int64)
    ids = np.concatenate([dm_ids, star_ids])

    m_hi = 3.5e4
    masses_msun = np.concatenate(
        [
            np.full(n_hi, m_hi),
            np.full(n_lo1, 8.0 * m_hi),
            np.full(n_lo2, 64.0 * m_hi),
            rng.uniform(7.0e3, 1.0e4, n_star),
        ]
    )
    levels = np.concatenate(
        [
            np.full(n_hi, 12, dtype=np.int32),
            np.full(n_lo1, 10, dtype=np.int32),
            np.full(n_lo2, 9, dtype=np.int32),
            np.full(n_star, 16, dtype=np.int32),
        ]
    )

    # Positions in comoving kpc/h, with particle 0 right at the upper periodic boundary.
    pos_ckpc_h = rng.uniform(0.0, box_ckpc_h, (n_tot, 3))
    pos_ckpc_h[0] = [box_ckpc_h - 1e-9, 0.0, box_ckpc_h]
    pos_phys_kpc = pos_ckpc_h * (a / h)

    vel_kms = rng.normal(0.0, 150.0, (n_tot, 3))

    # Build dataset container first to access its unit registry.
    ds = _SyntheticRamsesDataset(
        fields={}, is_cosmo=True, a=a, h=h, box_ckpc_h=box_ckpc_h
    )

    # Potential stored dimensionless in code_velocity**2 (negative inside halos).
    phi_phys_kms2 = -rng.uniform(1.0e4, 5.0e4, n_tot)
    phi_code = ds.arr(phi_phys_kms2, "km**2/s**2").to("code_velocity**2").value

    # Star formation scale factors -> cosmic birth times -> check inversion round-trip.
    true_a_form = np.linspace(0.12, 0.42, n_star)
    star_birth_gyr = np.asarray(cosmo.t_from_a(true_a_form).to("Gyr").value, dtype=np.float64)
    birth_time_gyr = np.concatenate([np.zeros(n_dm), star_birth_gyr])
    conformal_bt = np.concatenate([np.zeros(n_dm), np.linspace(-3.5, -1.5, n_star)])

    fe = np.concatenate([np.zeros(n_dm), rng.uniform(1e-5, 2e-3, n_star)])
    ox = np.concatenate([np.zeros(n_dm), rng.uniform(1e-4, 8e-3, n_star)])
    birth_mass_msun = np.concatenate([np.zeros(n_dm), rng.uniform(1.0e4, 1.2e4, n_star)])
    birth_mass_code = ds.arr(birth_mass_msun, "Msun").to("code_mass").value
    kick = np.concatenate([np.zeros(n_dm), rng.uniform(0.0, 2.0, n_star)])
    custom_tag = np.concatenate([np.zeros(n_dm), np.arange(1, n_star + 1, dtype=np.float64)])

    fields = {
        ("io", "particle_identity"): ds.arr(ids, ""),
        ("io", "particle_mass"): ds.arr(masses_msun, "Msun"),
        ("io", "particle_refinement_level"): ds.arr(levels, ""),
        ("io", "particle_position_x"): ds.arr(pos_phys_kpc[:, 0], "kpc"),
        ("io", "particle_position_y"): ds.arr(pos_phys_kpc[:, 1], "kpc"),
        ("io", "particle_position_z"): ds.arr(pos_phys_kpc[:, 2], "kpc"),
        ("io", "particle_velocity_x"): ds.arr(vel_kms[:, 0], "km/s"),
        ("io", "particle_velocity_y"): ds.arr(vel_kms[:, 1], "km/s"),
        ("io", "particle_velocity_z"): ds.arr(vel_kms[:, 2], "km/s"),
        ("io", "particle_potential"): ds.arr(phi_code, ""),
        ("io", "particle_birth_time"): ds.arr(birth_time_gyr, "Gyr"),
        ("io", "conformal_birth_time"): ds.arr(conformal_bt, ""),
        ("io", "particle_iron"): ds.arr(fe, ""),
        ("io", "particle_birth_mass"): ds.arr(birth_mass_code, ""),
        ("io", "particle_kick"): ds.arr(kick, ""),
        ("io", "particle_oxygen"): ds.arr(ox, ""),
        ("io", "particle_custom_tag"): ds.arr(custom_tag, ""),
    }
    ds._container = _SyntheticContainer(fields)
    ds.field_list = list(fields.keys())

    truth = {
        "n_hi": n_hi,
        "n_lo": n_lo1 + n_lo2,
        "n_star": n_star,
        "a": a,
        "h": h,
        "box_ckpc_h": box_ckpc_h,
        "masses_msun": masses_msun,
        "pos_phys_kpc": pos_phys_kpc,
        "vel_kms": vel_kms,
        "phi_phys_kms2": phi_phys_kms2,
        "true_a_form": true_a_form,
        "star_birth_gyr": star_birth_gyr,
        "fe_star": fe[n_dm:],
        "ox_star": ox[n_dm:],
        "birth_mass_msun_star": birth_mass_msun[n_dm:],
    }
    return out_dir, ds, truth


def test_ytcfg_runtime_override_sets_int64_and_restores():
    """Runtime ytcfg configures particle_identity='q' on unpatched yt and cleans up."""
    from yt.frontends.ramses.particle_handlers import DefaultParticleFileHandler

    had_before = ytcfg.has_section("ramses-particles")
    with configure_yt_ramses_particles("q"):
        assert ytcfg.has_section("ramses-particles")
        cfg_text = ytcfg.get("ramses-particles", "fields")
        parsed = [
            tuple(tok.strip() for tok in line.split(","))
            for line in cfg_text.splitlines()
            if line.strip()
        ]
        assert ("particle_identity", "q") in parsed
        assert DefaultParticleFileHandler.config_field == "ramses-particles"
    assert ytcfg.has_section("ramses-particles") == had_before


def test_vintergatan_full_pipeline_and_yt_roundtrip(tmp_path):
    """Full VINTERGATAN feature test: inspect, convert, verify, and reload with yt.load."""
    out_dir, ds, truth = _make_vintergatan_fixture(tmp_path)

    meta = inspect_ramses_output(out_dir)
    assert meta.id_dtype == "q"
    assert meta.has_birth_files is True
    assert meta.has_part_descriptor is False
    assert meta.expected_counts == {"total": 60, "dm": 45, "star": 15, "sink": 0}
    assert meta.extra_particle_fields == [*VINTERGATAN_EXTRA_FIELDS, ("particle_custom_tag", "d")]

    hdf5_out = tmp_path / "snapshot_00060.hdf5"
    res = convert_loaded_dataset(ds, meta, hdf5_out, ConversionConfig(verify=True))
    expected_star_offset = 1000 + truth["n_hi"] - 1
    assert res["numpart"] == [0, truth["n_hi"], truth["n_lo"], 0, truth["n_star"], 0]
    assert res["dm_id_offset"] == 0
    assert res["star_id_offset"] == expected_star_offset
    assert res["box_size"] == pytest.approx(truth["box_ckpc_h"], rel=1e-5)

    with h5py.File(hdf5_out, "r") as hf:
        # GADGET-4 default MassTable vs. Masses rule.
        mtab = hf["Header"].attrs["MassTable"]
        assert mtab[1] > 0.0 and "Masses" not in hf["PartType1"]
        assert mtab[2] == 0.0 and "Masses" in hf["PartType2"]
        assert mtab[4] == 0.0 and "Masses" in hf["PartType4"]

        # Coordinates & Velocities are always float64; other float fields default to float32.
        assert hf["PartType1/Coordinates"].dtype == np.float64
        assert hf["PartType1/Velocities"].dtype == np.float64
        assert hf["PartType4/Coordinates"].dtype == np.float64
        assert hf["PartType4/Velocities"].dtype == np.float64
        assert hf["PartType2/Masses"].dtype == np.float32
        assert hf["PartType4/Masses"].dtype == np.float32
        assert hf["PartType1/Potential"].dtype == np.float32
        assert hf["Header"].attrs["Flag_DoublePrecision"] == 0
        assert "OUTPUT_IN_DOUBLEPRECISION" not in hf["Config"].attrs
        assert "STARFORMATION" not in hf["Config"].attrs
        assert hf["Config"].attrs["IDS_64BIT"] == b""
        assert hf["Config"].attrs["POSITIONS_IN_64BIT"] == b""
        assert res["verification"]["coord_max_multiplicity"] == 1
        assert res["verification"]["coord_duplicate_particles"] == 0
        assert "OriginalParticleIDs" not in hf["PartType1"]
        assert "OriginalParticleIDs" not in hf["PartType2"]
        assert "OriginalParticleIDs" not in hf["PartType4"]
        assert int(hf["ConversionMetadata"].attrs["ParticleIDOffset_DM"]) == 0
        assert int(hf["ConversionMetadata"].attrs["ParticleIDOffset_Stars"]) == expected_star_offset
        np.testing.assert_array_equal(
            hf["PartType1/ParticleIDs"][:],
            np.arange(1000, 1000 + truth["n_hi"], dtype=np.uint64),
        )
        np.testing.assert_array_equal(
            hf["PartType2/ParticleIDs"][:],
            np.arange(0, truth["n_lo"], dtype=np.uint64),
        )
        star_off = hf["ConversionMetadata"].attrs["ParticleIDOffset_Stars"]
        np.testing.assert_array_equal(
            hf["PartType4/ParticleIDs"][:] - star_off,
            np.arange(1, truth["n_star"] + 1, dtype=np.uint64),
        )

        # Verify physics: velocity / sqrt(a), Potential = a * Phi_phys, a_form, Z, and extras.
        np.testing.assert_allclose(
            hf["PartType4/Velocities"][:],
            truth["vel_kms"][45:] / np.sqrt(truth["a"]),
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            hf["PartType1/Potential"][:],
            truth["a"] * truth["phi_phys_kms2"][:30],
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            hf["PartType4/StellarFormationTime"][:], truth["true_a_form"], rtol=1e-4
        )
        expected_z = ASPLUND_O_COEFF * truth["ox_star"] + ASPLUND_FE_COEFF * truth["fe_star"]
        np.testing.assert_allclose(hf["PartType4/Metallicity"][:], expected_z, rtol=1e-5)
        np.testing.assert_allclose(
            hf["PartType4/InitialMass"][:],
            truth["birth_mass_msun_star"] * truth["h"] / 1e10,
            rtol=1e-5,
        )
        assert {"BirthTimeGyr", "ConformalBirthTime", "IronMassFraction", "OxygenMassFraction",
                "Kick", "RefinementLevel", "CustomTag"} <= set(hf["PartType4"].keys())
        assert "CustomTag" not in hf["PartType1"]  # zero on DM -> star-only

    # Real round-trip through yt's GadgetHDF5Dataset frontend (no unit_base override needed).
    ds_g4 = yt.load(str(hdf5_out))
    assert ds_g4.dataset_type == "gadget_hdf5"
    assert ds_g4.current_redshift == pytest.approx(1.0 / truth["a"] - 1.0, rel=1e-5)
    assert ds_g4.omega_matter == pytest.approx(0.3139, rel=1e-5)
    assert ds_g4.hubble_constant == pytest.approx(truth["h"], rel=1e-5)

    ad_g4 = ds_g4.all_data()
    np.testing.assert_allclose(
        ad_g4["PartType4", "particle_position"].to("kpc").value,
        truth["pos_phys_kpc"][45:],
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        ad_g4["PartType4", "particle_mass"].to("Msun").value,
        truth["masses_msun"][45:],
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        ad_g4["PartType4", "particle_velocity"].to("km/s").value,
        truth["vel_kms"][45:],
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        ad_g4["PartType1", "particle_mass"].to("Msun").value,
        truth["masses_msun"][:30],
        rtol=1e-4,
    )


def test_modern_family_uniform_dm_double_precision_and_gzip(tmp_path):
    """Modern RAMSES (particle_family + descriptor), uniform DM, float64, gzip, explicit masses."""
    out_dir = tmp_path / "output_00010"
    out_dir.mkdir()
    (out_dir / "info_00010.txt").write_text("ncpu = 1\n")
    (out_dir / "part_file_descriptor.txt").write_text("# version: 1\n")

    meta = inspect_ramses_output(out_dir)
    assert meta.has_part_descriptor is True
    assert meta.extra_particle_fields is None

    # 12 DM (family=1), 6 stars (family=2), 2 tracers (family=0 -> skipped). Non-overlapping IDs.
    a, h = 0.5, 0.7
    ds = _SyntheticRamsesDataset(fields={}, is_cosmo=True, a=a, h=h, box_ckpc_h=10_000.0)
    n = 20
    family = np.array([1] * 12 + [2] * 6 + [0] * 2, dtype=np.int32)
    ids = np.arange(100, 100 + n, dtype=np.int64)
    masses = np.array([1.0e6] * 12 + [2.0e4] * 6 + [0.0] * 2)
    pos = np.linspace(100.0, 2000.0, n * 3).reshape(n, 3)
    vel = np.linspace(-50.0, 50.0, n * 3).reshape(n, 3)
    met = np.array([0.0] * 12 + [0.015] * 6 + [0.0] * 2)
    bt = np.array([0.0] * 12 + [3.0] * 6 + [0.0] * 2)

    fields = {
        ("io", "particle_family"): ds.arr(family, ""),
        ("io", "particle_identity"): ds.arr(ids, ""),
        ("io", "particle_mass"): ds.arr(masses, "Msun"),
        ("io", "particle_position_x"): ds.arr(pos[:, 0], "kpc"),
        ("io", "particle_position_y"): ds.arr(pos[:, 1], "kpc"),
        ("io", "particle_position_z"): ds.arr(pos[:, 2], "kpc"),
        ("io", "particle_velocity_x"): ds.arr(vel[:, 0], "km/s"),
        ("io", "particle_velocity_y"): ds.arr(vel[:, 1], "km/s"),
        ("io", "particle_velocity_z"): ds.arr(vel[:, 2], "km/s"),
        ("io", "particle_metallicity"): ds.arr(met, ""),
        ("io", "particle_birth_time"): ds.arr(bt, "Gyr"),
    }
    ds._container = _SyntheticContainer(fields)
    ds.field_list = list(fields.keys())

    out_h5 = tmp_path / "modern_f64_gzip.hdf5"
    cfg = ConversionConfig(
        double_precision=True,
        compression="gzip",
        write_parttype1_masses=True,
        verify=True,
    )
    res = convert_loaded_dataset(ds, meta, out_h5, cfg)
    assert res["numpart"] == [0, 12, 0, 0, 6, 0]
    assert res["dm_id_offset"] == 0
    assert res["star_id_offset"] == 111

    with h5py.File(out_h5, "r") as hf:
        assert "PartType2" not in hf
        assert hf["Header"].attrs["MassTable"][1] == 0.0
        assert hf["PartType1/Masses"].dtype == np.float64
        assert hf["PartType1/Coordinates"].compression == "gzip"
        assert hf["PartType1/Coordinates"].shuffle is True
        assert "OriginalParticleIDs" not in hf["PartType1"]
        assert "OriginalParticleIDs" not in hf["PartType4"]
        assert int(hf["ConversionMetadata"].attrs["ParticleIDOffset_Stars"]) == 111
        np.testing.assert_array_equal(
            hf["PartType4/ParticleIDs"][:],
            np.arange(112, 118, dtype=np.uint64) + np.uint64(111),
        )
        assert "OUTPUT_IN_DOUBLEPRECISION" in hf["Config"].attrs
        assert hf["Header"].attrs["Flag_DoublePrecision"] == 1
        np.testing.assert_allclose(hf["PartType4/Metallicity"][:], 0.015)


def test_non_cosmological_and_safety_guards(tmp_path):
    """Non-cosmological scaling (a=0, h=0), constant-ID guard, and header count mismatch guard."""
    out_dir = tmp_path / "output_00001"
    out_dir.mkdir()
    (out_dir / "info_00001.txt").write_text("ncpu = 1\n")
    meta = inspect_ramses_output(out_dir)

    ds = _SyntheticRamsesDataset(fields={}, is_cosmo=False, box_ckpc_h=500.0)
    n = 10
    fields = {
        ("io", "particle_identity"): ds.arr(np.arange(1, n + 1, dtype=np.int64), ""),
        ("io", "particle_mass"): ds.arr(np.full(n, 1.0e5), "Msun"),
        ("io", "particle_position_x"): ds.arr(np.linspace(10.0, 400.0, n), "kpc"),
        ("io", "particle_position_y"): ds.arr(np.linspace(20.0, 410.0, n), "kpc"),
        ("io", "particle_position_z"): ds.arr(np.linspace(30.0, 420.0, n), "kpc"),
        ("io", "particle_velocity_x"): ds.arr(np.full(n, 50.0), "km/s"),
        ("io", "particle_velocity_y"): ds.arr(np.zeros(n), "km/s"),
        ("io", "particle_velocity_z"): ds.arr(np.zeros(n), "km/s"),
    }
    ds._container = _SyntheticContainer(fields)
    ds.field_list = list(fields.keys())

    out_h5 = tmp_path / "noncosmo.hdf5"
    convert_loaded_dataset(ds, meta, out_h5, ConversionConfig(verify=True))
    with h5py.File(out_h5, "r") as hf:
        assert hf["Parameters"].attrs["ComovingIntegrationOn"] == 0
        assert hf["PartType1/Coordinates"].attrs["a_scaling"] == 0.0
        assert hf["PartType1/Coordinates"].attrs["h_scaling"] == 0.0
        np.testing.assert_allclose(hf["PartType1/Velocities"][:, 0], 50.0)

    # Guard 1: constant/zeroed IDs (broken int32 iord read) must fail loudly.
    bad_fields = dict(fields)
    bad_fields[("io", "particle_identity")] = ds.arr(np.zeros(n, dtype=np.int64), "")
    ds._container = _SyntheticContainer(bad_fields)
    with pytest.raises(RuntimeError, match="identical particle IDs"):
        convert_loaded_dataset(ds, meta, tmp_path / "bad_ids.hdf5")

    # Guard 2: header count mismatch must fail in strict mode.
    ds._container = _SyntheticContainer(fields)
    (out_dir / "header_00001.txt").write_text(
        "Total number of particles\n999\n"
        "Total number of dark matter particles\n999\n"
        "Total number of star particles\n0\n"
    )
    meta_bad = inspect_ramses_output(out_dir)
    with pytest.raises(ValueError, match="DM count mismatch"):
        convert_loaded_dataset(ds, meta_bad, tmp_path / "bad_counts.hdf5")

    # Guard 3: duplicate 3D Coordinates must fail verify_gadget4_snapshot (GADGET-4 tree safety).
    dup_h5 = tmp_path / "dup_coords.hdf5"
    bad_pos_fields = dict(fields)
    x_dup = np.linspace(10.0, 400.0, n)
    y_dup = np.linspace(20.0, 410.0, n)
    z_dup = np.linspace(30.0, 420.0, n)
    x_dup[1], y_dup[1], z_dup[1] = x_dup[0], y_dup[0], z_dup[0]
    bad_pos_fields[("io", "particle_position_x")] = ds.arr(x_dup, "kpc")
    bad_pos_fields[("io", "particle_position_y")] = ds.arr(y_dup, "kpc")
    bad_pos_fields[("io", "particle_position_z")] = ds.arr(z_dup, "kpc")
    ds._container = _SyntheticContainer(bad_pos_fields)
    with pytest.raises(AssertionError, match="Duplicate 3D Coordinates"):
        convert_loaded_dataset(ds, meta, dup_h5, ConversionConfig(verify=True))

    # Star-only and DM-only snapshots follow the exact same unconditional offset rule.
    empty = np.array([], dtype=np.int64)
    dm_only = resolve_unique_ids(np.array([5, 10]), np.array([0, 2]), empty)
    assert dm_only.dm_offset == 0 and dm_only.star_offset == 10
    star_only = resolve_unique_ids(empty, empty, np.array([1, 2, 3]))
    assert star_only.dm_offset == 0 and star_only.star_offset == 0
    np.testing.assert_array_equal(star_only.stars, np.array([1, 2, 3], dtype=np.uint64))


def test_cli_single_and_batch_modes(tmp_path, monkeypatch):
    """CLI supports both single (-o) and batch (--out-dir) execution with --verify."""
    out_dir, ds, _ = _make_vintergatan_fixture(tmp_path)
    monkeypatch.setattr("ramses_to_gadget4.converter.load_ramses_dataset", lambda _meta: ds)

    single_out = tmp_path / "single.hdf5"
    assert cli_main([str(out_dir), "-o", str(single_out), "--verify"]) == 0
    assert verify_gadget4_snapshot(single_out)["numpart_total"] == [0, 30, 15, 0, 15, 0]

    batch_dir = tmp_path / "batch_out"
    assert cli_main([str(out_dir), "--out-dir", str(batch_dir), "--verify"]) == 0
    assert (batch_dir / "snapshot_00060.hdf5").is_file()

    # High-res DM only (+ stars): omits PartType2 cleanly and passes verification + yt.load().
    hr_out = tmp_path / "highres_only.hdf5"
    assert cli_main([str(out_dir), "-o", str(hr_out), "--highres-dm-only", "--verify"]) == 0
    v_hr = verify_gadget4_snapshot(hr_out)
    assert v_hr["numpart_total"] == [0, 30, 0, 0, 15, 0]
    with h5py.File(hr_out, "r") as hf:
        assert "PartType2" not in hf
        assert hf["Header"].attrs["MassTable"][1] > 0.0
        assert hf["Header"].attrs["MassTable"][2] == 0.0
        assert int(hf["ConversionMetadata"].attrs["HighResDMOnly"]) == 1
        assert int(hf["ConversionMetadata"].attrs["OmittedLowResDMCount"]) == 15
        assert int(hf["ConversionMetadata"].attrs["ParticleIDOffset_Stars"]) == 1029
        np.testing.assert_array_equal(
            hf["ConversionMetadata"].attrs["DMCountsPerLevel"], np.array([30], dtype=np.uint64)
        )
    ds_hr = yt.load(str(hr_out))
    assert ds_hr.dataset_type == "gadget_hdf5"
    assert ds_hr.particle_type_counts["PartType1"] == 30
    assert ds_hr.particle_type_counts["PartType2"] == 0
    assert ds_hr.particle_type_counts["PartType4"] == 15


def test_tng_and_auriga_schema_flags_and_yt_arepo_roundtrip(tmp_path, monkeypatch):
    """--tng and --auriga emit AREPO-GFM star fields, /Header units, and load via yt Arepo."""
    out_dir, ds, truth = _make_vintergatan_fixture(tmp_path)
    monkeypatch.setattr("ramses_to_gadget4.converter.load_ramses_dataset", lambda _meta: ds)

    # 1. --tng: kpc/h default + GFM_* star dataset names + VORONOI + /Header unit attrs.
    tng_out = tmp_path / "snap_tng.hdf5"
    assert cli_main([str(out_dir), "-o", str(tng_out), "--tng", "--verify"]) == 0
    with h5py.File(tng_out, "r") as hf:
        assert hf["ConversionMetadata"].attrs["OutputSchema"] == "tng"
        assert hf["Config"].attrs["VORONOI"] == b""
        assert hf["Header"].attrs["UnitLength_in_cm"] == pytest.approx(3.085678e21)
        assert hf["Header"].attrs["BoxSize"] == pytest.approx(truth["box_ckpc_h"], rel=1e-5)
        assert hf["Parameters"].attrs["Hubble"] == pytest.approx(0.1, rel=1e-5)
        assert {
            "GFM_StellarFormationTime",
            "GFM_Metallicity",
            "GFM_InitialMass",
        } <= set(hf["PartType4"].keys())
        assert "StellarFormationTime" not in hf["PartType4"]
        assert "Metallicity" not in hf["PartType4"]
        assert "InitialMass" not in hf["PartType4"]

    ds_tng = yt.load(str(tng_out))
    assert ds_tng.dataset_type == "arepo_hdf5"
    ad_tng = ds_tng.all_data()
    np.testing.assert_allclose(
        ad_tng["PartType4", "particle_position"].to("kpc").value,
        truth["pos_phys_kpc"][45:],
        rtol=1e-5,
    )
    expected_z = ASPLUND_O_COEFF * truth["ox_star"] + ASPLUND_FE_COEFF * truth["fe_star"]
    np.testing.assert_allclose(ad_tng["PartType4", "metallicity"].value, expected_z, rtol=1e-5)

    # 2. --auriga: Mpc/h default (Hubble=100) + GFM_* names; yt auto-reads Mpc/h with no unit_base.
    auriga_out = tmp_path / "snap_auriga.hdf5"
    assert cli_main([str(out_dir), "-o", str(auriga_out), "--auriga", "--verify"]) == 0
    with h5py.File(auriga_out, "r") as hf:
        assert hf["ConversionMetadata"].attrs["OutputSchema"] == "auriga"
        assert hf["Config"].attrs["VORONOI"] == b""
        assert hf["Header"].attrs["UnitLength_in_cm"] == pytest.approx(3.085678e24)
        assert hf["Header"].attrs["BoxSize"] == pytest.approx(
            truth["box_ckpc_h"] / 1000.0, rel=1e-5
        )
        assert hf["Parameters"].attrs["Hubble"] == pytest.approx(100.0, rel=1e-5)
        assert {
            "GFM_StellarFormationTime",
            "GFM_Metallicity",
            "GFM_InitialMass",
        } <= set(hf["PartType4"].keys())

    ds_aur = yt.load(str(auriga_out))
    assert ds_aur.dataset_type == "arepo_hdf5"
    ad_aur = ds_aur.all_data()
    np.testing.assert_allclose(
        ad_aur["PartType4", "particle_position"].to("kpc").value,
        truth["pos_phys_kpc"][45:],
        rtol=1e-5,
    )
    # ArepoHDF5Dataset reads UnitMass_in_g=1.989e43 directly from /Header, which differs
    # from unyt's IAU Msun (1.988416e33 g) by 2.94e-4.
    np.testing.assert_allclose(
        ad_aur["PartType4", "particle_mass"].to("Msun").value,
        truth["masses_msun"][45:],
        rtol=5e-4,
    )

    # 3. Explicit --length-unit kpc overrides --auriga's Mpc default.
    auriga_kpc = tmp_path / "snap_auriga_kpc.hdf5"
    assert (
        cli_main(
            [str(out_dir), "-o", str(auriga_kpc), "--auriga", "--length-unit", "kpc", "--verify"]
        )
        == 0
    )
    with h5py.File(auriga_kpc, "r") as hf:
        assert hf["Header"].attrs["UnitLength_in_cm"] == pytest.approx(3.085678e21)
        assert hf["Header"].attrs["BoxSize"] == pytest.approx(truth["box_ckpc_h"], rel=1e-5)
