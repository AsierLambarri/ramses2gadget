"""Full-box RAMSES-to-GADGET-4 HDF5 N-body snapshot converter."""

from ramses_to_gadget4.converter import ConversionConfig, convert_loaded_dataset, convert_snapshot
from ramses_to_gadget4.gadget4 import CONVERTER_VERSION, verify_gadget4_snapshot
from ramses_to_gadget4.ramses import (
    VINTERGATAN_EXTRA_FIELDS,
    configure_yt_ramses_particles,
    inspect_ramses_output,
)
from ramses_to_gadget4.units import Gadget4Units

__version__ = CONVERTER_VERSION

__all__ = [
    "CONVERTER_VERSION",
    "ConversionConfig",
    "Gadget4Units",
    "VINTERGATAN_EXTRA_FIELDS",
    "configure_yt_ramses_particles",
    "convert_loaded_dataset",
    "convert_snapshot",
    "inspect_ramses_output",
    "verify_gadget4_snapshot",
]
