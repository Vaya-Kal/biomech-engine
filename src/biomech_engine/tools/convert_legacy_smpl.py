"""Convert a licensed legacy SMPL pickle to plain NumPy values."""

import argparse
import pickle
import sys
import types
from pathlib import Path
from typing import Any


class LegacyChumpyArray:
    """Minimal pickle target for legacy ``chumpy.ch.Ch`` arrays."""


LegacyChumpyArray.__module__ = "chumpy.ch"


def _to_numpy(value: Any) -> Any:
    if isinstance(value, LegacyChumpyArray):
        return value.x
    if isinstance(value, dict):
        return {key: _to_numpy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_numpy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_numpy(item) for item in value)
    return value


def convert(source: Path, destination: Path) -> None:
    # Stand-in chumpy modules so the pickle loads without chumpy installed.
    chumpy_module = types.ModuleType("chumpy")
    chumpy_ch_module = types.ModuleType("chumpy.ch")
    chumpy_ch_module.Ch = LegacyChumpyArray
    chumpy_module.ch = chumpy_ch_module
    sys.modules["chumpy"] = chumpy_module
    sys.modules["chumpy.ch"] = chumpy_ch_module
    with source.open("rb") as source_file:
        model = pickle.load(source_file, encoding="latin1")

    with destination.open("wb") as destination_file:
        pickle.dump(_to_numpy(model), destination_file, protocol=4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)


if __name__ == "__main__":
    main()
