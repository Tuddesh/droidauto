#!/usr/bin/env python3
"""Export face-down, two-color ArUco rod clips as aligned STL pairs."""

import argparse
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "gridfinity" / "aruko_square"))
from aruco_marker import ArucoMarker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ids",
        nargs=2,
        type=int,
        default=[5, 6],
        metavar="ID",
        help="DICT_4X4_50 IDs for the 15 mm and 20 mm clips (default: 5 6)",
    )
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "output")
    args = parser.parse_args()

    markers = [ArucoMarker(marker_id) for marker_id in args.ids]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for rod_diameter, marker in zip((15, 20), markers):
        prefix = f"rod_{rod_diameter}mm_aruco_{marker.marker_id:03d}"
        marker_bits = marker.to_openscad_array()
        for color in ("white", "black"):
            output_path = args.output_dir / f"{prefix}_{color}.stl"
            subprocess.run(
                [
                    "openscad",
                    "--hardwarnings",
                    "--export-format", "binstl",
                    "-o", str(output_path),
                    "-D", f"rod_diameter_mm={rod_diameter}",
                    "-D", f"marker_bits={marker_bits}",
                    "-D", f'output_part="{color}"',
                    str(SCRIPT_DIR / "aruco_rod_clip.scad"),
                ],
                check=True,
            )
            print(output_path, flush=True)


if __name__ == "__main__":
    main()
