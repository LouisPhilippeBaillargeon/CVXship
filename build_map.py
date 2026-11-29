from __future__ import annotations

import argparse
import tomllib
import sys
from pathlib import Path
from types import SimpleNamespace

from lib.load_params import MapInfo, load_itinerary, load_ship
from lib.map_builder import MapBuilder
from lib.weather_interpolation import resolve_weather_files_from_toml
from lib import logging_utils as log


def _normalize_argv(argv: list[str]) -> list[str]:
    normalized = []
    for arg in argv:
        if arg.startswith(("--cases\\", "--cases/")):
            normalized.append("cases" + arg[len("--cases"):])
        else:
            normalized.append(arg)
    return normalized


def _parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Build or edit map artifacts for a CVXship case."
    )
    parser.add_argument(
        "case_path",
        nargs="?",
        type=Path,
        help="Case directory. Equivalent to --case.",
    )
    parser.add_argument(
        "--case",
        "--cases",
        dest="case",
        type=Path,
        help="Case directory containing map.toml and ship.toml.",
    )
    parser.add_argument(
        "--force-depth",
        action="store_true",
        help="Fetch and rebuild depth_grid.csv even if it already exists.",
    )
    parser.add_argument(
        "--force-nav",
        action="store_true",
        help="Rebuild navigability_map.npy even if it already exists.",
    )
    parser.add_argument(
        "--no-import-existing",
        action="store_true",
        help="Open the set editor without importing existing corners.csv/sets.csv.",
    )
    parser.add_argument(
        "--weather-overlay",
        action="store_true",
        help=(
            "Precompute and show itinerary-average currents, wind, and irradiance "
            "overlays in the set editor."
        ),
    )
    parser.add_argument(
        "--force-weather-overlay",
        action="store_true",
        help="Rebuild weather_overlay.npz even if its cache metadata is current.",
    )
    parser.add_argument(
        "--BIG",
        dest="text_size",
        action="store_const",
        const="big",
        default="default",
        help="Use larger map text for slide PDFs and hide port text annotations.",
    )
    args = parser.parse_args(_normalize_argv(sys.argv[1:] if argv is None else argv))
    if args.case is not None and args.case_path is not None:
        parser.error("provide the case directory either positionally or with --case, not both")
    if args.case is None and args.case_path is None:
        parser.error("provide a case directory with --case or as a positional argument")
    args.case = args.case or args.case_path
    if args.force_weather_overlay:
        args.weather_overlay = True
    del args.case_path
    return args


def main():
    args = _parse_args()
    case_dir = args.case.resolve()
    map_toml = case_dir / "map.toml"
    map_dir = case_dir / "map"

    if not case_dir.exists():
        raise FileNotFoundError(f"Case directory not found: {case_dir}")
    if not map_toml.exists():
        raise FileNotFoundError(f"Map config not found: {map_toml}")
    if not (case_dir / "ship.toml").exists():
        raise FileNotFoundError(f"Ship config not found: {case_dir / 'ship.toml'}")

    with open(map_toml, "rb") as f:
        data = tomllib.load(f)

    map_info = MapInfo(**data["params"])
    ship = load_ship(case_dir=case_dir)
    map_dir.mkdir(parents=True, exist_ok=True)
    log.configure_run_logging(
        debug_log_path=map_dir / "debug.log",
        warnings_errors_log_path=map_dir / "warnings_errors.log",
        console_log_path=map_dir / "console.log",
        console_verbose=False,
    )

    builder = MapBuilder(
        map_info=map_info,
        ship=ship,
        map_dir=map_dir,
    )
    weather_overlay = None

    log.progress("[MAP] Starting map build")
    log.progress("[MAP] case=%s", case_dir)
    log.progress("[MAP] artifacts=%s", map_dir)

    try:
        builder.fetch_or_load_depth(force=args.force_depth)
        builder.build_or_load_navigability(force=args.force_nav or builder.depth_rebuilt)
        map_shell = SimpleNamespace(info=map_info)
        itinerary = load_itinerary(map_shell, case_dir=case_dir)
        if args.weather_overlay:
            log.progress("[MAP] Preparing weather overlay")
            weather_files = resolve_weather_files_from_toml(case_dir)
            weather_overlay = builder.build_or_load_weather_overlay(
                itinerary=itinerary,
                weather_files=weather_files,
                force=args.force_weather_overlay,
            )
        builder.launch_set_editor(
            import_existing=not args.no_import_existing,
            weather_overlay=weather_overlay,
            itinerary=itinerary,
            text_size=args.text_size,
        )
    finally:
        log.shutdown_run_logging()


if __name__ == "__main__":
    main()
