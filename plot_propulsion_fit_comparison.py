from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from lib import logging_utils as log
from lib.evaluation import compute_non_convex_cost_all_timesteps_nc_interpolated
from lib.experiment import (
    complete_run_results,
    create_run_context,
    load_case_cache_options,
    load_case_fit_range_options,
    load_case_output_options,
    load_case_run_options,
    mark_failed_if_running,
    update_manifest,
)
from lib.load_params import load_itinerary, load_map, load_ship, load_states
from lib.models import (
    BaseWindModel,
    CalmWaterModel,
    FitRange,
    GeneratorModel,
    PropulsionModel,
    load_obj,
    save_obj,
)
from lib.optimizer_names import SPACS, optimizer_display_label
from lib.optimizers import ShortestPath, ShortestPathConstantSpeedController, SavedPath
from lib.plotting import PLOT_TEXT_SIZE_CHOICES, normalize_plot_text_size
from lib.utils import _assert_finite, dx_dy_km
from lib.weather import weather_from_nc_file
from lib.weather_interpolation import prepare_nc_interp_source
from lib.weather_override import (
    finalize_weather_override_against_spacs,
    load_weather_override_from_toml,
)
from optimize import (
    _active_weather_variant,
    _cache_metadata,
    _case_input_fingerprint,
    _cost_label,
    _fit_range_options,
    _option,
    _path_candidate_key,
    _path_generation_label,
    _resolve_path_options,
    _run_bool_option,
    _save_path_artifacts,
    _selected_scenarios,
    _validity_or_na,
    _weather_file_fingerprint,
    _write_fit_error_report,
    solver_verbose as DEFAULT_SOLVER_VERBOSE,
)


PROPULSION_GRID_GRANULARITY = 40
PROPULSION_PITCH_GRANULARITY = 1


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Fit CVXship propulsion surrogates and save the same fit "
            "diagnostics/plots that optimize.py produces, without running the "
            "speed-power optimizers."
        )
    )
    parser.add_argument(
        "--case",
        type=Path,
        required=True,
        help="Case directory containing ship/map/itinerary/weather TOMLs.",
    )
    parser.add_argument("--variant", help="Scenario or weather variant name to run.")
    parser.add_argument(
        "--path-generator",
        choices=["shortest", "saved"],
        default=None,
        help="Path source used for the SPaCS fit-range baseline. Defaults to [run].path_generator or shortest.",
    )
    parser.add_argument(
        "--new-ship",
        dest="new_ship",
        action="store_true",
        default=None,
        help="Refit the propulsion model and overwrite the ship cache. This is the default.",
    )
    parser.add_argument(
        "--reuse-ship",
        dest="new_ship",
        action="store_false",
        help="Load the cached propulsion model instead of fitting it.",
    )
    parser.add_argument("--solver-verbose", dest="solver_verbose", action="store_true", default=None)
    parser.add_argument("--quiet-solver", dest="solver_verbose", action="store_false")
    parser.add_argument("--show-plots", dest="show_plots", action="store_true", default=None)
    parser.add_argument("--no-show-plots", dest="show_plots", action="store_false")
    parser.add_argument(
        "--text_size",
        "--text-size",
        dest="plot_text_size",
        choices=PLOT_TEXT_SIZE_CHOICES,
        default=None,
        help="Use small paper text sizing, default plot text sizing, or big presentation text.",
    )
    parser.add_argument(
        "--BIG",
        dest="plot_text_size",
        action="store_const",
        const="big",
        help="Alias for --text-size big.",
    )
    return parser.parse_args(argv)


def _propulsion_fit_run_name(case_dir: Path, active_scenario) -> str:
    parts = [Path(case_dir).name]
    if active_scenario is not None and active_scenario.get("name"):
        parts.append(str(active_scenario["name"]))
    parts.append("propulsion_fit")
    return "_".join(parts)


def _assert_weather_inputs_are_finite(map_info, weather) -> None:
    _assert_finite("map.set_ineq", map_info.set_ineq)
    _assert_finite("map.set_adj", map_info.set_adj)
    _assert_finite("map.trans_ineq_to", map_info.trans_ineq_to)
    _assert_finite("map.trans_ineq_from", map_info.trans_ineq_from)
    _assert_finite("weather.irradiance", weather.irradiance)
    _assert_finite("weather.temperature", weather.temperature)
    _assert_finite("weather.wind_x", weather.wind_x)
    _assert_finite("weather.wind_y", weather.wind_y)
    _assert_finite("weather.current_x", weather.current_x)
    _assert_finite("weather.current_y", weather.current_y)


def _fit_range_manifest_fields(fit_range: FitRange) -> dict[str, float]:
    return {
        "min_speed": float(fit_range.min_speed),
        "max_speed": float(fit_range.max_speed),
        "min_resistance": float(fit_range.min_resistance),
        "max_resistance": float(fit_range.max_resistance),
        "min_prop_power": float(fit_range.min_prop_power),
        "max_prop_power": float(fit_range.max_prop_power),
    }


def _fit_and_plot_propulsion_model(
    run_context,
    *,
    active_scenario,
    raw_weather_override,
    path_generator: str,
    path_solution_json: Path | None,
    new_ship: bool,
    solver_verbose: bool,
    fit_all_operating_range: bool,
    fit_range_factors: dict[str, float],
    show_plots: bool,
    plot_text_size: str,
) -> list[Path]:
    propulsion_model_path = run_context.cache_path("propulsion_model")

    log.progress("[PROPULSION] Loading case inputs")
    map_info = load_map(case_dir=run_context.case_dir)
    itinerary = load_itinerary(
        map_info,
        case_dir=run_context.case_dir,
        scenario=active_scenario,
    )
    states = load_states(map_info, itinerary)
    ship = load_ship(case_dir=run_context.case_dir)
    x, y, _ = dx_dy_km(
        map_info,
        itinerary.transits[-1].lat,
        itinerary.transits[-1].lon,
    )

    spacs_reference_path = None
    shortest_generation_time_s = None
    weather_override = None
    if raw_weather_override is not None:
        log.progress("[PROPULSION] Preparing synthetic weather override against SPaCS route")
        spacs_reference_path = ShortestPath(
            map=map_info,
            itinerary=itinerary,
            states=states,
            weather=None,
            ship=ship,
        )
        start = time.perf_counter()
        spacs_reference_path.compute([x, y], verbose=solver_verbose)
        shortest_generation_time_s = time.perf_counter() - start
        weather_override = finalize_weather_override_against_spacs(
            raw_weather_override,
            path_set_ids=spacs_reference_path.sol.set_sequence,
            waypoints=spacs_reference_path.sol.waypoints,
        )
        run_context.weather_override = weather_override
        update_manifest(
            run_context,
            {
                "synthetic_weather": True,
                "weather_override": weather_override,
            },
        )

    weather = weather_from_nc_file(
        map_info,
        itinerary,
        weather_files=run_context.weather_files,
        weather_override=weather_override,
    )
    _assert_weather_inputs_are_finite(map_info, weather)

    def build_path_object():
        if path_generator == "saved":
            log.progress("[PROPULSION] Loading saved path solution")
            return SavedPath(
                map=map_info,
                itinerary=itinerary,
                states=states,
                weather=weather,
                ship=ship,
                path_solution_json=path_solution_json,
            )

        path_obj = (
            spacs_reference_path
            if spacs_reference_path is not None
            else ShortestPath(
                map=map_info,
                itinerary=itinerary,
                states=states,
                weather=weather,
                ship=ship,
            )
        )
        path_obj.weather = weather
        return path_obj

    path_obj = build_path_object()
    generation_time_s = 0.0
    if path_obj.sol is None:
        log.progress("[PROPULSION] Starting shortest-path solve")
        start = time.perf_counter()
        path_obj.compute([x, y], verbose=solver_verbose)
        generation_time_s = time.perf_counter() - start
    elif path_generator == "shortest" and shortest_generation_time_s is not None:
        generation_time_s = float(shortest_generation_time_s)

    path_key = _path_candidate_key(path_generator)
    path_generation = _path_generation_label(path_generator)
    artifacts = _save_path_artifacts(
        run_context,
        path_generator,
        path_obj,
        path_key=None,
    )
    artifacts["path_generation_time_s"] = float(generation_time_s)
    artifacts["path_generation"] = path_generation
    run_context.trajectory_generation_time_s = float(generation_time_s)
    update_manifest(
        run_context,
        {
            "path_artifacts": artifacts,
            "path_candidates": [
                {
                    "generator": path_generator,
                    "key": path_key,
                    "path_generation": path_generation,
                    "path_generation_time_s": float(generation_time_s),
                    "artifacts": artifacts,
                }
            ],
            "path_failures": [],
            "trajectory_generation_time_s": run_context.trajectory_generation_time_s,
        },
    )

    if fit_all_operating_range:
        fit_range = FitRange.full_operating_range(ship)
    else:
        log.progress("[PROPULSION] Preparing weather interpolation")
        nc_sources = prepare_nc_interp_source(
            map_info,
            itinerary,
            weather_files=run_context.weather_files,
            weather_override=weather_override,
        )
        path_course_angles = path_obj.compute_course_angles()
        course_angles = np.repeat(path_course_angles[:, None], weather.wind_x.shape[1], axis=1)

        log.progress("[PROPULSION] Building SPaCS fit-range baseline")
        fit_range_initial = FitRange.initial_from_ship(ship)
        generator_models = [GeneratorModel(generator=g) for g in ship.generators]
        base_wind_model = BaseWindModel(ship, fit_range_initial)
        calm_model_initial = CalmWaterModel(ship=ship, fit_range=fit_range_initial)
        propulsion_model_initial = PropulsionModel(
            ship=ship,
            grid_granularity=PROPULSION_GRID_GRANULARITY,
            pitch_granularity=PROPULSION_PITCH_GRANULARITY,
            fit_range=fit_range_initial,
        )
        spacs_label = optimizer_display_label(SPACS)
        spacs = ShortestPathConstantSpeedController(
            map=map_info,
            itinerary=itinerary,
            states=states,
            weather=weather,
            ship=ship,
            path_sol=path_obj.sol,
            course_angles=course_angles,
        )
        spacs.compute()
        spacs.wind_model = base_wind_model
        spacs.propulsion_model = propulsion_model_initial
        spacs.generator_models = generator_models
        spacs.calm_model = calm_model_initial

        _, spacs_fit_sol, _, _ = compute_non_convex_cost_all_timesteps_nc_interpolated(
            spacs,
            verbose=solver_verbose,
            nc_sources=nc_sources,
        )
        log.progress(
            "[PROPULSION] %s fit baseline: validity=%s, cost=%s $",
            spacs_label,
            _validity_or_na(spacs_fit_sol),
            _cost_label(spacs_fit_sol),
        )
        if not getattr(spacs_fit_sol, "is_valid", True):
            validation_errors = getattr(spacs_fit_sol, "validation_errors", {}) or {}
            raise RuntimeError(
                f"{spacs_label} evaluated solution is invalid; refusing to build fit range. "
                f"validation_errors={validation_errors}"
            )

        fit_range = FitRange.from_solution(
            spacs_fit_sol,
            ship=ship,
            **fit_range_factors,
        )

    cache_case_inputs = _case_input_fingerprint(run_context)
    cache_weather_files = _weather_file_fingerprint(run_context)
    propulsion_model_metadata = _cache_metadata(
        run_context,
        fit_range,
        "propulsion_model",
        case_inputs=cache_case_inputs,
        weather_files=cache_weather_files,
        propulsion_constraint_schema=3,
    )
    update_manifest(run_context, {"fit_range": _fit_range_manifest_fields(fit_range)})

    if new_ship:
        log.progress("[PROPULSION] Starting propulsion model fitting")
        start = time.perf_counter()
        propulsion_model = PropulsionModel(
            ship=ship,
            grid_granularity=PROPULSION_GRID_GRANULARITY,
            pitch_granularity=PROPULSION_PITCH_GRANULARITY,
            fit_range=fit_range,
        )
        propulsion_model.fit_convex_model(verbose=solver_verbose)
        save_obj(propulsion_model_path, propulsion_model, metadata=propulsion_model_metadata)
        log.progress("[PROPULSION] Propulsion model fitting took %.3f seconds", time.perf_counter() - start)
    else:
        log.progress("[PROPULSION] Loading cached propulsion model")
        propulsion_model = load_obj(propulsion_model_path, expected_metadata=propulsion_model_metadata)

    fit_plots_dir = run_context.plots_dir / "fits"
    plot_paths: list[Path] = []
    plot_paths.extend(
        Path(path)
        for path in propulsion_model.plot_power_fit_heatmaps_pdf(
            show=show_plots,
            directory=fit_plots_dir,
            text_size=plot_text_size,
        )
    )
    plot_paths.append(
        Path(
            propulsion_model.plot_feasibility_classification_pdf(
                show=show_plots,
                directory=fit_plots_dir,
                text_size=plot_text_size,
            )
        )
    )

    report_path = _write_fit_error_report(run_context, [("PropulsionModel", propulsion_model)])
    if report_path is not None:
        plot_paths.append(Path(report_path))
    return plot_paths


def _run_single(args, active_scenario) -> Path:
    active_weather_variant = _active_weather_variant(active_scenario, args.variant)
    run_toml_options = load_case_run_options(args.case)
    output_toml_options = load_case_output_options(args.case)
    cache_toml_options = load_case_cache_options(args.case)
    fit_range_toml_options = load_case_fit_range_options(args.case)

    solver_verbose = bool(
        _option(args.solver_verbose, run_toml_options, "solver_verbose", DEFAULT_SOLVER_VERBOSE)
    )
    solve_time_limit_seconds = log.solve_time_limit_seconds_from_options(run_toml_options)
    log.set_solve_time_limit_seconds(solve_time_limit_seconds)
    ordered_sets = _run_bool_option(run_toml_options, ("ordered_sets",), True)
    path_options = _resolve_path_options(args, run_toml_options, args.case)
    new_ship = True if args.new_ship is None else bool(args.new_ship)
    show_plots = bool(_option(args.show_plots, output_toml_options, "show_plots", False))
    plot_text_size = normalize_plot_text_size(
        _option(args.plot_text_size, output_toml_options, "plot_text_size", "default")
    )
    save_console_log = bool(output_toml_options.get("save_console_log", True))
    cache_scope = str(cache_toml_options.get("scope", "case"))
    fit_all_operating_range, fit_range_factors = _fit_range_options(fit_range_toml_options)
    raw_weather_override = load_weather_override_from_toml(args.case, active_weather_variant)

    run_options = {
        "script": Path(__file__).name,
        "mode": "propulsion_fit_only",
        "case": args.case,
        "variant": args.variant,
        "scenario": active_scenario,
        "weather_variant": active_weather_variant,
        "new_ship": new_ship,
        "solver_verbose": solver_verbose,
        "solve_time_limit_seconds": solve_time_limit_seconds,
        "ordered_sets": ordered_sets,
        "path_generator": path_options.path_generator,
        "path_solution_json": (
            str(path_options.path_solution_json)
            if path_options.path_solution_json is not None
            else None
        ),
        "show_plots": show_plots,
        "plot_text_size": plot_text_size,
        "save_console_log": save_console_log,
        "cache_scope": cache_scope,
        "fit_all_operating_range": fit_all_operating_range,
        "fit_range_factors": fit_range_factors,
        "weather_override": raw_weather_override,
    }
    run_context = create_run_context(
        case_dir=args.case,
        run_name=_propulsion_fit_run_name(args.case, active_scenario),
        options=run_options,
        cache_scope=cache_scope,
        scenario=active_scenario,
        weather_variant=active_weather_variant,
    )
    log.configure_run_logging(
        debug_log_path=run_context.debug_log_path,
        warnings_errors_log_path=run_context.warnings_errors_log_path,
        console_log_path=run_context.console_log_path if save_console_log else None,
        console_verbose=solver_verbose,
    )

    try:
        log.progress("[PROPULSION] Starting %s", run_context.run_id)
        log.progress("[PROPULSION] case=%s", run_context.case_name)
        log.progress("[PROPULSION] results=%s", run_context.run_dir)
        log.progress("[PROPULSION] cache=%s", run_context.cache_dir)
        if solve_time_limit_seconds is not None:
            log.progress("[PROPULSION] CVXPY solve time limit=%.0f seconds", solve_time_limit_seconds)

        saved_artifacts = _fit_and_plot_propulsion_model(
            run_context,
            active_scenario=active_scenario,
            raw_weather_override=raw_weather_override,
            path_generator=path_options.path_generator,
            path_solution_json=path_options.path_solution_json,
            new_ship=new_ship,
            solver_verbose=solver_verbose,
            fit_all_operating_range=fit_all_operating_range,
            fit_range_factors=fit_range_factors,
            show_plots=show_plots,
            plot_text_size=plot_text_size,
        )
        relative_artifacts = []
        for path in saved_artifacts:
            try:
                relative_artifacts.append(str(path.resolve().relative_to(run_context.run_dir)))
            except ValueError:
                relative_artifacts.append(str(path))
        update_manifest(
            run_context,
            {
                "propulsion_fit_artifacts": relative_artifacts,
                "propulsion_fit_artifact_count": len(relative_artifacts),
            },
        )
        complete_run_results(run_context, [])
        log.progress("[PROPULSION] Saved %d propulsion fit artifact(s)", len(relative_artifacts))
        log.progress("[PROPULSION] Fit plots: %s", run_context.plots_dir / "fits")
        log.progress("[PROPULSION] Completed %s", run_context.run_id)
        return run_context.run_dir
    finally:
        mark_failed_if_running(run_context)
        log.shutdown_run_logging()


def main(argv=None) -> int:
    args = _parse_args(argv)
    selected_scenarios = _selected_scenarios(args.case, args.variant)
    if not selected_scenarios:
        selected_scenarios = [None]

    for active_scenario in selected_scenarios:
        _run_single(args, active_scenario)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
