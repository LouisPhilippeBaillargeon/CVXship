from __future__ import annotations

import argparse
import atexit
import copy
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import optimize as optimize_cli
from lib import logging_utils as log
from lib.evaluation import compute_non_convex_cost_all_timesteps_nc_interpolated
from lib.experiment import (
    complete_run_results,
    create_run_context,
    load_case_fit_range_options,
    mark_failed_if_running,
    save_solution_record,
    update_manifest,
    write_run_summary_files,
)
from lib.load_params import (
    _compute_auxiliary_power_profile,
    load_itinerary,
    load_map,
    load_ship,
    load_states,
)
from lib.models import (
    BaseWindModel,
    CalmWaterModel,
    FitRange,
    GeneratorModel,
    PropulsionModel,
    WindModel2D,
    WindModelPathAligned2D,
)
from lib.optimizer_names import JOPSPO_D, SPACS, optimizer_display_label
from lib.optimizers import (
    JointPathDiscreteSpeedPowerOptimizer,
    ShortestPath,
    ShortestPathConstantSpeedController,
)
from lib.plotting import plot_solutions
from lib.utils import build_variable_timestep_grid, classify_timesteps, dx_dy_km, point_in_sets
from lib.weather import weather_from_nc_file
from lib.weather_interpolation import prepare_nc_interp_source


DEFAULT_CASE = Path("cases/halifax-grande-entree")
DEFAULT_VARIANT = "jan01"
DEFAULT_TIMESTEP_HOURS = 9.0
DEFAULT_RELAXED_MAX_SPEED_MPS = 80.0
DEFAULT_RELAXED_POWER_MW = 100_000.0
DEFAULT_WIND_BIG_M = 1_000_000.0


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run a throwaway JoPSPo-D illustration with coarse timesteps and "
            "relaxed physical caps, while preserving the normal binary/set formulation."
        )
    )
    parser.add_argument(
        "--case",
        type=Path,
        default=DEFAULT_CASE,
        help="Case directory. Defaults to the Halifax to Grande-Entree case.",
    )
    parser.add_argument(
        "--variant",
        default=DEFAULT_VARIANT,
        help="Scenario/weather variant. Defaults to jan01 for a single Halifax run.",
    )
    parser.add_argument(
        "--timestep-hours",
        type=float,
        default=DEFAULT_TIMESTEP_HOURS,
        help="Coarse base timestep to use in-memory, without editing itinerary.toml.",
    )
    parser.add_argument(
        "--relaxed-max-speed-mps",
        type=float,
        default=DEFAULT_RELAXED_MAX_SPEED_MPS,
        help="Effective no-speed-limit cap used only by this script.",
    )
    parser.add_argument(
        "--relaxed-power-mw",
        type=float,
        default=DEFAULT_RELAXED_POWER_MW,
        help="Effective no-power-limit cap for generators, propulsors, battery, and shore power.",
    )
    parser.add_argument(
        "--wind-big-m",
        type=float,
        default=DEFAULT_WIND_BIG_M,
        help="Loose inactive-set wind big-M used after speed-cap relaxation.",
    )
    parser.add_argument(
        "--path-generator",
        choices=["shortest"],
        default="shortest",
        help="Kept for clarity; this script intentionally uses the normal shortest set path.",
    )
    parser.add_argument(
        "--no-ordered-sets",
        dest="ordered_sets",
        action="store_false",
        help="Disable the case's ordered-set JoPSPo-D restriction.",
    )
    parser.add_argument(
        "--ordered-sets",
        dest="ordered_sets",
        action="store_true",
        default=None,
        help="Force ordered-set JoPSPo-D restriction.",
    )
    parser.add_argument(
        "--no-enforce-adjacency",
        dest="enforce_adjacency",
        action="store_false",
        help="Disable normal set adjacency constraints. Intended only for last-resort experiments.",
    )
    parser.add_argument(
        "--transition-overlap-tol-km",
        type=float,
        default=0.0,
        help="Pass-through tolerance for JoPSPo-D transition point membership.",
    )
    parser.add_argument(
        "--solve-time-limit-minutes",
        type=float,
        default=None,
        help="Optional MOSEK time limit for the JoPSPo-D solve.",
    )
    parser.add_argument(
        "--quiet-solver",
        dest="solver_verbose",
        action="store_false",
        default=False,
        help="Suppress verbose solver output. This is the default.",
    )
    parser.add_argument(
        "--solver-verbose",
        dest="solver_verbose",
        action="store_true",
        help="Show verbose solver output.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help=(
            "Also run the non-convex evaluator. The relaxed solution may be "
            "physically invalid by construction, so this is off by default."
        ),
    )
    parser.add_argument(
        "--BIG",
        dest="plot_text_size",
        action="store_const",
        const="big",
        default="big",
        help="Accepted for parity with optimize.py; plots are BIG by default.",
    )
    return parser.parse_args(argv)


def _require_positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    return value


def _select_single_scenario(case_dir: Path, variant: str | None):
    selected = optimize_cli._selected_scenarios(case_dir, variant)
    if len(selected) != 1:
        names = ", ".join(str(s.get("name")) for s in selected)
        raise ValueError(
            "This illustration script runs one scenario at a time. "
            f"Pass --variant explicitly. Selected scenarios: {names}"
        )
    return selected[0]


def _retime_itinerary(itinerary, timestep_hours: float) -> None:
    timestep_hours = _require_positive("--timestep-hours", timestep_hours)

    start = pd.to_datetime(itinerary.transits[0].arrival_datetime)
    end = pd.to_datetime(itinerary.transits[-1].departure_datetime)
    total_hours = (end - start).total_seconds() / 3600.0

    itinerary.timestep = float(timestep_hours)
    itinerary.base_nb_timesteps = int(math.ceil(total_hours / timestep_hours - 1e-12))
    itinerary.nb_timesteps = itinerary.base_nb_timesteps

    grid = build_variable_timestep_grid(itinerary)
    itinerary.time_points = grid["times"]
    itinerary.timestep_dt_h = grid["timestep_dt_h"]
    itinerary.timestep_start_offset_h = grid["timestep_start_offset_h"]
    itinerary.timestep_mid_offset_h = grid["timestep_mid_offset_h"]
    itinerary.timestep_end_offset_h = grid["timestep_end_offset_h"]
    itinerary.instant_sail = grid["instant_sail"]
    itinerary.port_idx = grid["port_idx"]
    itinerary.interval_sail_fraction = grid["interval_sail_fraction"]
    itinerary.interval_port_idx = grid["interval_port_idx"]
    itinerary.nb_timesteps = len(itinerary.timestep_dt_h)
    itinerary.auxiliary_power = _compute_auxiliary_power_profile(itinerary)


def _solution_scale_1d_coeffs(coeffs, old_scale: float, new_scale: float) -> np.ndarray:
    out = np.asarray(coeffs, dtype=float).copy()
    ratio = float(new_scale) / float(old_scale)
    for degree in range(1, min(out.size, 5)):
        out[degree] *= ratio**degree
    return out


def _scale_2d_wind_coeffs(coeffs, old_scale: float, new_scale: float) -> np.ndarray:
    out = np.asarray(coeffs, dtype=float).copy()
    ratio = float(new_scale) / float(old_scale)
    degree_by_index = {
        1: 1,
        2: 2,
        3: 3,
        4: 4,
        5: 1,
        6: 2,
        7: 4,
        8: 1,
        9: 2,
        10: 4,
    }
    for idx, degree in degree_by_index.items():
        if idx < out.shape[-1]:
            out[..., idx] *= ratio**degree
    return out


def _relax_ship_and_models(
    *,
    ship,
    map_obj,
    calm_model,
    propulsion_model,
    wind_model,
    relaxed_max_speed_mps: float,
    relaxed_power_mw: float,
    wind_big_m: float,
):
    relaxed_max_speed_mps = _require_positive(
        "--relaxed-max-speed-mps",
        relaxed_max_speed_mps,
    )
    relaxed_power_mw = _require_positive("--relaxed-power-mw", relaxed_power_mw)
    wind_big_m = _require_positive("--wind-big-m", wind_big_m)

    old_max_speed = float(ship.info.max_speed)
    if relaxed_max_speed_mps <= old_max_speed:
        raise ValueError(
            "--relaxed-max-speed-mps should exceed ship.info.max_speed "
            f"({old_max_speed:.6g} m/s)."
        )

    relaxed_map = copy.deepcopy(map_obj)
    relaxed_map.speed_limit_bands = []

    relaxed_ship = copy.deepcopy(ship)
    relaxed_ship.info.max_speed = float(relaxed_max_speed_mps)
    relaxed_ship.propulsion.max_pow = float(relaxed_power_mw)
    relaxed_ship.propulsion.max_n = max(
        float(relaxed_ship.propulsion.max_n),
        10.0 * float(ship.propulsion.max_n),
    )
    relaxed_ship.battery.capacity = max(float(relaxed_ship.battery.capacity), relaxed_power_mw)
    relaxed_ship.battery.max_charge_pow = float(relaxed_power_mw)
    relaxed_ship.battery.max_discharge_pow = float(relaxed_power_mw)
    for generator in relaxed_ship.generators:
        generator.min_power = 0.0
        generator.max_power = float(relaxed_power_mw)

    relaxed_calm = copy.deepcopy(calm_model)
    relaxed_calm.ship = relaxed_ship
    relaxed_calm.res_coeffs = _solution_scale_1d_coeffs(
        relaxed_calm.res_coeffs,
        old_max_speed,
        relaxed_max_speed_mps,
    )

    relaxed_wind = copy.deepcopy(wind_model)
    relaxed_wind.ship = relaxed_ship
    relaxed_wind.thrust_coeffs = _scale_2d_wind_coeffs(
        relaxed_wind.thrust_coeffs,
        old_max_speed,
        relaxed_max_speed_mps,
    )
    relaxed_wind.big_m_resistance = float(wind_big_m)

    relaxed_propulsion = copy.deepcopy(propulsion_model)
    relaxed_propulsion.ship = relaxed_ship
    relaxed_propulsion.physical_max_ua = float(relaxed_max_speed_mps)
    relaxed_propulsion.physical_max_thrust = float(relaxed_power_mw)
    relaxed_propulsion.constraint_params = np.array([0.0, -float(relaxed_power_mw)], dtype=float)

    relaxed_generators = [GeneratorModel(generator=g) for g in relaxed_ship.generators]

    for transit in getattr(relaxed_ship, "transits", []):
        transit.max_charge_power = float(relaxed_power_mw)

    return relaxed_map, relaxed_ship, relaxed_calm, relaxed_propulsion, relaxed_wind, relaxed_generators


def _fit_models(ship, weather, set_course_angles, *, ordered_sets: bool, fit_range):
    log.progress("[ILLUSTRATION] Fitting calm-water model")
    calm_model = CalmWaterModel(ship=ship, fit_range=fit_range)
    calm_model.fit_convex_model()

    log.progress("[ILLUSTRATION] Fitting propulsion model")
    propulsion_model = PropulsionModel(
        ship=ship,
        grid_granularity=40,
        pitch_granularity=1,
        fit_range=fit_range,
    )
    propulsion_model.fit_convex_model()

    log.progress("[ILLUSTRATION] Fitting %s wind model", "path-aligned 2D" if ordered_sets else "2D")
    if ordered_sets:
        wind_model = WindModelPathAligned2D(ship, fit_range)
        wind_model.fit_convex_models(
            weather.wind_x,
            weather.wind_y,
            set_course_angles,
            diagnostic_wind_samples=getattr(weather, "diagnostic_wind_samples", None),
        )
    else:
        wind_model = WindModel2D(ship, fit_range)
        wind_model.fit_convex_models(
            weather.wind_x,
            weather.wind_y,
            diagnostic_wind_samples=getattr(weather, "diagnostic_wind_samples", None),
        )

    return calm_model, propulsion_model, wind_model


def _build_fit_range_from_spacs(
    *,
    map_obj,
    itinerary,
    states,
    weather,
    ship,
    path_sol,
    course_angles,
    nc_sources,
    fit_range_factors,
    solver_verbose: bool,
):
    log.progress("[ILLUSTRATION] Computing SPaCS reference for fit range")
    initial_fit_range = FitRange.initial_from_ship(ship)
    generator_models = [GeneratorModel(generator=g) for g in ship.generators]
    spacs = ShortestPathConstantSpeedController(
        map=map_obj,
        itinerary=itinerary,
        states=states,
        weather=weather,
        ship=ship,
        path_sol=path_sol,
        course_angles=course_angles,
    )
    spacs.compute()
    spacs.wind_model = BaseWindModel(ship, initial_fit_range)
    spacs.propulsion_model = PropulsionModel(
        ship=ship,
        grid_granularity=40,
        pitch_granularity=1,
        fit_range=initial_fit_range,
    )
    spacs.generator_models = generator_models
    spacs.calm_model = CalmWaterModel(ship=ship, fit_range=initial_fit_range)

    _, spacs_fit_sol, _, _ = compute_non_convex_cost_all_timesteps_nc_interpolated(
        spacs,
        verbose=solver_verbose,
        nc_sources=nc_sources,
    )
    if not getattr(spacs_fit_sol, "is_valid", True):
        log.warning(
            "[ILLUSTRATION WARNING] SPaCS fit-range evaluation was invalid; "
            "falling back to FitRange.initial_from_ship()."
        )
        return initial_fit_range, spacs.sol, spacs_fit_sol

    fit_range = FitRange.from_solution(
        spacs_fit_sol,
        ship=ship,
        **fit_range_factors,
    )
    return fit_range, spacs.sol, spacs_fit_sol


def _sailing_interval_count(itinerary) -> int:
    _, _, interval_sail_fraction = classify_timesteps(itinerary)
    return int(np.sum(np.asarray(interval_sail_fraction, dtype=float) > 0.01))


def _write_speed_profile_csv(sol, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    speed = np.asarray(sol.speed_mag, dtype=float)
    ship_speed = np.asarray(sol.ship_speed, dtype=float)
    set_selection = np.asarray(sol.set_selection, dtype=float)
    dt = np.asarray(sol.timestep_dt_h, dtype=float).reshape(-1)
    starts = np.concatenate(([0.0], np.cumsum(dt)))[:-1]

    if speed.ndim == 1:
        speed = speed[:, None]
    if ship_speed.ndim == 2:
        ship_speed = ship_speed[:, :, None]

    rows = []
    for t in range(speed.shape[0]):
        h_count = speed.shape[1]
        for h in range(h_count):
            seg_dt = float(dt[t]) / float(h_count)
            set_row = t + min(h, set_selection.shape[0] - 1 - t)
            rows.append(
                {
                    "timestep": t,
                    "half_segment": h,
                    "start_hour": starts[t] + h * seg_dt,
                    "end_hour": starts[t] + (h + 1) * seg_dt,
                    "set_id": int(np.argmax(set_selection[set_row, :])),
                    "speed_mps": float(speed[t, h]),
                    "ship_speed_x_mps": float(ship_speed[t, 0, h]),
                    "ship_speed_y_mps": float(ship_speed[t, 1, h]),
                }
            )

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None) -> int:
    args = _parse_args(argv)
    case_dir = Path(args.case).resolve()
    active_scenario = _select_single_scenario(case_dir, args.variant)
    active_weather_variant = optimize_cli._active_weather_variant(
        active_scenario,
        args.variant,
    )

    run_options = {
        "script": Path(__file__).name,
        "case": str(case_dir),
        "variant": args.variant,
        "scenario": active_scenario,
        "weather_variant": active_weather_variant,
        "timestep_hours": float(args.timestep_hours),
        "relaxed_max_speed_mps": float(args.relaxed_max_speed_mps),
        "relaxed_power_mw": float(args.relaxed_power_mw),
        "wind_big_m": float(args.wind_big_m),
        "ordered_sets": args.ordered_sets,
        "enforce_adjacency": bool(args.enforce_adjacency),
        "transition_overlap_tol_km": float(args.transition_overlap_tol_km),
        "plot_text_size": args.plot_text_size,
        "evaluate": bool(args.evaluate),
    }

    run_context = create_run_context(
        case_dir=case_dir,
        run_name=(
            f"jopspo_d_bad_speed_dt{float(args.timestep_hours):g}h_"
            f"vmax{float(args.relaxed_max_speed_mps):g}"
        ),
        options=run_options,
        cache_scope="run",
        scenario=active_scenario,
        weather_variant=active_weather_variant,
    )
    atexit.register(mark_failed_if_running, run_context)

    if args.solve_time_limit_minutes is not None:
        log.set_solve_time_limit_seconds(60.0 * _require_positive(
            "--solve-time-limit-minutes",
            args.solve_time_limit_minutes,
        ))
    else:
        log.set_solve_time_limit_seconds(None)

    log.configure_run_logging(
        debug_log_path=run_context.debug_log_path,
        warnings_errors_log_path=run_context.warnings_errors_log_path,
        console_log_path=run_context.console_log_path,
        console_verbose=bool(args.solver_verbose),
    )
    atexit.register(log.shutdown_run_logging)

    log.progress("[ILLUSTRATION] Starting run %s", run_context.run_id)
    log.progress("[ILLUSTRATION] results=%s", run_context.run_dir)
    log.progress(
        "[ILLUSTRATION] case=%s variant=%s timestep=%.6g h",
        case_dir,
        args.variant,
        float(args.timestep_hours),
    )

    map_obj = load_map(case_dir=case_dir)
    itinerary = load_itinerary(map_obj, case_dir=case_dir, scenario=active_scenario)
    original_timestep = float(itinerary.timestep)
    _retime_itinerary(itinerary, float(args.timestep_hours))
    states = load_states(map_obj, itinerary)
    ship = load_ship(case_dir=case_dir)

    log.progress(
        "[ILLUSTRATION] retimed itinerary: original_dt=%.6g h, base_dt=%.6g h, intervals=%d, sailing_intervals=%d",
        original_timestep,
        float(itinerary.timestep),
        int(itinerary.nb_timesteps),
        _sailing_interval_count(itinerary),
    )
    update_manifest(
        run_context,
        {
            "retimed_itinerary": {
                "original_timestep_hours": original_timestep,
                "timestep_hours": float(itinerary.timestep),
                "nb_timesteps": int(itinerary.nb_timesteps),
                "sailing_intervals": _sailing_interval_count(itinerary),
                "timestep_dt_h": np.asarray(itinerary.timestep_dt_h, dtype=float).tolist(),
            },
        },
    )

    log.progress("[ILLUSTRATION] Loading weather on coarse grid")
    weather = weather_from_nc_file(
        map_obj,
        itinerary,
        weather_files=run_context.weather_files,
    )
    nc_sources = prepare_nc_interp_source(
        map_obj,
        itinerary,
        weather_files=run_context.weather_files,
    )

    target_x, target_y, _ = dx_dy_km(
        map_obj,
        itinerary.transits[-1].lat,
        itinerary.transits[-1].lon,
    )
    log.progress("[ILLUSTRATION] Computing shortest set path")
    path_start = time.perf_counter()
    path = ShortestPath(
        map=map_obj,
        itinerary=itinerary,
        states=states,
        weather=weather,
        ship=ship,
    )
    path.compute(np.array([target_x, target_y], dtype=float), verbose=bool(args.solver_verbose))
    path_generation_time_s = time.perf_counter() - path_start
    run_context.trajectory_generation_time_s = float(path_generation_time_s)
    path_artifacts = optimize_cli._save_path_artifacts(
        run_context,
        args.path_generator,
        path,
        path_key=None,
    )
    log.progress(
        "[ILLUSTRATION] path sets=%s distance=%.3f km",
        list(map(int, path.sol.set_sequence)),
        float(path.sol.total_distance),
    )

    if _sailing_interval_count(itinerary) < max(0, len(path.sol.set_sequence) - 1):
        log.warning(
            "[ILLUSTRATION WARNING] The coarse grid has fewer sailing intervals than "
            "the ordered path requires for adjacent set moves. If JoPSPo-D is infeasible, "
            "use a smaller --timestep-hours or --no-ordered-sets/--no-enforce-adjacency "
            "only for a deliberately weaker experiment."
        )

    path_course_angles = path.compute_course_angles()
    set_heading = np.arctan2(
        target_y - map_obj.set_centroids[:, 1],
        target_x - map_obj.set_centroids[:, 0],
    )
    set_course_angles = np.repeat(set_heading[:, None], weather.wind_x.shape[1], axis=1)
    for segment_index, set_id in enumerate(np.asarray(path.sol.set_sequence, dtype=int)):
        set_course_angles[int(set_id), :] = path_course_angles[segment_index]

    fit_all_operating_range, fit_range_factors = optimize_cli._fit_range_options(
        load_case_fit_range_options(case_dir)
    )
    if fit_all_operating_range:
        fit_range = FitRange.full_operating_range(ship)
    else:
        fit_range, _, _ = _build_fit_range_from_spacs(
            map_obj=map_obj,
            itinerary=itinerary,
            states=states,
            weather=weather,
            ship=ship,
            path_sol=path.sol,
            course_angles=set_course_angles,
            nc_sources=nc_sources,
            fit_range_factors=fit_range_factors,
            solver_verbose=bool(args.solver_verbose),
        )
    log.progress(
        "[ILLUSTRATION] fit range speed=[%.3f, %.3f] m/s",
        float(fit_range.min_speed),
        float(fit_range.max_speed),
    )

    run_toml_options = optimize_cli.load_case_run_options(case_dir)
    ordered_sets = (
        bool(run_toml_options.get("ordered_sets", True))
        if args.ordered_sets is None
        else bool(args.ordered_sets)
    )
    calm_model, propulsion_model, wind_model = _fit_models(
        ship,
        weather,
        set_course_angles,
        ordered_sets=ordered_sets,
        fit_range=fit_range,
    )

    (
        relaxed_map,
        relaxed_ship,
        relaxed_calm_model,
        relaxed_propulsion_model,
        relaxed_wind_model,
        relaxed_generator_models,
    ) = _relax_ship_and_models(
        ship=ship,
        map_obj=map_obj,
        calm_model=calm_model,
        propulsion_model=propulsion_model,
        wind_model=wind_model,
        relaxed_max_speed_mps=float(args.relaxed_max_speed_mps),
        relaxed_power_mw=float(args.relaxed_power_mw),
        wind_big_m=float(args.wind_big_m),
    )
    for transit in itinerary.transits:
        transit.max_charge_power = max(float(transit.max_charge_power), float(args.relaxed_power_mw))

    _, _, interval_sail_fraction = classify_timesteps(itinerary)
    sail_time_h = float(
        np.sum(
            np.asarray(interval_sail_fraction, dtype=float)
            * np.asarray(itinerary.timestep_dt_h, dtype=float)
        )
    )
    ref_speed = float(path.sol.total_distance / sail_time_h * 1000.0 / 3600.0)

    jopspo_label = optimizer_display_label(JOPSPO_D)
    optimizer = JointPathDiscreteSpeedPowerOptimizer(
        wind_model=relaxed_wind_model,
        propulsion_model=relaxed_propulsion_model,
        calm_model=relaxed_calm_model,
        generator_models=relaxed_generator_models,
        map=relaxed_map,
        itinerary=itinerary,
        states=states,
        weather=weather,
        ship=relaxed_ship,
        ref_speed=ref_speed,
        path_set_ids=path.sol.set_sequence,
    )
    optimizer.nc_sources = nc_sources
    init_pos = np.array([states.current_x_pos, states.current_y_pos], dtype=float)
    optimizer.states.set_selection = point_in_sets(init_pos, optimizer.map.set_ineq)

    log.progress("[ILLUSTRATION] Starting relaxed JoPSPo-D solve")
    ok = optimizer.optimize(
        unit_commitment=False,
        ordered_sets=ordered_sets,
        min_timestep=False,
        enforce_adjacency=bool(args.enforce_adjacency),
        restrict_to_base=False,
        transition_overlap_tol_km=float(args.transition_overlap_tol_km),
        verbose=bool(args.solver_verbose),
    )

    if not ok:
        update_manifest(
            run_context,
            {
                "status": "failed",
                "failure_reason": getattr(optimizer, "failure_reason", "JoPSPo-D failed"),
                "solver_status": getattr(optimizer, "solver_status", ""),
            },
        )
        log.error(
            "[ILLUSTRATION] relaxed JoPSPo-D failed: status=%s reason=%s",
            getattr(optimizer, "solver_status", ""),
            getattr(optimizer, "failure_reason", ""),
        )
        return 1

    relaxed_sol = optimizer.sol
    relaxed_sol.first_stage_optimizer = jopspo_label
    relaxed_sol.path_generation = optimize_cli._path_generation_label(args.path_generator)
    relaxed_sol.path_generation_time_s = float(path_generation_time_s)
    setattr(relaxed_sol, "illustration_relaxed_caps", True)
    setattr(relaxed_sol, "relaxed_max_speed_mps", float(args.relaxed_max_speed_mps))
    setattr(relaxed_sol, "relaxed_power_mw", float(args.relaxed_power_mw))

    solution_records = [
        (
            "jopspo_d_relaxed_caps",
            jopspo_label,
            relaxed_sol,
            optimize_cli._path_generation_label(args.path_generator),
            float(path_generation_time_s),
        )
    ]

    plot_solutions(
        [relaxed_sol],
        [jopspo_label],
        benchmark_label=None,
        show=False,
        subfolder="jopspo_d_relaxed_caps",
        map=relaxed_map,
        output_root=run_context.plots_dir,
        text_size=args.plot_text_size,
    )

    speed_csv = run_context.run_dir / "diagnostics" / "jopspo_d_relaxed_speed_profile.csv"
    _write_speed_profile_csv(relaxed_sol, speed_csv)
    log.progress("[ILLUSTRATION] Saved speed profile CSV to %s", speed_csv)

    if args.evaluate:
        log.progress("[ILLUSTRATION] Running optional non-convex evaluation")
        try:
            _, evaluated_sol, _, _ = compute_non_convex_cost_all_timesteps_nc_interpolated(
                optimizer,
                verbose=bool(args.solver_verbose),
                nc_sources=nc_sources,
            )
            evaluated_sol.first_stage_optimizer = f"{jopspo_label} evaluated"
            solution_records.append(
                (
                    "jopspo_d_relaxed_caps_evaluated",
                    f"{jopspo_label} evaluated",
                    evaluated_sol,
                    optimize_cli._path_generation_label(args.path_generator),
                    float(path_generation_time_s),
                )
            )
            plot_solutions(
                [relaxed_sol, evaluated_sol],
                [jopspo_label, f"{jopspo_label} evaluated"],
                benchmark_label=jopspo_label,
                show=False,
                subfolder="jopspo_d_relaxed_caps_evaluated",
                map=relaxed_map,
                output_root=run_context.plots_dir,
                text_size=args.plot_text_size,
            )
        except Exception as exc:
            log.warning("[ILLUSTRATION WARNING] Optional evaluation failed: %s", exc)

    rows = []
    for key, label, sol, path_generation, path_generation_time in solution_records:
        row = save_solution_record(
            run_context,
            key,
            label,
            sol,
            save_solutions=True,
            path_generation=path_generation,
            path_generation_time_s=path_generation_time,
        )
        if row is not None:
            rows.append(row)
    write_run_summary_files(run_context, rows)
    complete_run_results(run_context, rows)
    update_manifest(
        run_context,
        {
            "path_artifacts": path_artifacts,
            "speed_profile_csv": str(speed_csv.relative_to(run_context.run_dir)),
            "plot_subfolder": "plots/jopspo_d_relaxed_caps",
        },
    )

    log.progress("[ILLUSTRATION] Completed relaxed JoPSPo-D illustration")
    log.progress("[ILLUSTRATION] plots=%s", run_context.plots_dir / "jopspo_d_relaxed_caps")
    log.progress("[ILLUSTRATION] summary=%s", run_context.run_dir / "summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
