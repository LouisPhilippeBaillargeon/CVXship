import numpy as np
from typing import List
import time
import argparse
import atexit
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from lib.load_params import load_itinerary, load_map, load_ship, load_states
from lib.models import FitRange, PropulsionModel, BaseWindModel, WindModel1D, WindModel2D, WindModelPathAligned2D, GeneratorModel, CalmWaterModel, save_obj, load_obj
from lib.plotting import (
    normalize_plot_text_size,
    plot_iteration_objective,
    plot_solutions,
    plot_sets_and_points,
)
from lib.weather import weather_from_nc_file
from lib.weather_override import (
    finalize_weather_override_against_spacs,
    load_weather_override_from_toml,
)
from lib.optimizers import (
    FixedPathSequentialSpaceTimeSpeedPowerOptimizer,
    FixedPathSequentialSpatiallyAveragedSpeedPowerOptimizer,
    FixedPathSequentialTrajectoryIndexedSpeedPowerOptimizer,
    FixedPathSpatiallyAveragedSpeedPowerOptimizer,
    FixedPathSpaceTimeSpeedPowerOptimizer,
    FixedPathTrajectoryIndexedSpeedPowerOptimizer,
    JointPathContinuousSpeedPowerOptimizer,
    JointPathDiscreteSpeedPowerOptimizer,
    JointPathSequentialContinuousSpeedPowerOptimizer,
    JointPathSequentialDiscreteSpeedPowerOptimizer,
    ShortestPath,
    ShortestPathConstantSpeedController,
    SavedPath,
    compare_fit_ranges,
)
from lib.greedy import GreedyEnergyDispatchController
from lib.optimizer_names import (
    ALL_OPTIMIZERS,
    FIPSPO_SA,
    FIPSPO_SEQ_SA,
    FIPSPO_SEQ_ST,
    FIPSPO_SEQ_TI,
    FIPSPO_ST,
    FIPSPO_TI,
    GREEDY,
    JOPSPO_C,
    JOPSPO_D,
    JOPSPO_SEQ_C,
    JOPSPO_SEQ_D,
    SELECTABLE_OPTIMIZER_IDS,
    SPACS,
    normalize_optimizer_id,
    optimizer_choice_text,
    optimizer_display_label,
)
from lib.utils import point_in_sets, dx_dy_km, classify_timesteps, _assert_finite
from lib.evaluation import compute_non_convex_cost_all_timesteps_nc_interpolated
from lib.weather_interpolation import prepare_nc_interp_source
from lib.debug_diagnostics import clear_debug_reports, print_debug_report
from lib.relaxation_slack import RelaxationSlackReport
from lib import logging_utils as log
from lib.experiment import (
    complete_run_results,
    create_run_context,
    load_case_cache_options,
    load_case_fit_range_options,
    load_case_output_options,
    load_case_run_options,
    load_case_scenarios,
    mark_failed_if_running,
    save_solution_record,
    solution_solver_status,
    update_manifest,
    write_fit_range_report,
    write_run_summary_files,
)
from lib.paths import RESULTS

new_weather = True
new_ship = True
dimensions = "both"  # "1D", "2D" or "both"
solver_verbose = True
unit_commitment = False

FIT_RANGE_FACTOR_DEFAULTS = {
    "lower_speed_factor": 0.85,
    "upper_speed_factor": 1.1,
    "lower_res_factor": 0.7,
    "upper_res_factor": 1.2,
    "lower_prop_factor": 0.7,
    "upper_prop_factor": 1.2,
}

FIT_RANGE_FACTOR_ALIASES = {
    "lower_speed_scaler": "lower_speed_factor",
    "upper_speed_scaler": "upper_speed_factor",
    "lower_res_scaler": "lower_res_factor",
    "upper_res_scaler": "upper_res_factor",
    "lower_resistance_factor": "lower_res_factor",
    "upper_resistance_factor": "upper_res_factor",
    "lower_resistance_scaler": "lower_res_factor",
    "upper_resistance_scaler": "upper_res_factor",
    "lower_prop_scaler": "lower_prop_factor",
    "upper_prop_scaler": "upper_prop_factor",
    "lower_prop_power_factor": "lower_prop_factor",
    "upper_prop_power_factor": "upper_prop_factor",
    "lower_prop_power_scaler": "lower_prop_factor",
    "upper_prop_power_scaler": "upper_prop_factor",
}

FIPSPO_TI_ITERATIONS_DEFAULT = 5

FIT_ERROR_REPORT_COLUMNS = (
    "model",
    "quantity",
    "unit",
    "scope",
    "fit_subset",
    "min_fit_speed_mps",
    "max_fit_speed_mps",
    "min_fit_resistance_mn",
    "max_fit_resistance_mn",
    "min_fit_prop_power_mw",
    "max_fit_prop_power_mw",
    "min_fitted_value",
    "max_fitted_value",
    "worst_abs_error",
    "average_abs_error",
    "mean_abs_value",
    "worst_abs_error_pct_of_mean_abs_value",
    "average_abs_error_pct_of_mean_abs_value",
    "sample_count",
)


def _normalize_optimizer_selection(value):
    if value in (None, ""):
        return None

    try:
        optimizer = normalize_optimizer_id(
            value,
            allowed_ids=SELECTABLE_OPTIMIZER_IDS,
            allow_all=True,
        )
    except ValueError as exc:
        choices = optimizer_choice_text()
        raise ValueError(f"optimizer must be one of: {choices}") from exc

    return None if optimizer == ALL_OPTIMIZERS else optimizer


def _optimizer_arg(value):
    try:
        if normalize_optimizer_id(value, allow_all=True) == ALL_OPTIMIZERS:
            return ALL_OPTIMIZERS
        return _normalize_optimizer_selection(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run a CVXship optimization case and store configs/results in a run folder."
    )
    parser.add_argument("--case", type=Path, default=None, help="Case directory containing ship/map/itinerary/weather TOMLs.")
    parser.add_argument("--resume-batch", type=Path, default=None, help="Resume a previous scenario batch directory.")
    parser.add_argument("--variant", help="Scenario or weather variant name to run.")
    parser.add_argument("--solver-verbose", dest="solver_verbose", action="store_true", default=None)
    parser.add_argument("--quiet-solver", dest="solver_verbose", action="store_false")
    parser.add_argument(
        "--optimizer",
        "--o",
        dest="optimizer",
        type=_optimizer_arg,
        default=None,
        help=(
            "Run one optimizer after shared baselines/preflight. "
            f"Choices: {optimizer_choice_text()}."
        ),
    )
    parser.add_argument("--path-generator", choices=["shortest", "saved"], default=None)
    parser.add_argument(
        "--BIG",
        dest="plot_text_size",
        action="store_const",
        const="big",
        default=None,
        help="Use the previous presentation-sized plot text instead of IEEE-sized text.",
    )
    args = parser.parse_args(argv)
    if args.resume_batch is None and args.case is None:
        parser.error("--case is required unless --resume-batch is used.")
    if args.resume_batch is not None and args.case is not None:
        parser.error("--resume-batch cannot be combined with --case.")
    if args.resume_batch is not None and args.variant is not None:
        parser.error("--resume-batch cannot be combined with --variant.")
    return args


def _option(cli_value, toml_options, key, default):
    if cli_value is not None:
        return cli_value
    if key in toml_options:
        return toml_options[key]
    return default


def _run_bool_option(toml_options, keys, default):
    for key in keys:
        if key in toml_options:
            return bool(toml_options[key])
    return bool(default)


def _fipspo_ti_iteration_count(toml_options):
    raw_value = dict(toml_options or {}).get(
        "fipspo_ti_iterations",
        FIPSPO_TI_ITERATIONS_DEFAULT,
    )
    if isinstance(raw_value, bool):
        raise ValueError("[run].fipspo_ti_iterations must be a positive integer.")
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "[run].fipspo_ti_iterations must be a positive integer."
        ) from exc
    if value < 1:
        raise ValueError("[run].fipspo_ti_iterations must be at least 1.")
    return value


def _fit_range_factor_options(toml_options, *, ignore_factors=False):
    factors = {} if ignore_factors else dict(FIT_RANGE_FACTOR_DEFAULTS)
    seen = {}

    for raw_key, raw_value in dict(toml_options or {}).items():
        key = FIT_RANGE_FACTOR_ALIASES.get(raw_key, raw_key)
        if key not in FIT_RANGE_FACTOR_DEFAULTS:
            allowed = ", ".join(sorted(FIT_RANGE_FACTOR_DEFAULTS))
            raise ValueError(f"Unknown [fit_range] option {raw_key!r}. Use one of: {allowed}.")
        if ignore_factors:
            continue
        if key in seen:
            raise ValueError(
                f"Duplicate [fit_range] option for {key!r}: "
                f"{seen[key]!r} and {raw_key!r}."
            )

        try:
            factor = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"[fit_range].{raw_key} must be numeric, got {raw_value!r}.") from exc
        if not np.isfinite(factor):
            raise ValueError(f"[fit_range].{raw_key} must be finite, got {raw_value!r}.")
        if factor < 0.0:
            raise ValueError(f"[fit_range].{raw_key} must be nonnegative, got {factor}.")
        if key.startswith("upper_") and factor <= 0.0:
            raise ValueError(f"[fit_range].{raw_key} must be greater than zero, got {factor}.")

        factors[key] = factor
        seen[key] = raw_key

    return factors


def _fit_range_options(toml_options):
    options = dict(toml_options or {})
    fit_all_operating_range = options.pop("fit_all_operating_range", False)
    if not isinstance(fit_all_operating_range, bool):
        raise ValueError("[fit_range].fit_all_operating_range must be true or false.")
    return fit_all_operating_range, _fit_range_factor_options(
        options, ignore_factors=fit_all_operating_range
    )


def _path_option(value, base_dir=None):
    if value in (None, ""):
        return None
    path = Path(value)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path.resolve()


def _normalize_path_generator(value):
    path_generator = str(value).lower()
    if path_generator in {"saved_path", "path_solution"}:
        return "saved"
    if path_generator not in {"shortest", "saved"}:
        raise ValueError("path_generator must be one of: shortest, saved")
    return path_generator


def _path_generation_label(generator):
    if generator == "shortest":
        return "shortest path"
    if generator == "saved":
        return "saved path"
    return str(generator)


def _path_candidate_key(generator):
    return str(generator)


def _fixed_path_optimizer_ids_for_dimensions(resolved_dimensions):
    keys = [SPACS, GREEDY, FIPSPO_TI]
    if resolved_dimensions in ("1D", "both"):
        keys.extend([FIPSPO_SEQ_TI, FIPSPO_SA, FIPSPO_SEQ_SA, FIPSPO_ST, FIPSPO_SEQ_ST])
    return keys


def _joint_path_optimizers_for_dimensions(resolved_dimensions):
    if resolved_dimensions == "1D":
        return ()
    discrete = (
        (JOPSPO_D, JointPathDiscreteSpeedPowerOptimizer),
        (JOPSPO_SEQ_D, JointPathSequentialDiscreteSpeedPowerOptimizer),
    )
    if resolved_dimensions == "2D":
        return discrete
    return (
        *discrete,
        (JOPSPO_C, JointPathContinuousSpeedPowerOptimizer),
        (JOPSPO_SEQ_C, JointPathSequentialContinuousSpeedPowerOptimizer),
    )


def _path_scoped_key(path_key, optimizer_id, *, use_path_scope):
    return f"{path_key}__{optimizer_id}" if use_path_scope else optimizer_id


def _run_path_option(run_toml_options, key, case_dir):
    return _path_option(run_toml_options.get(key), base_dir=case_dir)


def _resolve_path_options(args, run_toml_options, case_dir):
    path_solution_json = _run_path_option(
        run_toml_options,
        "path_solution_json",
        case_dir,
    )
    path_generator_raw = _option(args.path_generator, run_toml_options, "path_generator", None)
    path_generator = _normalize_path_generator(
        path_generator_raw
        if path_generator_raw is not None
        else ("saved" if path_solution_json is not None else "shortest")
    )

    if path_generator == "saved" and path_solution_json is None:
        raise ValueError("path_generator='saved' requires [run].path_solution_json.")

    return SimpleNamespace(
        path_generator=path_generator,
        path_solution_json=path_solution_json,
    )


def _failed_optimizer_summary(optimizer, first_stage_optimizer):
    solver_status = getattr(optimizer, "solver_status", None)
    failure_reason = getattr(optimizer, "failure_reason", None)
    if solver_status is None and isinstance(failure_reason, str) and failure_reason.startswith("solver_status:"):
        solver_status = failure_reason.split(":", 1)[1]

    return SimpleNamespace(
        estimated_cost=None,
        optimizer_propulsion_energy_mwh=getattr(optimizer, "optimizer_propulsion_energy_mwh", None),
        solve_time=getattr(optimizer, "solve_time", None),
        zone_membership_binary_count=getattr(
            optimizer,
            "zone_membership_binary_count",
            None,
        ),
        first_stage_optimizer=first_stage_optimizer,
        is_valid=False,
        solver_status=solver_status or "",
        failure_reason=failure_reason or "",
    )


def _cost_or_nan(sol):
    if sol is None:
        return np.nan
    try:
        return float(getattr(sol, "estimated_cost", np.nan))
    except (TypeError, ValueError):
        return np.nan


def _cost_label(sol, width=None):
    cost = _cost_or_nan(sol)
    text = "n/a" if not np.isfinite(cost) else f"{cost:.6f}"
    if width is None:
        return text
    return f"{text:>{width}s}"


def _status_or_na(sol):
    if sol is None:
        return "n/a"
    return solution_solver_status(sol) or "n/a"


def _validity_or_na(sol):
    if sol is None:
        return "n/a"
    return "valid" if getattr(sol, "is_valid", True) else "invalid"


def _is_feasible_evaluated_solution(sol):
    return (
        sol is not None
        and bool(getattr(sol, "is_valid", True))
        and np.isfinite(_cost_or_nan(sol))
    )


def _best_feasible_iteration_record(iteration_records):
    feasible = [
        record
        for record in iteration_records
        if _is_feasible_evaluated_solution(record.get("evaluated_solution"))
    ]
    if not feasible:
        return None
    return min(feasible, key=lambda record: float(record["evaluated_cost"]))


def _row_value(row, key, default=""):
    value = row.get(key, default)
    if value is None:
        return default
    return value


def _row_float_label(row, key, *, width=None, suffix=""):
    value = _row_value(row, key, None)
    try:
        number = float(value)
    except (TypeError, ValueError):
        text = "n/a"
    else:
        text = "n/a" if not np.isfinite(number) else f"{number:.6f}{suffix}"
    if width is None:
        return text
    return f"{text:>{width}s}"


def _row_int_label(row, key, *, width=None):
    value = _row_value(row, key, None)
    try:
        number = int(value)
    except (TypeError, ValueError):
        text = "n/a"
    else:
        text = str(number)
    if width is None:
        return text
    return f"{text:>{width}s}"


def _format_result_table(summary_rows):
    rows = list(summary_rows or [])
    if not rows:
        return ["[RESULTS] No solution summaries were written."]

    header = (
        f"{'path generation':<16s} {'speed-power':<28s} "
        f"{'path_s':>10s} {'cost':>14s} {'solve_s':>10s} "
        f"{'zone_bins':>9s} {'valid':>8s} {'solver':>18s} "
        f"{'warns':>7s} {'errors':>7s}"
    )
    lines = [
        "[RESULTS] Run result table",
        header,
        "-" * len(header),
    ]
    for row in rows:
        path_generation = str(_row_value(row, "path_generation", ""))[:16]
        label = str(
            _row_value(
                row,
                "speed_power",
                _row_value(row, "label", _row_value(row, "key", "")),
            )
        )[:28]
        is_valid = bool(_row_value(row, "is_valid", True))
        validity = "valid" if is_valid else "invalid"
        solver_status = str(_row_value(row, "solver_status", "") or "n/a")[:18]
        warning_count = int(_row_value(row, "validation_warning_count", 0) or 0)
        error_count = int(_row_value(row, "validation_error_count", 0) or 0)
        fit_warning_count = int(_row_value(row, "fit_range_warning_count", 0) or 0)
        warning_text = (
            str(warning_count)
            if fit_warning_count == 0
            else f"{warning_count}+{fit_warning_count}f"
        )
        lines.append(
            f"{path_generation:<16s} "
            f"{label:<28s} "
            f"{_row_float_label(row, 'path_generation_time_s', width=10)} "
            f"{_row_float_label(row, 'estimated_cost', width=14)} "
            f"{_row_float_label(row, 'solve_time', width=10)} "
            f"{_row_int_label(row, 'zone_membership_binary_count', width=9)} "
            f"{validity:>8s} "
            f"{solver_status:>18s} "
            f"{warning_text:>7s} "
            f"{error_count:>7d}"
        )
    return lines


def _print_result_table(summary_rows):
    for line in _format_result_table(summary_rows):
        log.progress("%s", line)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint_file(path, base_dir=None):
    path = path.resolve()
    rel = str(path.relative_to(base_dir)) if base_dir is not None else str(path)
    if not path.exists():
        return {"path": rel, "exists": False}
    stat = path.stat()
    return {
        "path": rel,
        "exists": True,
        "size_bytes": stat.st_size,
        "sha256": _sha256(path),
    }


def _case_input_fingerprint(run_context):
    source_dir = run_context.case_dir
    if source_dir is None:
        return []

    records = []
    for name in ("case.toml", "ship.toml", "map.toml", "itinerary.toml", "weather.toml"):
        records.append(_fingerprint_file(source_dir / name, base_dir=source_dir))

    map_dir = source_dir / "map"
    if map_dir.exists():
        for path in sorted(p for p in map_dir.rglob("*") if p.is_file()):
            records.append(_fingerprint_file(path, base_dir=source_dir))

    return records


def _weather_file_fingerprint(run_context):
    return {
        key: _fingerprint_file(path)
        for key, path in sorted(run_context.weather_files.items())
    }


def _fit_range_metadata(fit_range):
    return {
        "min_speed": float(fit_range.min_speed),
        "max_speed": float(fit_range.max_speed),
        "min_resistance": float(fit_range.min_resistance),
        "max_resistance": float(fit_range.max_resistance),
        "min_prop_power": float(fit_range.min_prop_power),
        "max_prop_power": float(fit_range.max_prop_power),
    }


def _cache_metadata(
    run_context,
    fit_range,
    model,
    *,
    case_inputs=None,
    weather_files=None,
    **extra,
):
    return {
        "schema": 1,
        "case_name": run_context.case_name,
        "case_dir": str(run_context.case_dir) if run_context.case_dir is not None else None,
        "model": model,
        "fit_range": _fit_range_metadata(fit_range),
        "case_inputs": case_inputs if case_inputs is not None else _case_input_fingerprint(run_context),
        "weather_files": weather_files if weather_files is not None else _weather_file_fingerprint(run_context),
        "weather_override": getattr(run_context, "weather_override", None),
        "extra": extra,
    }


def _run_relative_path(run_context, path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(run_context.run_dir))
    except ValueError:
        return str(path)


def _write_fipspo_ti_iteration_diagnostics(run_context, optimizer_key, iteration_records, *, speed_only=False):
    diagnostics_dir = run_context.run_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    path = diagnostics_dir / f"{optimizer_key}_iterations.csv"
    objective_fields = ("optimizer_propulsion_energy_mwh",) if speed_only else ("optimizer_estimated_cost", "evaluated_cost")
    fieldnames = [
        "iteration",
        "optimizer_key",
        "label",
        "path_generation",
        *objective_fields,
        "optimizer_solve_time",
        "cumulative_solve_time",
        "solver_status",
        *(() if speed_only else ("evaluator_feasible",)),
        "selected_best",
        "failure_reason",
        *(() if speed_only else ("solution_file",)),
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in iteration_records:
            writer.writerow({key: record.get(key, "") for key in fieldnames})
    return path


def _plot_fipspo_ti_iteration_diagnostics(
    run_context,
    optimizer_key,
    iteration_records,
    *,
    best_record=None,
    save_plots=True,
    show_plots=False,
    plot_text_size="default",
    speed_only=False,
):
    if not save_plots or not iteration_records:
        return None
    directory = run_context.plots_dir / "diagnostics"
    best_iteration = None if best_record is None else best_record.get("iteration")
    objective_key = "optimizer_propulsion_energy_mwh" if speed_only else "evaluated_cost"
    return plot_iteration_objective(
        [record["iteration"] for record in iteration_records],
        [record.get(objective_key, np.nan) for record in iteration_records],
        best_iteration=best_iteration,
        show=show_plots,
        directory=directory,
        filename=f"{optimizer_key}_iteration_objective",
        text_size=plot_text_size,
        propulsion_energy=speed_only,
    )


def _save_path_artifacts(run_context, path_generator, path_obj, *, path_key=None):
    if path_obj.sol is None:
        raise RuntimeError("Cannot save path artifacts before path.compute().")

    routes_dir = run_context.run_dir / "routes"
    if path_key:
        routes_dir = routes_dir / str(path_key)
    routes_dir.mkdir(parents=True, exist_ok=True)

    sol = path_obj.sol
    path_solution_file = routes_dir / "path_solution.json"
    payload = {
        "schema": 1,
        "generator": str(path_generator),
        "status": sol.status,
        "total_distance": float(sol.total_distance),
        "waypoint_units": "km in CVXship map frame [x_east, y_north]",
        "waypoints": np.asarray(sol.waypoints, dtype=float).tolist(),
        "set_sequence": [int(z) for z in sol.set_sequence],
    }
    with path_solution_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")

    csv_path = routes_dir / "path_waypoints.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("point_index,x_km,y_km,next_set_id\n")
        waypoints = np.asarray(sol.waypoints, dtype=float)
        set_sequence = [int(z) for z in sol.set_sequence]
        for i, point in enumerate(waypoints):
            next_set = set_sequence[i] if i < len(set_sequence) else ""
            f.write(f"{i},{point[0]:.12g},{point[1]:.12g},{next_set}\n")

    artifacts = {
        "path_solution_json": str(path_solution_file),
        "path_solution_json_relative": _run_relative_path(run_context, path_solution_file),
        "path_waypoints_csv": str(csv_path),
        "path_waypoints_csv_relative": _run_relative_path(run_context, csv_path),
    }
    return artifacts


def _collect_fit_error_report_rows(model_records):
    rows = []
    for model_name, model in model_records:
        if model is None:
            continue
        report_row = getattr(model, "fit_error_report_row", None)
        if report_row is None:
            continue
        row = report_row(model_name=model_name)
        if row is not None:
            rows.append(row)
    return rows


def _write_fit_error_report(run_context, model_records):
    rows = _collect_fit_error_report_rows(model_records)
    if not rows:
        return None

    report_dir = run_context.plots_dir / "fits"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "fit_error_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIT_ERROR_REPORT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    relative_path = _run_relative_path(run_context, report_path)
    update_manifest(run_context, {"fit_error_report_csv": relative_path})
    log.progress("[RUN] Saved fit error report to %s", report_path)
    return report_path


def _batch_slug(value):
    text = str(value or "batch").strip().lower()
    out = []
    for ch in text:
        out.append(ch if ch.isalnum() or ch in "._-" else "_")
    text = "".join(out).strip("._-")
    return text or "batch"


def _selected_scenarios(case_dir, variant):
    scenarios = load_case_scenarios(
        case_dir,
        apply_run_filter=variant in (None, ""),
    )
    if variant in (None, ""):
        return scenarios

    variant = str(variant)
    if not scenarios:
        return [{"name": variant, "weather_variant": variant}]

    exact = [scenario for scenario in scenarios if str(scenario.get("name")) == variant]
    if exact:
        return [dict(exact[0])]

    by_weather = [
        scenario
        for scenario in scenarios
        if str(scenario.get("weather_variant", scenario.get("name"))) == variant
    ]
    if len(by_weather) == 1:
        return [dict(by_weather[0])]
    if len(by_weather) > 1:
        names = ", ".join(str(s["name"]) for s in by_weather)
        raise ValueError(
            f"--variant {variant!r} matches multiple scenarios by weather_variant: {names}. "
            "Use the scenario name instead."
        )

    available = ", ".join(str(s["name"]) for s in scenarios)
    raise ValueError(f"Unknown scenario variant {variant!r}. Available scenarios: {available}.")


def _active_weather_variant(active_scenario, cli_variant):
    if active_scenario is not None:
        return active_scenario.get("weather_variant") or active_scenario.get("name")
    if cli_variant not in (None, ""):
        return str(cli_variant)
    return None


def _resolve_optimizer_plan(args, run_toml_options):
    resolved_dimensions = str(run_toml_options.get("dimensions", dimensions))
    if resolved_dimensions not in {"1D", "2D", "both"}:
        raise ValueError("dimensions must be one of: 1D, 2D, both")

    selected_optimizer = _normalize_optimizer_selection(
        _option(args.optimizer, run_toml_options, "optimizer", None)
    )
    if selected_optimizer is not None:
        if selected_optimizer in _fixed_path_optimizer_ids_for_dimensions("1D"):
            resolved_dimensions = "1D"
        elif selected_optimizer in {JOPSPO_D, JOPSPO_SEQ_D}:
            resolved_dimensions = "2D"
        else:
            resolved_dimensions = "both"

    return selected_optimizer, resolved_dimensions


def _expected_optimizer_keys(args, run_toml_options):
    selected_optimizer, resolved_dimensions = _resolve_optimizer_plan(
        args,
        run_toml_options,
    )
    path_generator_raw = _option(args.path_generator, run_toml_options, "path_generator", None)
    path_solution_json = run_toml_options.get("path_solution_json")
    path_generator = _normalize_path_generator(
        path_generator_raw
        if path_generator_raw is not None
        else ("saved" if path_solution_json is not None else "shortest")
    )

    use_path_scope = False
    fixed_path_generators = [path_generator]
    if selected_optimizer is None:
        fixed_optimizer_ids = _fixed_path_optimizer_ids_for_dimensions(resolved_dimensions)
    else:
        fixed_optimizer_ids = [SPACS, GREEDY]
        if selected_optimizer != FIPSPO_SEQ_TI:
            fixed_optimizer_ids.append(FIPSPO_TI)
        if (
            selected_optimizer in _fixed_path_optimizer_ids_for_dimensions(resolved_dimensions)
            and selected_optimizer not in fixed_optimizer_ids
        ):
            fixed_optimizer_ids.append(selected_optimizer)
    keys = []
    for generator in fixed_path_generators:
        path_key = _path_candidate_key(generator)
        for optimizer_id in fixed_optimizer_ids:
            keys.append(
                _path_scoped_key(path_key, optimizer_id, use_path_scope=use_path_scope)
            )

    if selected_optimizer is not None:
        if selected_optimizer not in keys:
            keys.append(selected_optimizer)
        return keys

    keys.extend(optimizer_id for optimizer_id, _ in _joint_path_optimizers_for_dimensions(resolved_dimensions))
    return keys


def _summary_rows_from_csv(path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _completed_keys_for_run(run_dir):
    return {
        str(row.get("key") or "")
        for row in _summary_rows_from_csv(Path(run_dir) / "summary.csv")
        if row.get("key")
    }


def _read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path, payload):
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
        f.write("\n")


def _update_batch_scenario(manifest_path, scenario_name, updates):
    manifest_path = Path(manifest_path)
    manifest = _read_json(manifest_path)
    scenarios = manifest.setdefault("scenarios", {})
    record = scenarios.setdefault(str(scenario_name), {"name": str(scenario_name)})
    record.update(updates)
    _write_json(manifest_path, manifest)


def _unique_batch_dir(name):
    base = RESULTS / "batches"
    base.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    slug = _batch_slug(name)
    candidate = base / f"{timestamp}_{slug}"
    i = 2
    while candidate.exists():
        candidate = base / f"{timestamp}_{slug}_{i}"
        i += 1
    candidate.mkdir(parents=True)
    return candidate


def _child_args_for_variant(original_args, variant):
    args = list(original_args)
    if "--variant" not in args:
        args.extend(["--variant", str(variant)])
    return args


def _run_child(args, *, manifest_path, scenario_name, resume_run_dir=None):
    env = os.environ.copy()
    env["CVXSHIP_SINGLE_RUN"] = "1"
    env["CVXSHIP_BATCH_MANIFEST"] = str(manifest_path)
    env["CVXSHIP_BATCH_SCENARIO"] = str(scenario_name)
    if resume_run_dir is not None:
        env["CVXSHIP_RESUME_RUN_DIR"] = str(resume_run_dir)

    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    return subprocess.run(cmd, cwd=Path(__file__).resolve().parent, env=env).returncode


def _batch_record_is_complete(record):
    expected = set(record.get("expected_optimizers") or [])
    run_dir = record.get("run_dir")
    if not expected or not run_dir:
        return record.get("status") == "completed"
    completed = _completed_keys_for_run(run_dir)
    return expected.issubset(completed)


def _write_batch_slack_summary(batch_dir, scenario_records):
    report = RelaxationSlackReport(batch_dir / "relaxation_slack")
    report.write_summary(sample_directories=(
        Path(record["run_dir"]) / "relaxation_slack"
        for record in scenario_records.values()
        if record.get("run_dir")
    ))
    log.progress("[BATCH] Relaxation slack summary: %s", report.directory / "summary.csv")


def _run_case_batch(args, scenarios):
    run_toml_options = load_case_run_options(args.case)
    expected = _expected_optimizer_keys(args, run_toml_options)
    batch_dir = _unique_batch_dir(Path(args.case).name)
    manifest_path = batch_dir / "manifest.json"
    original_args = list(sys.argv[1:])
    scenario_records = {}
    for scenario in scenarios:
        name = str(scenario["name"])
        scenario_records[name] = {
            "name": name,
            "status": "pending",
            "scenario": scenario,
            "weather_variant": scenario.get("weather_variant", name),
            "expected_optimizers": expected,
        }

    _write_json(
        manifest_path,
        {
            "schema": 1,
            "status": "running",
            "case_dir": str(Path(args.case).resolve()),
            "original_args": original_args,
            "scenario_order": [str(s["name"]) for s in scenarios],
            "scenarios": scenario_records,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    )

    log.progress("[BATCH] Starting scenario batch: %s", batch_dir)
    failures = 0
    for scenario in scenarios:
        name = str(scenario["name"])
        _update_batch_scenario(manifest_path, name, {"status": "running"})
        child_args = _child_args_for_variant(original_args, name)
        code = _run_child(child_args, manifest_path=manifest_path, scenario_name=name)
        record = _read_json(manifest_path)["scenarios"][name]
        if code == 0 and _batch_record_is_complete(record):
            _update_batch_scenario(manifest_path, name, {"status": "completed"})
            log.progress("[BATCH] Completed scenario %s", name)
        else:
            failures += 1
            _update_batch_scenario(
                manifest_path,
                name,
                {"status": "failed", "returncode": code},
            )
            log.error("[BATCH] Scenario %s failed with return code %s", name, code)

    manifest = _read_json(manifest_path)
    manifest["status"] = "failed" if failures else "completed"
    manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_batch_slack_summary(batch_dir, manifest["scenarios"])
    _write_json(manifest_path, manifest)
    log.progress("[BATCH] Batch manifest: %s", manifest_path)
    return 1 if failures else 0


def _resume_batch(batch_path):
    batch_path = Path(batch_path).resolve()
    manifest_path = batch_path / "manifest.json" if batch_path.is_dir() else batch_path
    manifest = _read_json(manifest_path)
    original_args = list(manifest.get("original_args") or [])
    scenario_order = list(manifest.get("scenario_order") or manifest.get("scenarios", {}).keys())
    scenarios = manifest.get("scenarios", {})

    log.progress("[BATCH] Resuming scenario batch: %s", manifest_path.parent)
    failures = 0
    for name in scenario_order:
        record = scenarios[str(name)]
        if _batch_record_is_complete(record):
            _update_batch_scenario(manifest_path, name, {"status": "completed"})
            log.progress("[BATCH] Skipping completed scenario %s", name)
            continue

        run_dir = record.get("run_dir")
        _update_batch_scenario(manifest_path, name, {"status": "running"})
        child_args = _child_args_for_variant(original_args, name)
        code = _run_child(
            child_args,
            manifest_path=manifest_path,
            scenario_name=name,
            resume_run_dir=run_dir if run_dir else None,
        )
        updated = _read_json(manifest_path)["scenarios"][str(name)]
        if code == 0 and _batch_record_is_complete(updated):
            _update_batch_scenario(manifest_path, name, {"status": "completed"})
            log.progress("[BATCH] Completed scenario %s", name)
        else:
            failures += 1
            _update_batch_scenario(
                manifest_path,
                name,
                {"status": "failed", "returncode": code},
            )
            log.error("[BATCH] Scenario %s failed with return code %s", name, code)

    manifest = _read_json(manifest_path)
    all_completed = all(
        _batch_record_is_complete(record)
        for record in manifest.get("scenarios", {}).values()
    )
    manifest["status"] = "completed" if all_completed and not failures else "failed"
    manifest["resumed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_batch_slack_summary(manifest_path.parent, manifest["scenarios"])
    _write_json(manifest_path, manifest)
    return 1 if failures else 0


if __name__ == "__main__":
    args = _parse_args()
    if args.resume_batch is not None:
        sys.exit(_resume_batch(args.resume_batch))

    selected_scenarios = _selected_scenarios(args.case, args.variant)
    if (
        len(selected_scenarios) > 1
        and os.environ.get("CVXSHIP_SINGLE_RUN") != "1"
    ):
        sys.exit(_run_case_batch(args, selected_scenarios))

    active_scenario = selected_scenarios[0] if selected_scenarios else None
    active_weather_variant = _active_weather_variant(active_scenario, args.variant)
    resume_run_dir = os.environ.get("CVXSHIP_RESUME_RUN_DIR")

    run_toml_options = load_case_run_options(args.case)
    output_toml_options = load_case_output_options(args.case)
    cache_toml_options = load_case_cache_options(args.case)
    fit_range_toml_options = load_case_fit_range_options(args.case)

    new_weather = bool(run_toml_options.get("new_weather", new_weather))
    new_ship = bool(run_toml_options.get("new_ship", new_ship))
    selected_optimizer, dimensions = _resolve_optimizer_plan(args, run_toml_options)
    solver_verbose = bool(_option(args.solver_verbose, run_toml_options, "solver_verbose", solver_verbose))
    solve_time_limit_seconds = log.solve_time_limit_seconds_from_options(run_toml_options)
    log.set_solve_time_limit_seconds(solve_time_limit_seconds)
    unit_commitment = bool(run_toml_options.get("unit_commitment", unit_commitment))
    prefer_cheaper_generators = bool(run_toml_options.get("prefer_cheaper_generators", False))
    fipspo_ti_iterations = _fipspo_ti_iteration_count(run_toml_options)
    ordered_sets = _run_bool_option(
        run_toml_options,
        ("ordered_sets",),
        True,
    )
    path_options = _resolve_path_options(args, run_toml_options, args.case)
    path_generator = path_options.path_generator
    path_solution_json = path_options.path_solution_json
    save_plots = bool(output_toml_options.get("save_plots", True))
    show_plots = bool(output_toml_options.get("show_plots", False))
    plot_text_size = normalize_plot_text_size(
        _option(args.plot_text_size, output_toml_options, "plot_text_size", "default")
    )
    save_solutions = bool(output_toml_options.get("save_solutions", True))
    save_console_log = bool(output_toml_options.get("save_console_log", True))
    cache_scope = str(cache_toml_options.get("scope", "case"))
    fit_all_operating_range, fit_range_factors = _fit_range_options(fit_range_toml_options)
    raw_weather_override = load_weather_override_from_toml(
        args.case,
        active_weather_variant,
    )

    run_options = {
        "case": args.case,
        "variant": args.variant,
        "scenario": active_scenario,
        "weather_variant": active_weather_variant,
        "dimensions": dimensions,
        "new_ship": new_ship,
        "new_weather": new_weather,
        "solver_verbose": solver_verbose,
        "solve_time_limit_seconds": solve_time_limit_seconds,
        "unit_commitment": unit_commitment,
        "prefer_cheaper_generators": prefer_cheaper_generators,
        "fipspo_ti_iterations": fipspo_ti_iterations,
        "optimizer": selected_optimizer,
        "ordered_sets": ordered_sets,
        "path_generator": path_generator,
        "path_solution_json": str(path_solution_json) if path_solution_json is not None else None,
        "save_plots": save_plots,
        "show_plots": show_plots,
        "plot_text_size": plot_text_size,
        "save_solutions": save_solutions,
        "save_console_log": save_console_log,
        "cache_scope": cache_scope,
        "fit_all_operating_range": fit_all_operating_range,
        "fit_range_factors": fit_range_factors,
        "weather_override": raw_weather_override,
        "resume_run_dir": str(resume_run_dir) if resume_run_dir is not None else None,
    }
    run_context = create_run_context(
        case_dir=args.case,
        run_name=None,
        options=run_options,
        cache_scope=cache_scope,
        scenario=active_scenario,
        weather_variant=active_weather_variant,
        resume_run_dir=resume_run_dir,
    )
    batch_manifest_path = os.environ.get("CVXSHIP_BATCH_MANIFEST")
    batch_scenario_name = os.environ.get("CVXSHIP_BATCH_SCENARIO")
    if batch_manifest_path and batch_scenario_name:
        _update_batch_scenario(
            batch_manifest_path,
            batch_scenario_name,
            {
                "status": "running",
                "run_id": run_context.run_id,
                "run_dir": str(run_context.run_dir),
                "scenario": active_scenario,
                "weather_variant": active_weather_variant,
                "expected_optimizers": _expected_optimizer_keys(args, run_toml_options),
            },
        )
    atexit.register(mark_failed_if_running, run_context)
    log.configure_run_logging(
        debug_log_path=run_context.debug_log_path,
        warnings_errors_log_path=run_context.warnings_errors_log_path,
        console_log_path=run_context.console_log_path if save_console_log else None,
        console_verbose=solver_verbose,
    )
    atexit.register(log.shutdown_run_logging)

    log.progress("[RUN] Starting %s", run_context.run_id)
    log.progress("[RUN] case=%s", run_context.case_name)
    log.progress("[RUN] results=%s", run_context.run_dir)
    log.progress("[RUN] cache=%s", run_context.cache_dir)
    if solve_time_limit_seconds is not None:
        log.progress("[RUN] CVXPY solve time limit=%.0f seconds", solve_time_limit_seconds)

    WIND_MODEL_1D = run_context.cache_path("wind_model_1d")
    WIND_MODEL_2D = run_context.cache_path("wind_model_2d")
    WIND_MODEL_PATH_ALIGNED_2D = run_context.cache_path("wind_model_path_aligned_2d")
    PROPULSION_MODEL = run_context.cache_path("propulsion_model")
    CALM_MODEL = run_context.cache_path("calm_model")

    def attach_run_weather_override_for_plot(solutions):
        weather_override = getattr(run_context, "weather_override", None)
        if weather_override is None:
            return
        try:
            iterable = list(solutions)
        except TypeError:
            iterable = [solutions]
        for sol in iterable:
            if sol is None:
                continue
            try:
                setattr(sol, "weather_override", weather_override)
            except (AttributeError, TypeError):
                pass

    def maybe_plot_solutions(solutions, *plot_args, **plot_kwargs):
        if not save_plots:
            return None
        attach_run_weather_override_for_plot(solutions)
        plot_kwargs["output_root"] = run_context.plots_dir
        plot_kwargs.setdefault("show", show_plots)
        plot_kwargs.setdefault("text_size", plot_text_size)
        return plot_solutions(solutions, *plot_args, **plot_kwargs)

    def maybe_plot_sets_and_points(*plot_args, **plot_kwargs):
        if not save_plots:
            return None
        plot_kwargs["output_root"] = run_context.plots_dir
        plot_kwargs.setdefault("show", show_plots)
        plot_kwargs.setdefault("text_size", plot_text_size)
        return plot_sets_and_points(*plot_args, **plot_kwargs)

    fit_plots_dir = run_context.plots_dir / "fits"

    def maybe_plot_wind_fit(wind_model, kind, filename, plot_type="heatmaps"):
        if not save_plots or wind_model is None:
            return None
        plot = getattr(wind_model, f"plot_{kind}_fit_{plot_type}", None)
        if plot is None:
            return None
        return plot(
            show=show_plots,
            directory=fit_plots_dir,
            filename=filename,
            text_size=plot_text_size,
        )

    all_solution_comparison_dir = "all_sol_compared"

    def optimizer_vs_evaluated_variables_dir(optimizer_name):
        return f"optimizer_vs_evaluated_variables/{optimizer_name}"

    solution_records = []
    resume_mode = resume_run_dir is not None
    summary_rows = (
        _summary_rows_from_csv(run_context.run_dir / "summary.csv")
        if resume_mode
        else []
    )
    completed_solution_keys = {
        str(row.get("key") or "")
        for row in summary_rows
        if row.get("key")
    }
    if summary_rows:
        log.progress(
            "[RUN] Loaded %d existing solution summary rows for resume",
            len(summary_rows),
        )

    fit_range_report_path = write_fit_range_report(run_context, summary_rows)
    update_manifest(run_context, {"fit_range_report_csv": fit_range_report_path.name})
    log.progress("[RUN] Fit range report: %s", fit_range_report_path)

    def should_run_optimizer(optimizer_name):
        return selected_optimizer is None or selected_optimizer == optimizer_name

    def optimizer_is_done(optimizer_name):
        return resume_mode and optimizer_name in completed_solution_keys

    def save_evaluated_solutions(*records):
        new_rows = []
        comparisons_by_key = {}
        for record in records:
            if len(record) == 3:
                key, label, sol = record
                path_generation_for_row = None
                path_generation_time_for_row = None
            elif len(record) == 5:
                key, label, sol, path_generation_for_row, path_generation_time_for_row = record
            else:
                raise ValueError(
                    "solution records must be (key, label, sol) or "
                    "(key, label, sol, path_generation, path_generation_time_s)."
                )
            if optimizer_is_done(key):
                log.progress("[RUN] Skipping saved %s result already present in summary", label)
                continue
            row = save_solution_record(
                run_context,
                key,
                label,
                sol,
                save_solutions=save_solutions,
                path_generation=path_generation_for_row,
                path_generation_time_s=path_generation_time_for_row,
            )
            if row is None:
                continue
            solution_records.append((key, label, sol, path_generation_for_row))
            summary_rows.append(row)
            completed_solution_keys.add(key)
            new_rows.append(row)
            comparisons_by_key[key] = getattr(sol, "fit_range_comparisons", {}) or {}

        if new_rows:
            write_fit_range_report(run_context, summary_rows, comparisons_by_key)
            write_run_summary_files(run_context, summary_rows)
            artifact = "pickle(s)" if save_solutions else "summary row(s)"
            log.progress(
                "[RUN] Saved %d solution %s; summary now has %d rows",
                len(new_rows),
                artifact,
                len(summary_rows),
            )
        return new_rows

    clear_debug_reports()
    relaxation_slack_report = RelaxationSlackReport(run_context.run_dir / "relaxation_slack")
    relaxation_slack_report.write_summary()
    log.progress("[RUN] Loading case inputs")
    map = load_map(case_dir=run_context.case_dir)
    itinerary = load_itinerary(map, case_dir=run_context.case_dir, scenario=active_scenario)
    states = load_states(map, itinerary)
    ship = load_ship(case_dir=run_context.case_dir)
    x, y, _ = dx_dy_km(map, itinerary.transits[-1].lat, itinerary.transits[-1].lon)
    shortest_generation_time_s = None

    spacs_reference_path = None
    weather_override = None
    if raw_weather_override is not None:
        log.progress("[RUN] Preparing synthetic weather override against SPaCS route")
        spacs_reference_path = ShortestPath(
            map=map,
            itinerary=itinerary,
            states=states,
            weather=None,
            ship=ship,
        )
        trajectory_start = time.perf_counter()
        spacs_reference_path.compute([x, y], verbose=solver_verbose)
        shortest_generation_time_s = time.perf_counter() - trajectory_start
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
        for z, vector in weather_override.get("vectors_by_set", {}).items():
            log.progress(
                "[RUN] Synthetic weather override set=%s window=%s..%s "
                "wind=(%.3f, %.3f) current=(%.3f, %.3f)",
                z,
                weather_override["start"],
                weather_override["end"],
                vector["wind_x"],
                vector["wind_y"],
                vector["current_x"],
                vector["current_y"],
            )

    weather = weather_from_nc_file(
        map,
        itinerary,
        weather_files=run_context.weather_files,
        weather_override=weather_override,
    )
    log.progress("[RUN] Preparing weather interpolation")
    nc_sources = prepare_nc_interp_source(
        map,
        itinerary,
        weather_files=run_context.weather_files,
        weather_override=weather_override,
    )
    _assert_finite("map.set_ineq", map.set_ineq)
    _assert_finite("map.set_adj", map.set_adj)
    _assert_finite("map.trans_ineq_to", map.trans_ineq_to)
    _assert_finite("map.trans_ineq_from", map.trans_ineq_from)
    _assert_finite("weather.irradiance", weather.irradiance)
    _assert_finite("weather.temperature", weather.temperature)
    _assert_finite("weather.wind_x", weather.wind_x)
    _assert_finite("weather.wind_y", weather.wind_y)
    _assert_finite("weather.current_x", weather.current_x)
    _assert_finite("weather.current_y", weather.current_y)

    def build_path_object(generator):
        if generator == "saved":
            log.progress("[RUN] Loading saved path solution")
            return SavedPath(
                map=map,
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
                map=map,
                itinerary=itinerary,
                states=states,
                weather=weather,
                ship=ship,
            )
        )
        path_obj.weather = weather
        if path_obj.sol is None:
            log.progress("[RUN] Starting shortest-path solve")
        else:
            log.progress("[RUN] Reusing shortest-path solve used for synthetic weather direction")
        return path_obj

    def compute_path_candidate(generator):
        path_obj = build_path_object(generator)
        generation_time_s = 0.0
        if path_obj.sol is None:
            trajectory_start = time.perf_counter()
            path_obj.compute([x, y], verbose=solver_verbose)
            generation_time_s = time.perf_counter() - trajectory_start
        elif generator == "shortest" and shortest_generation_time_s is not None:
            generation_time_s = float(shortest_generation_time_s)

        path_key = _path_candidate_key(generator)
        path_generation = _path_generation_label(generator)
        artifacts = _save_path_artifacts(
            run_context,
            generator,
            path_obj,
            path_key=None,
        )
        artifacts["path_generation_time_s"] = float(generation_time_s)
        artifacts["path_generation"] = path_generation
        log.progress("[RUN] Saved %s path artifacts to %s", path_generation, artifacts["path_solution_json"])
        log.progress(
            "[RUN] Path generation took %.3f seconds (%s)",
            generation_time_s,
            path_generation,
        )
        return SimpleNamespace(
            generator=generator,
            key=path_key,
            path_generation=path_generation,
            path=path_obj,
            path_generation_time_s=float(generation_time_s),
            artifacts=artifacts,
        )

    primary_path_candidate = compute_path_candidate(path_generator)
    path_candidates = [primary_path_candidate]
    path = primary_path_candidate.path
    run_context.trajectory_generation_time_s = float(
        primary_path_candidate.path_generation_time_s
    )
    update_manifest(
        run_context,
        {
            "path_artifacts": primary_path_candidate.artifacts,
            "path_candidates": [
                {
                    "generator": candidate.generator,
                    "key": candidate.key,
                    "path_generation": candidate.path_generation,
                    "path_generation_time_s": candidate.path_generation_time_s,
                    "artifacts": candidate.artifacts,
                }
                for candidate in path_candidates
            ],
            "path_failures": [],
            "trajectory_generation_time_s": run_context.trajectory_generation_time_s,
        },
    )

    path_course_angles = path.compute_course_angles()
    course_angles = np.repeat(path_course_angles[:, None], weather.wind_x.shape[1], axis=1)
    path_set_ids = np.asarray(path.sol.set_sequence, dtype=int)
    set_heading = np.arctan2(
        y - map.set_centroids[:, 1],
        x - map.set_centroids[:, 0],
    )
    set_course_angles = np.repeat(set_heading[:, None], weather.wind_x.shape[1], axis=1)
    for s, z in enumerate(path_set_ids):
        set_course_angles[z, :] = path_course_angles[s]

    # ============================================================
    # 1) Initialize models
    # ============================================================
    log.progress("[RUN] Starting initial model setup")
    fit_range_initial = FitRange.initial_from_ship(ship)

    generatorModels: List[GeneratorModel] = []
    for g in ship.generators:
        gen = GeneratorModel(generator=g)
        generatorModels.append(gen)

    base_wind_model = BaseWindModel(ship, fit_range_initial)

    # ============================================================
    # 2) Compute SPaCS baseline
    # ============================================================
    spacs_label = optimizer_display_label(SPACS)
    greedy_label = optimizer_display_label(GREEDY)
    fipspo_ti_label = optimizer_display_label(FIPSPO_TI)

    log.progress("[RUN] Starting %s baseline", spacs_label)
    spacs = ShortestPathConstantSpeedController(
        map=map,
        itinerary=itinerary,
        states=states,
        weather=weather,
        ship=ship,
        path_sol=path.sol,
        course_angles=course_angles,
    )
    spacs.compute()

    if fit_all_operating_range:
        fit_range = FitRange.full_operating_range(ship)
        log.debug("Full operating fit range: %s", fit_range)
    else:
        spacs.wind_model = base_wind_model
        spacs.propulsion_model = PropulsionModel(
            ship=ship,
            grid_granularity=40,
            pitch_granularity=1,
            fit_range=fit_range_initial,
        )
        spacs.generator_models = generatorModels
        spacs.calm_model = CalmWaterModel(ship=ship, fit_range=fit_range_initial)

        _, spacs_fit_sol, _, _ = compute_non_convex_cost_all_timesteps_nc_interpolated(
            spacs,
            verbose=solver_verbose,
            nc_sources=nc_sources,
            prefer_cheaper_generators=prefer_cheaper_generators,
        )
        if not getattr(spacs_fit_sol, "is_valid", True):
            validation_errors = getattr(spacs_fit_sol, "validation_errors", {}) or {}
            raise RuntimeError(
                f"{spacs_label} evaluated solution is invalid; refusing to build fit range. "
                f"validation_errors={validation_errors}"
            )
        fit_range = FitRange.from_solution(spacs_fit_sol, ship=ship, **fit_range_factors)
        log.debug("Fit range from evaluated %s: %s", spacs_label, fit_range)

    cache_case_inputs = _case_input_fingerprint(run_context)
    cache_weather_files = _weather_file_fingerprint(run_context)
    calm_model_metadata = _cache_metadata(
        run_context,
        fit_range,
        "calm_model",
        case_inputs=cache_case_inputs,
        weather_files=cache_weather_files,
    )
    propulsion_model_metadata = _cache_metadata(
        run_context,
        fit_range,
        "propulsion_model",
        case_inputs=cache_case_inputs,
        weather_files=cache_weather_files,
        propulsion_constraint_schema=3,
    )
    wind_model_1d_metadata = _cache_metadata(
        run_context,
        fit_range,
        "wind_model_1d",
        case_inputs=cache_case_inputs,
        weather_files=cache_weather_files,
        fit_plot_diagnostics_schema=1,
    )
    wind_model_2d_metadata = _cache_metadata(
        run_context,
        fit_range,
        "wind_model_2d",
        case_inputs=cache_case_inputs,
        weather_files=cache_weather_files,
        fit_plot_diagnostics_schema=1,
    )
    wind_model_path_aligned_2d_metadata = _cache_metadata(
        run_context,
        fit_range,
        "wind_model_path_aligned_2d",
        case_inputs=cache_case_inputs,
        weather_files=cache_weather_files,
        ordered_sets=True,
        min_linear_speed_coefficient_mn=WindModelPathAligned2D.min_linear_speed_coefficient_mn,
        fit_plot_diagnostics_schema=1,
    )

    if new_ship:
        log.progress("[RUN] Starting ship model fitting")
        start = time.time()
        calm_model = CalmWaterModel(ship=ship, fit_range=fit_range)
        calm_model.fit_convex_model()

        propulsion_model = PropulsionModel(
            ship=ship,
            grid_granularity=40,
            pitch_granularity=1,
            fit_range=fit_range,
        )

        propulsion_model.fit_convex_model()
        log.debug("Ship model fit took %.3f seconds", time.time() - start)

        save_obj(CALM_MODEL, calm_model, metadata=calm_model_metadata)
        save_obj(PROPULSION_MODEL, propulsion_model, metadata=propulsion_model_metadata)

    else:
        log.progress("[RUN] Loading cached ship model")
        calm_model = load_obj(CALM_MODEL, expected_metadata=calm_model_metadata)
        propulsion_model = load_obj(PROPULSION_MODEL, expected_metadata=propulsion_model_metadata)
        log.debug("Saved ship model loaded; generator cost models use ship.toml.")

    if save_plots:
        calm_model.plot_calm_water_models_ieee(
            nb_points=200,
            fit_if_needed=True,
            show=show_plots,
            output_root=fit_plots_dir,
            text_size=plot_text_size,
            file_format="pdf",
            pad_inches=0.02,
        )
        try:
            propulsion_model.plot_power_fit_heatmaps_pdf(
                show=show_plots,
                directory=fit_plots_dir,
                text_size=plot_text_size,
            )
        except ValueError as exc:
            log.debug("Skipping propulsion power fit PDF: %s", exc)
        try:
            propulsion_model.plot_feasibility_classification_pdf(
                show=show_plots,
                directory=fit_plots_dir,
                text_size=plot_text_size,
            )
        except ValueError as exc:
            log.debug("Skipping propulsion feasibility classification PDF: %s", exc)

    if new_weather:
        log.progress("[RUN] Starting weather model fitting")
        start = time.time()
        if dimensions in ("1D", "2D", "both"):
            wind_model_1D = WindModel1D(ship, fit_range)
            wind_model_1D.fit_convex_models(
                weather.wind_x,
                weather.wind_y,
                set_course_angles,
                diagnostic_wind_samples=getattr(weather, "diagnostic_wind_samples", None),
            )
            save_obj(WIND_MODEL_1D, wind_model_1D, metadata=wind_model_1d_metadata)

        spacs.wind_model = base_wind_model
        spacs.propulsion_model = propulsion_model
        spacs.generator_models = generatorModels
        spacs.calm_model = calm_model

        if dimensions == "2D" or dimensions == "both":
            if ordered_sets:
                set_wind_model_2D = WindModelPathAligned2D(ship, fit_range)
                set_wind_model_2D.fit_convex_models(
                    weather.wind_x,
                    weather.wind_y,
                    set_course_angles,
                    diagnostic_wind_samples=getattr(weather, "diagnostic_wind_samples", None),
                )
                save_obj(
                    WIND_MODEL_PATH_ALIGNED_2D,
                    set_wind_model_2D,
                    metadata=wind_model_path_aligned_2d_metadata,
                )
            else:
                set_wind_model_2D = WindModel2D(ship, fit_range)
                set_wind_model_2D.fit_convex_models(
                    weather.wind_x,
                    weather.wind_y,
                    diagnostic_wind_samples=getattr(weather, "diagnostic_wind_samples", None),
                )
                save_obj(WIND_MODEL_2D, set_wind_model_2D, metadata=wind_model_2d_metadata)

        end = time.time()
        log.debug("Weather model fit took %.3f seconds", end - start)

    else:
        log.progress("[RUN] Loading cached weather models")
        if dimensions in ("1D", "2D", "both"):
            wind_model_1D = load_obj(WIND_MODEL_1D, expected_metadata=wind_model_1d_metadata)
        if dimensions == "2D" or dimensions == "both":
            if ordered_sets:
                set_wind_model_2D = load_obj(
                    WIND_MODEL_PATH_ALIGNED_2D,
                    expected_metadata=wind_model_path_aligned_2d_metadata,
                )
            else:
                set_wind_model_2D = load_obj(WIND_MODEL_2D, expected_metadata=wind_model_2d_metadata)
        log.debug("Saved weather model loaded")

    if dimensions in ("1D", "both"):
        maybe_plot_wind_fit(
            wind_model_1D,
            "worst",
            "wind_fit_worst_abs_error_1d",
            plot_type="lineplot",
        )
        maybe_plot_wind_fit(
            wind_model_1D,
            "best",
            "wind_fit_best_abs_error_1d",
            plot_type="lineplot",
        )

    if dimensions == "2D" or dimensions == "both":
        wind_fit_suffix = "path_aligned_2d" if ordered_sets else "2d"
        maybe_plot_wind_fit(
            set_wind_model_2D,
            "worst",
            f"wind_fit_worst_abs_error_{wind_fit_suffix}",
        )
        maybe_plot_wind_fit(
            set_wind_model_2D,
            "best",
            f"wind_fit_best_abs_error_{wind_fit_suffix}",
        )

    fit_report_models = [("PropulsionModel", propulsion_model)]
    if dimensions in ("1D", "both"):
        fit_report_models.append(("WindModel1D", wind_model_1D))
    if dimensions in ("2D", "both"):
        fit_report_models.append(
            (
                "WindModelPathAligned2D" if ordered_sets else "WindModel2D",
                set_wind_model_2D,
            )
        )
    _write_fit_error_report(run_context, fit_report_models)

    spacs.wind_model = base_wind_model
    spacs.propulsion_model = propulsion_model
    spacs.generator_models = generatorModels
    spacs.calm_model = calm_model

    if path.sol is None:
        raise RuntimeError(f"{path_generator} path generator did not produce a solution.")

    _, _, interval_sail_fraction = classify_timesteps(itinerary)
    timestep_dt_h = itinerary.timestep_dt_h[states.timesteps_completed:]
    sail_time = float(np.sum(interval_sail_fraction[states.timesteps_completed:] * timestep_dt_h))
    ref_speed = (path.sol.total_distance/sail_time)*1000/3600

    def evaluate_solution(runner, label, verbose=solver_verbose, *, report_baseline=False):
        log.progress("[RUN] Starting %s evaluation", label)
        result = compute_non_convex_cost_all_timesteps_nc_interpolated(
            runner,
            verbose=verbose,
            nc_sources=nc_sources,
            prefer_cheaper_generators=prefer_cheaper_generators,
        )
        sol = result[1]
        if report_baseline:
            sol.fit_range_comparisons, _ = compare_fit_ranges(
                sol, propulsion_model, wind_model_1D, ship,
            )
        log.verbose(
            "%s evaluated: first_stage=%s, validity=%s, cost=%s $",
            label,
            sol.first_stage_optimizer,
            _validity_or_na(sol),
            _cost_label(sol),
        )
        return result

    use_path_scope = False

    def path_optimizer_key(candidate, optimizer_id):
        return _path_scoped_key(
            candidate.key,
            optimizer_id,
            use_path_scope=use_path_scope,
        )

    def path_record(candidate, optimizer_id, label, sol):
        return (
            path_optimizer_key(candidate, optimizer_id),
            label,
            sol,
            candidate.path_generation,
            candidate.path_generation_time_s,
        )

    def primary_path_record(optimizer_id, label, sol):
        return (
            optimizer_id,
            label,
            sol,
            primary_path_candidate.path_generation,
            primary_path_candidate.path_generation_time_s,
        )

    def path_log_label(candidate, label):
        if not use_path_scope:
            return label
        return f"{label} ({candidate.path_generation})"

    def ref_speed_for_path(path_sol):
        return float(path_sol.total_distance / sail_time * 1000.0 / 3600.0)

    def run_fixed_path_suite(candidate):
        candidate_path = candidate.path
        candidate_course_angles = np.repeat(
            candidate_path.compute_course_angles()[:, None],
            weather.wind_x.shape[1],
            axis=1,
        )
        candidate_ref_speed = ref_speed_for_path(candidate_path.sol)

        spacs_key = path_optimizer_key(candidate, SPACS)
        if candidate is primary_path_candidate:
            path_spacs = spacs
        else:
            path_spacs = ShortestPathConstantSpeedController(
                map=map,
                itinerary=itinerary,
                states=states,
                weather=weather,
                ship=ship,
                path_sol=candidate_path.sol,
                course_angles=candidate_course_angles,
            )
            path_spacs.compute()
        path_spacs.wind_model = base_wind_model
        path_spacs.propulsion_model = propulsion_model
        path_spacs.generator_models = generatorModels
        path_spacs.calm_model = calm_model

        if optimizer_is_done(spacs_key):
            log.progress(
                "[RUN] Skipping %s evaluated result already present in summary",
                path_log_label(candidate, spacs_label),
            )
        else:
            _, spacs_eval_sol, _, _ = evaluate_solution(
                path_spacs,
                path_log_label(candidate, spacs_label),
                report_baseline=True,
            )
            save_evaluated_solutions(
                path_record(candidate, SPACS, spacs_label, spacs_eval_sol),
            )

            maybe_plot_solutions(
                [path_spacs.sol, spacs_eval_sol],
                [
                    f"{path_log_label(candidate, spacs_label)} estimated solution",
                    f"{path_log_label(candidate, spacs_label)} evaluated solution",
                ],
                benchmark_label=f"{path_log_label(candidate, spacs_label)} evaluated solution",
                show=False,
                subfolder=optimizer_vs_evaluated_variables_dir(spacs_key),
                map=path_spacs.map,
            )

        greedy_key = path_optimizer_key(candidate, GREEDY)
        if optimizer_is_done(greedy_key):
            log.progress(
                "[RUN] Skipping %s result already present in summary",
                path_log_label(candidate, greedy_label),
            )
        else:
            greedy = GreedyEnergyDispatchController(
                map=map,
                itinerary=itinerary,
                states=states,
                weather=weather,
                ship=ship,
                path_sol=candidate_path.sol,
                course_angles=candidate_course_angles,
                prefer_cheaper_generators=prefer_cheaper_generators,
            )
            greedy.wind_model = base_wind_model
            greedy.propulsion_model = propulsion_model
            greedy.generator_models = generatorModels
            greedy.calm_model = calm_model
            greedy.nc_sources = nc_sources
            log.progress("[RUN] Starting %s benchmark", path_log_label(candidate, greedy_label))
            greedy.compute()
            _, greedy_eval_sol, _, _ = evaluate_solution(
                greedy,
                path_log_label(candidate, greedy_label),
                report_baseline=True,
            )
            save_evaluated_solutions(
                path_record(candidate, GREEDY, greedy_label, greedy_eval_sol),
            )
            maybe_plot_solutions(
                [greedy.sol, greedy_eval_sol],
                [
                    f"{path_log_label(candidate, greedy_label)} direct dispatch",
                    f"{path_log_label(candidate, greedy_label)} evaluated solution",
                ],
                benchmark_label=f"{path_log_label(candidate, greedy_label)} evaluated solution",
                show=False,
                subfolder=optimizer_vs_evaluated_variables_dir(greedy_key),
                map=map,
            )

        def run_iterative_fixed_path_optimizer(
            optimizer_id,
            label,
            optimizer_cls,
            *,
            runner_options=None,
            abort_if_no_solver_success=False,
        ):
            optimizer_key = path_optimizer_key(candidate, optimizer_id)
            log_label = path_log_label(candidate, label)
            if optimizer_is_done(optimizer_key):
                log.progress(
                    "[RUN] Skipping %s result already present in summary",
                    log_label,
                )
                return None

            runner_kwargs = dict(runner_options or {})
            runner = optimizer_cls(
                wind_model=wind_model_1D,
                propulsion_model=propulsion_model,
                calm_model=calm_model,
                generator_models=generatorModels,
                map=map,
                itinerary=itinerary,
                states=states,
                weather=weather,
                ship=ship,
                ref_speed=candidate_ref_speed,
                waypoints=candidate_path.sol.waypoints,
                path_set_ids=candidate_path.sol.set_sequence,
                **runner_kwargs,
            )
            runner.nc_sources = nc_sources
            log.progress(
                "[RUN] Starting %s iterative optimization (%d total solve(s))",
                log_label,
                fipspo_ti_iterations,
            )

            previous_path_distance = None
            total_solve_time = 0.0
            iteration_records = []
            for iteration in range(1, fipspo_ti_iterations + 1):
                iteration_label = (
                    f"{log_label} iteration {iteration}/{fipspo_ti_iterations}"
                )
                log.progress("[RUN] Starting %s", iteration_label)
                relaxation_slack_report.attach(runner, optimizer_key, iteration=iteration)
                ok = runner.optimize(
                    unit_commitment=False,
                    verbose=solver_verbose,
                    reference_path_distance=previous_path_distance,
                )

                iteration_solve_time = getattr(runner, "solve_time", None)
                try:
                    iteration_solve_time = float(iteration_solve_time)
                except (TypeError, ValueError):
                    iteration_solve_time = np.nan
                if np.isfinite(iteration_solve_time):
                    total_solve_time += iteration_solve_time

                record = {
                    "iteration": iteration,
                    "optimizer_key": optimizer_key,
                    "label": iteration_label,
                    "path_generation": candidate.path_generation,
                    "optimizer_estimated_cost": None,
                    "evaluated_cost": None,
                    "optimizer_solve_time": (
                        iteration_solve_time
                        if np.isfinite(iteration_solve_time)
                        else None
                    ),
                    "cumulative_solve_time": total_solve_time,
                    "solver_status": getattr(runner, "solver_status", "") or "",
                    "evaluator_feasible": False,
                    "selected_best": False,
                    "failure_reason": getattr(runner, "failure_reason", "") or "",
                    "solution_file": "",
                    "optimizer_solution": None,
                    "evaluated_solution": None,
                    "optimizer_solved": bool(ok),
                }

                if not ok or runner.sol is None:
                    iteration_records.append(record)
                    log.error(
                        "[RUN] %s failed; stopping iterative %s loop. reason=%s",
                        iteration_label,
                        label,
                        record["failure_reason"] or "unknown",
                    )
                    break

                record["optimizer_solution"] = runner.sol
                optimizer_cost = _cost_or_nan(runner.sol)
                record["optimizer_estimated_cost"] = (
                    float(optimizer_cost) if np.isfinite(optimizer_cost) else None
                )
                runner.sol.first_stage_optimizer = label

                _, eval_sol, _, _ = evaluate_solution(
                    runner,
                    iteration_label,
                )
                record["evaluated_solution"] = eval_sol
                evaluated_cost = _cost_or_nan(eval_sol)
                record["evaluated_cost"] = (
                    float(evaluated_cost) if np.isfinite(evaluated_cost) else None
                )
                record["evaluator_feasible"] = _is_feasible_evaluated_solution(
                    eval_sol
                )
                record["failure_reason"] = (
                    getattr(eval_sol, "failure_reason", "")
                    or record["failure_reason"]
                    or ""
                )

                iteration_key = f"{optimizer_key}_iter_{iteration:03d}"
                iteration_row = save_solution_record(
                    run_context,
                    iteration_key,
                    iteration_label,
                    eval_sol,
                    save_solutions=save_solutions,
                    path_generation=candidate.path_generation,
                    path_generation_time_s=candidate.path_generation_time_s,
                )
                if iteration_row is not None:
                    record["solution_file"] = iteration_row.get("solution_file", "")
                iteration_records.append(record)

                previous_path_distance = np.asarray(
                    runner.sol.path_distance,
                    dtype=float,
                ).copy()

            best_record = _best_feasible_iteration_record(iteration_records)
            if best_record is not None:
                best_record["selected_best"] = True

            diagnostics_csv = _write_fipspo_ti_iteration_diagnostics(
                run_context,
                optimizer_key,
                iteration_records,
            )
            diagnostics_plot = _plot_fipspo_ti_iteration_diagnostics(
                run_context,
                optimizer_key,
                iteration_records,
                best_record=best_record,
                save_plots=save_plots,
                show_plots=show_plots,
                plot_text_size=plot_text_size,
            )
            log.progress(
                "[RUN] %s iteration diagnostics: %s",
                label,
                _run_relative_path(run_context, diagnostics_csv),
            )
            if diagnostics_plot is not None:
                log.progress(
                    "[RUN] %s iteration objective plot: %s",
                    label,
                    _run_relative_path(run_context, diagnostics_plot),
                )

            if best_record is None:
                successful_solves = sum(
                    1
                    for record in iteration_records
                    if record.get("optimizer_solved")
                )
                failed_sol = _failed_optimizer_summary(runner, label)
                failed_sol.solve_time = total_solve_time

                if successful_solves == 0 and abort_if_no_solver_success:
                    log.error(
                        "[ABORT] %s preflight failed before binary optimizers could run; "
                        "reason=%s.",
                        log_label,
                        getattr(runner, "failure_reason", "unknown"),
                    )
                    save_evaluated_solutions(
                        path_record(candidate, optimizer_id, label, failed_sol),
                    )
                    sys.exit(1)

                if successful_solves > 0:
                    failure_key = f"no_feasible_{optimizer_id}_iteration"
                    failed_sol = SimpleNamespace(
                        estimated_cost=None,
                        solve_time=total_solve_time,
                        zone_membership_binary_count=getattr(
                            runner,
                            "zone_membership_binary_count",
                            None,
                        ),
                        first_stage_optimizer=label,
                        is_valid=False,
                        solver_status=getattr(runner, "solver_status", "") or "",
                        failure_reason=failure_key,
                        validation_errors={
                            failure_key: {
                                "message": (
                                    f"No {label} iteration produced a feasible "
                                    "evaluated solution."
                                ),
                                "count": 1,
                                "max_amount": 0.0,
                            }
                        },
                    )

                save_evaluated_solutions(
                    path_record(candidate, optimizer_id, label, failed_sol),
                )
                return failed_sol

            eval_sol = best_record["evaluated_solution"]
            eval_sol.solve_time = total_solve_time
            eval_sol.fipspo_ti_iterations = fipspo_ti_iterations
            eval_sol.fipspo_ti_completed_iterations = len(iteration_records)
            eval_sol.fipspo_ti_best_iteration = best_record["iteration"]

            save_evaluated_solutions(
                path_record(candidate, optimizer_id, label, eval_sol),
            )
            maybe_plot_solutions(
                [
                    best_record["optimizer_solution"],
                    eval_sol,
                ],
                [
                    f"Convex {log_label} solution",
                    f"{log_label} evaluated solution",
                ],
                benchmark_label=f"{log_label} evaluated solution",
                show=False,
                subfolder=optimizer_vs_evaluated_variables_dir(optimizer_key),
                map=runner.map,
            )
            return eval_sol

        # ============================================================
        # FiPSPo-TI continuous fixed-path preflight.
        # Run before any binary formulation so fixed-path issues fail fast.
        # ============================================================
        if selected_optimizer != FIPSPO_SEQ_TI:
            run_iterative_fixed_path_optimizer(
                FIPSPO_TI,
                fipspo_ti_label,
                FixedPathTrajectoryIndexedSpeedPowerOptimizer,
                abort_if_no_solver_success=True,
            )

        for optimizer_id, runner_class in (
            (FIPSPO_SEQ_TI, FixedPathSequentialTrajectoryIndexedSpeedPowerOptimizer),
            (FIPSPO_SA, FixedPathSpatiallyAveragedSpeedPowerOptimizer),
            (FIPSPO_SEQ_SA, FixedPathSequentialSpatiallyAveragedSpeedPowerOptimizer),
            (FIPSPO_ST, FixedPathSpaceTimeSpeedPowerOptimizer),
            (FIPSPO_SEQ_ST, FixedPathSequentialSpaceTimeSpeedPowerOptimizer),
        ):
            optimizer_key = path_optimizer_key(candidate, optimizer_id)
            if (
                dimensions not in ("1D", "both")
                or not should_run_optimizer(optimizer_id)
                or optimizer_is_done(optimizer_key)
            ):
                continue
            label = optimizer_display_label(optimizer_id)
            log_label = path_log_label(candidate, label)
            runner = runner_class(
                wind_model=wind_model_1D,
                propulsion_model=propulsion_model,
                calm_model=calm_model,
                generator_models=generatorModels,
                map=map,
                itinerary=itinerary,
                states=states,
                weather=weather,
                ship=ship,
                ref_speed=candidate_ref_speed,
                waypoints=candidate_path.sol.waypoints,
                path_set_ids=candidate_path.sol.set_sequence,
            )
            runner.nc_sources = nc_sources

            log.progress("[RUN] Starting %s optimization", log_label)
            speed_options = {}
            if optimizer_id == FIPSPO_SEQ_TI:
                speed_options = {
                    "speed_iterations": fipspo_ti_iterations,
                    "set_report_iteration": lambda iteration: relaxation_slack_report.attach(
                        runner, optimizer_key, iteration=iteration,
                    ),
                }
            else:
                relaxation_slack_report.attach(runner, optimizer_key)
            ok = runner.optimize(
                unit_commitment=unit_commitment and optimizer_id in {FIPSPO_ST, FIPSPO_SEQ_ST},
                verbose=solver_verbose,
                **speed_options,
            )
            if optimizer_id == FIPSPO_SEQ_TI:
                speed_records = [
                    dict(record, optimizer_key=optimizer_key, path_generation=candidate.path_generation)
                    for record in runner.speed_iteration_records
                ]
                best_record = next((record for record in speed_records if record["selected_best"]), None)
                diagnostics_csv = _write_fipspo_ti_iteration_diagnostics(
                    run_context, optimizer_key, speed_records, speed_only=True,
                )
                _plot_fipspo_ti_iteration_diagnostics(
                    run_context, optimizer_key, speed_records, best_record=best_record,
                    save_plots=save_plots, show_plots=show_plots, plot_text_size=plot_text_size,
                    speed_only=True,
                )
                log.progress("[RUN] %s speed iteration diagnostics: %s", label, _run_relative_path(run_context, diagnostics_csv))
            if ok:
                log.debug("%s optimization succeeded.", log_label)
                _, evaluated_sol, _, _ = evaluate_solution(runner, log_label)
                if optimizer_id == FIPSPO_SEQ_TI:
                    evaluated_sol.fipspo_ti_iterations = fipspo_ti_iterations
                    evaluated_sol.fipspo_ti_completed_iterations = len(speed_records)
                    evaluated_sol.fipspo_ti_best_iteration = best_record["iteration"]
                save_evaluated_solutions(
                    path_record(candidate, optimizer_id, label, evaluated_sol),
                )
                maybe_plot_solutions(
                    [runner.sol, evaluated_sol],
                    [
                        f"Convex {log_label} solution",
                        f"{log_label} evaluated solution",
                    ],
                    benchmark_label=f"{log_label} evaluated solution",
                    show=False,
                    subfolder=optimizer_vs_evaluated_variables_dir(optimizer_key),
                    map=runner.map,
                )
            else:
                log.error("%s optimization failed.", log_label)
                evaluated_sol = _failed_optimizer_summary(runner, label)
                save_evaluated_solutions(
                    path_record(candidate, optimizer_id, label, evaluated_sol),
                )

    for candidate in path_candidates:
        run_fixed_path_suite(candidate)

    for optimizer_id, runner_class in _joint_path_optimizers_for_dimensions(dimensions):
        if not should_run_optimizer(optimizer_id) or optimizer_is_done(optimizer_id):
            continue
        label = optimizer_display_label(optimizer_id)
        continuous = optimizer_id in {JOPSPO_C, JOPSPO_SEQ_C}
        wind_options = dict(wind_model_nd=None, use_transition_wind_model=False) if continuous else {}
        optimizer = runner_class(
            wind_model=set_wind_model_2D,
            propulsion_model=propulsion_model,
            calm_model=calm_model,
            generator_models=generatorModels,
            map=map,
            itinerary=itinerary,
            states=states,
            weather=weather,
            ship=ship,
            ref_speed=ref_speed,
            path_set_ids=path.sol.set_sequence,
            **wind_options,
        )
        optimizer.nc_sources = nc_sources

        init_pos = np.array([optimizer.states.current_x_pos, optimizer.states.current_y_pos])
        optimizer.states.set_selection = point_in_sets(init_pos, optimizer.map.set_ineq)

        log.progress("[RUN] Starting %s optimization", label)
        relaxation_slack_report.attach(optimizer, optimizer_id)
        ok = optimizer.optimize(
            unit_commitment=unit_commitment,
            ordered_sets=ordered_sets,
            min_timestep=False,
            enforce_adjacency=True,
            restrict_to_base=False,
            base_solution=spacs.sol,
            base_set_radius=1,
            verbose=solver_verbose,
        )
        if ok:
            maybe_plot_sets_and_points(optimizer.sol.ship_pos, optimizer.map.set_ineq)
            _, evaluated_sol, _, _ = evaluate_solution(
                optimizer,
                label,
            )
            save_evaluated_solutions(
                primary_path_record(optimizer_id, label, evaluated_sol),
            )
            if continuous:
                for name in [
                    "prop_power",
                    "wind_resistance",
                    "calm_water_resistance",
                    "total_resistance",
                    "speed_rel_water_mag",
                ]:
                    log.debug("%s", name)
                    log.debug("  optimizer: %s", np.asarray(optimizer.sol.__dict__[name]).shape)
                    log.debug("  evaluator: %s", np.asarray(evaluated_sol.__dict__[name]).shape)
            maybe_plot_solutions(
                [optimizer.sol, evaluated_sol],
                [f"Convex {label} solution", f"{label} evaluated solution"],
                benchmark_label=f"{label} evaluated solution",
                show=False,
                subfolder=optimizer_vs_evaluated_variables_dir(optimizer_id),
                map=optimizer.map,
            )
        else:
            log.error("%s optimization failed.", label)
            failed_sol = _failed_optimizer_summary(optimizer, label)
            save_evaluated_solutions(
                primary_path_record(optimizer_id, label, failed_sol),
            )

    available_comparison = [
        (label, sol)
        for _, label, sol, _ in solution_records
        if sol is not None
    ]
    if not resume_mode and len(available_comparison) >= 2:
        maybe_plot_solutions(
            [sol for _, sol in available_comparison],
            [label for label, _ in available_comparison],
            benchmark_label=spacs_label,
            show=show_plots,
            subfolder=all_solution_comparison_dir,
            map=map,
        )

    log.progress("[RUN] Finalizing run summaries")
    print_debug_report()
    for row in relaxation_slack_report.write_summary():
        relative = row.get("worst_relative_slack")
        relative_summary = "undefined"
        if relative is not None:
            relative_summary = (
                f"{relative:+.6%} per {row['relative_scope']} ({row['worst_relative_optimizer']}, "
                f"{row['worst_relative_stage']}, iteration {row['worst_relative_iteration']})"
            )
        log.progress(
            "[RUN] slack.%s worst=%+.6g %s (%s, %s, iteration %s), worst relative=%s",
            row["constraint"], row["worst_slack"], row["unit"],
            row["worst_optimizer"], row["worst_stage"], row["worst_iteration"],
            relative_summary,
        )
    summary_rows = complete_run_results(run_context, summary_rows)
    _print_result_table(summary_rows)
    if run_context.trajectory_generation_time_s is not None:
        log.progress(
            "[RESULTS] Trajectory generation time: %.6f s",
            run_context.trajectory_generation_time_s,
        )
    log.debug("[RUN] saved %d solution summaries", len(summary_rows))
    log.debug("[RUN] summary=%s", run_context.run_dir / "summary.csv")
    if batch_manifest_path and batch_scenario_name:
        _update_batch_scenario(
            batch_manifest_path,
            batch_scenario_name,
            {
                "status": "completed",
                "run_id": run_context.run_id,
                "run_dir": str(run_context.run_dir),
            },
        )
