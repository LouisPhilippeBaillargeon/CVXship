"""
Throwaway node-in-set path optimizer for illustrating missing boundary constraints.

This script is intentionally not integrated with optimize.py. It loads a case map,
chooses a few waypoints per set in an ordered route, and constrains each waypoint
to be inside its assigned convex set. It deliberately does not force transition
points onto shared set boundaries, so the straight connector between consecutive
waypoints can leave the mapped sets.

Default use:
    python dummy_joint_path_no_boundary_optimizer.py
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cvxpy as cp
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np

from lib.load_params import load_itinerary, load_map, load_ship, load_states
from lib.paths import RESULTS
from lib.plotting import set_ieee_plot_style
from lib.utils import _halfspace_polygon_4ineq, point_in_sets


DEFAULT_CASE = Path("cases/halifax-grande-entree")
SUCCESS_STATUSES = {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
SOLVER_TRY_ORDER = ("CLARABEL", "MOSEK", "GUROBI", "CPLEX", "SCS", "SCIPY")


@dataclass
class DummySolution:
    points: np.ndarray
    set_sequence: list[int]
    objective_value: float
    solver: str
    status: str
    leg_dt_h: float
    segment_diagnostics: list[dict]


def parse_set_sequence(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    seq = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if len(seq) < 2:
        raise ValueError("--set-sequence must contain at least two set ids.")
    return seq


def expand_set_sequence(route_sequence: Sequence[int], points_per_set: int) -> list[int]:
    points_per_set = int(points_per_set)
    if points_per_set < 1:
        raise ValueError("--points-per-set must be at least 1.")

    expanded: list[int] = []
    for z in route_sequence:
        expanded.extend([int(z)] * points_per_set)
    return expanded


def _sets_containing(point: np.ndarray, set_ineq: np.ndarray, eps: float = 1e-7) -> list[int]:
    membership = point_in_sets(point, set_ineq, eps=eps)
    return [int(z) for z in np.flatnonzero(np.asarray(membership, dtype=bool))]


def shortest_hop_set_sequence(map_obj, start_xy: np.ndarray, end_xy: np.ndarray) -> list[int]:
    start_sets = _sets_containing(start_xy, map_obj.set_ineq)
    end_sets = set(_sets_containing(end_xy, map_obj.set_ineq))
    if not start_sets or not end_sets:
        raise ValueError("Start or end point is outside all map sets.")

    adj = np.asarray(map_obj.set_adj, dtype=int)
    best: list[int] | None = None

    for z_start in start_sets:
        queue: deque[tuple[int, list[int]]] = deque([(int(z_start), [int(z_start)])])
        seen = {int(z_start)}

        while queue:
            z, path = queue.popleft()
            if z in end_sets:
                if best is None or len(path) < len(best):
                    best = path
                break

            for z_next in np.flatnonzero(adj[z, :]):
                z_next = int(z_next)
                if z_next in seen:
                    continue
                seen.add(z_next)
                queue.append((z_next, path + [z_next]))

    if best is None:
        raise ValueError(f"No adjacency path found from {start_sets} to {sorted(end_sets)}.")
    return best


def _solve_problem(problem: cp.Problem, requested_solver: str | None, verbose: bool) -> str:
    installed = set(cp.installed_solvers())
    if requested_solver:
        attempts = [requested_solver.upper()]
    else:
        attempts = [solver for solver in SOLVER_TRY_ORDER if solver in installed]

    errors = []
    for solver in attempts:
        try:
            problem.solve(solver=solver, verbose=verbose)
        except Exception as exc:  # pragma: no cover - solver availability varies locally
            errors.append(f"{solver}: {type(exc).__name__}: {exc}")
            continue

        if problem.status in SUCCESS_STATUSES:
            return solver
        errors.append(f"{solver}: status={problem.status}")

    details = "; ".join(errors) if errors else "no usable CVXPY solver found"
    raise RuntimeError(f"Dummy solve failed ({details}).")


def _validate_sequence(map_obj, set_sequence: Sequence[int]) -> None:
    nb_sets = int(map_obj.nb_sets)
    for z in set_sequence:
        if int(z) < 0 or int(z) >= nb_sets:
            raise ValueError(f"Set id {z} is outside valid range 0..{nb_sets - 1}.")


def _sailing_time_h(itinerary) -> float:
    timestep_dt_h = np.asarray(getattr(itinerary, "timestep_dt_h", []), dtype=float)
    sail_fraction = np.asarray(getattr(itinerary, "interval_sail_fraction", []), dtype=float)
    if timestep_dt_h.size and timestep_dt_h.shape == sail_fraction.shape:
        total = float(np.sum(timestep_dt_h * sail_fraction))
        if total > 0.0:
            return total
    return float(getattr(itinerary, "timestep", 1.0))


def optimize_dummy_node_path(
    map_obj,
    start_xy: np.ndarray,
    end_xy: np.ndarray,
    set_sequence: Sequence[int],
    *,
    sail_time_h: float,
    max_speed_mps: float | None,
    requested_solver: str | None = None,
    verbose: bool = False,
) -> tuple[np.ndarray, float, str, str, float]:
    """Optimize node membership only, with no boundary/portal constraints."""
    _validate_sequence(map_obj, set_sequence)
    set_sequence = [int(z) for z in set_sequence]
    n_points = len(set_sequence)
    if n_points < 2:
        raise ValueError("set_sequence must contain at least two sets.")

    leg_dt_h = float(sail_time_h) / float(n_points - 1)
    if not np.isfinite(leg_dt_h) or leg_dt_h <= 0.0:
        raise ValueError("Computed leg duration must be positive.")

    points = cp.Variable((n_points, 2))
    constraints = [
        points[0, :] == np.asarray(start_xy, dtype=float),
        points[-1, :] == np.asarray(end_xy, dtype=float),
        points[:, 0] >= 0.0,
        points[:, 1] >= 0.0,
        points[:, 0] <= float(map_obj.info.span_km_east),
        points[:, 1] <= float(map_obj.info.span_km_north),
    ]

    for i, z in enumerate(set_sequence):
        Ay = map_obj.set_ineq[0, :, z]
        Ax = map_obj.set_ineq[1, :, z]
        Ac = map_obj.set_ineq[2, :, z]
        constraints.append(Ay * points[i, 1] + Ax * points[i, 0] + Ac >= 0.0)

    segment_delta_km = points[1:, :] - points[:-1, :]
    segment_speed_xy_mps = segment_delta_km * (1000.0 / (leg_dt_h * 3600.0))

    if max_speed_mps is not None:
        max_segment_km = float(max_speed_mps) * leg_dt_h * 3600.0 / 1000.0
        constraints.append(cp.norm(segment_delta_km, 2, axis=1) <= max_segment_km)

    # Toy energy proxy only: squared earth-fixed speed, no weather/propulsion.
    objective = cp.Minimize(cp.sum_squares(segment_speed_xy_mps))
    problem = cp.Problem(objective, constraints)
    solver = _solve_problem(problem, requested_solver, verbose)

    if points.value is None:
        raise RuntimeError("Dummy solve succeeded but returned no waypoint values.")

    return (
        np.asarray(points.value, dtype=float),
        float(problem.value),
        solver,
        str(problem.status),
        leg_dt_h,
    )


def segment_diagnostics(
    points: np.ndarray,
    set_sequence: Sequence[int],
    set_ineq: np.ndarray,
    *,
    samples_per_segment: int,
) -> list[dict]:
    diagnostics: list[dict] = []
    points = np.asarray(points, dtype=float)

    for s, (p0, p1) in enumerate(zip(points[:-1], points[1:])):
        z0 = int(set_sequence[s])
        z1 = int(set_sequence[s + 1])
        alphas = (np.arange(samples_per_segment, dtype=float) + 0.5) / samples_per_segment
        midpoints = (1.0 - alphas[:, None]) * p0 + alphas[:, None] * p1
        memberships = np.asarray(
            [point_in_sets(p, set_ineq, eps=1e-6) for p in midpoints],
            dtype=bool,
        )

        outside_any = ~np.any(memberships, axis=1)
        outside_endpoint_pair = ~(memberships[:, z0] | memberships[:, z1])
        length_km = float(np.linalg.norm(p1 - p0))

        diagnostics.append(
            {
                "segment": int(s),
                "from_set": z0,
                "to_set": z1,
                "length_km": length_km,
                "outside_any_fraction": float(np.mean(outside_any)),
                "outside_any_km": float(length_km * np.mean(outside_any)),
                "outside_endpoint_pair_fraction": float(np.mean(outside_endpoint_pair)),
                "outside_endpoint_pair_km": float(length_km * np.mean(outside_endpoint_pair)),
            }
        )

    return diagnostics


def outside_any_line_segments(
    points: np.ndarray,
    set_ineq: np.ndarray,
    *,
    samples_per_segment: int,
) -> list[np.ndarray]:
    red_segments: list[np.ndarray] = []
    points = np.asarray(points, dtype=float)

    for p0, p1 in zip(points[:-1], points[1:]):
        alphas = np.linspace(0.0, 1.0, samples_per_segment + 1)
        sample_points = (1.0 - alphas[:, None]) * p0 + alphas[:, None] * p1
        midpoints = 0.5 * (sample_points[:-1] + sample_points[1:])

        outside_midpoint = [
            not np.any(point_in_sets(p, set_ineq, eps=1e-6))
            for p in midpoints
        ]

        for k, outside in enumerate(outside_midpoint):
            if outside:
                red_segments.append(np.vstack([sample_points[k], sample_points[k + 1]]))

    return red_segments

def _set_polygons(set_ineq: np.ndarray) -> list[tuple[int, np.ndarray]]:
    polygons: list[tuple[int, np.ndarray]] = []
    for z in range(set_ineq.shape[2]):
        A = np.column_stack([set_ineq[1, :, z], set_ineq[0, :, z]])
        b = set_ineq[2, :, z].astype(float)
        verts, _ = _halfspace_polygon_4ineq(A, b)
        if verts is not None:
            polygons.append((int(z), np.asarray(verts, dtype=float)))
    return polygons


def plot_dummy_solution(
    map_obj,
    solution: DummySolution,
    *,
    output_path: Path,
    samples_per_segment: int,
    show: bool,
) -> None:
    set_ieee_plot_style()
    plt.rcParams.update({
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
    })

    points = np.asarray(solution.points, dtype=float)
    set_sequence = solution.set_sequence
    sequence_sets = set(set_sequence)
    polygons = _set_polygons(map_obj.set_ineq)
    cmap = plt.get_cmap("tab20")

    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=150)
    all_xy = [points]

    for z, verts in polygons:
        color = cmap(z % cmap.N)
        alpha = 0.22 if z in sequence_sets else 0.07
        ax.fill(verts[:, 0], verts[:, 1], color=color, alpha=alpha, zorder=1)
        ax.plot(
            np.r_[verts[:, 0], verts[0, 0]],
            np.r_[verts[:, 1], verts[0, 1]],
            color=color,
            linewidth=1.0,
            zorder=2,
        )
        centroid = verts.mean(axis=0)
        ax.text(centroid[0], centroid[1], str(z), ha="center", va="center", fontsize=13)
        all_xy.append(verts)

    ax.plot(
        points[:, 0],
        points[:, 1],
        "-o",
        color="black",
        linewidth=1.4,
        markersize=4.8,
        label="",
        zorder=5,
    )

    bad_segments = outside_any_line_segments(
        points,
        map_obj.set_ineq,
        samples_per_segment=samples_per_segment,
    )
    if bad_segments:
        ax.add_collection(
            LineCollection(
                bad_segments,
                colors="crimson",
                linewidths=4.0,
                zorder=6,
            )
        )

    ax.scatter(points[0, 0], points[0, 1], marker="s", s=75, color="white", edgecolor="black", zorder=7)
    ax.scatter(points[-1, 0], points[-1, 1], marker="*", s=115, color="white", edgecolor="black", zorder=7)


    all_xy_arr = np.vstack(all_xy)
    xmin, ymin = all_xy_arr.min(axis=0)
    xmax, ymax = all_xy_arr.max(axis=0)
    dx = max(1.0, xmax - xmin)
    dy = max(1.0, ymax - ymin)
    ax.set_xlim(xmin - 0.07 * dx, xmax + 0.07 * dx)
    ax.set_ylim(ymin - 0.07 * dy, ymax + 0.07 * dy)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x^0$ (km)")
    ax.set_ylabel(r"$x^1$ (km)")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                color="black",
                markerfacecolor="black",
                markersize=6,
                label=r"$\mathbf{x}$",
            ),
            Line2D(
                [0],
                [0],
                color="crimson",
                linewidth=4.0,
                label="violations",
            ),
        ],
        loc="lower right",
        frameon=True,
        fontsize=14,
        handlelength=2.0,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def print_summary(map_obj, solution: DummySolution, output_path: Path) -> None:
    print(f"solver: {solution.solver}")
    print(f"status: {solution.status}")
    print(f"objective: {solution.objective_value:.9g}")
    print(f"set_sequence: {solution.set_sequence}")
    print(f"leg_dt_h: {solution.leg_dt_h:.6g}")
    print()
    print("nodes:")
    for i, (point, z) in enumerate(zip(solution.points, solution.set_sequence)):
        containing = _sets_containing(point, map_obj.set_ineq, eps=1e-6)
        print(
            f"  p{i} assigned z{z}: "
            f"x={point[0]:.6f}, y={point[1]:.6f}, inside_sets={containing}"
        )

    print()
    print("segments:")
    for item in solution.segment_diagnostics:
        print(
            f"  p{item['segment']} z{item['from_set']} -> "
            f"p{item['segment'] + 1} z{item['to_set']}: "
            f"length={item['length_km']:.3f} km, "
            f"outside_any={100.0 * item['outside_any_fraction']:.1f}% "
            f"({item['outside_any_km']:.3f} km), "
            f"outside_endpoint_pair={100.0 * item['outside_endpoint_pair_fraction']:.1f}%"
        )

    print()
    print(f"plot: {output_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Solve a deliberately under-constrained node-in-set path problem and "
            "plot connector portions that leave all convex sets."
        )
    )
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    parser.add_argument(
        "--set-sequence",
        default=None,
        help="Comma-separated set ids. Defaults to shortest-hop sequence between case ports.",
    )
    parser.add_argument("--solver", default=None, help="Optional CVXPY solver name.")
    parser.add_argument(
        "--points-per-set",
        type=int,
        default=3,
        help="Number of optimized nodes assigned to each route set.",
    )
    parser.add_argument("--samples", type=int, default=600, help="Samples per segment for diagnostics/plot overlay.")
    parser.add_argument("--show", action="store_true", help="Show the Matplotlib window after saving.")
    parser.add_argument("--verbose", action="store_true", help="Pass verbose=True to CVXPY.")
    parser.add_argument(
        "--no-speed-bound",
        action="store_true",
        help="Do not constrain toy segment speeds by ship.info.max_speed.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path. Defaults to results/dummy_node_only_no_boundary_<case>.png.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.samples < 20:
        raise ValueError("--samples must be at least 20.")

    case_dir = args.case.resolve()
    map_obj = load_map(case_dir)
    itinerary = load_itinerary(map_obj, case_dir)
    states = load_states(map_obj, itinerary)
    ship = load_ship(case_dir)

    start_xy = np.asarray([states.current_x_pos, states.current_y_pos], dtype=float)
    end_xy = np.asarray([itinerary.target_x_pos, itinerary.target_y_pos], dtype=float)
    set_sequence = parse_set_sequence(args.set_sequence)
    if set_sequence is None:
        set_sequence = shortest_hop_set_sequence(map_obj, start_xy, end_xy)
    set_sequence = expand_set_sequence(set_sequence, args.points_per_set)

    max_speed_mps = None if args.no_speed_bound else float(ship.info.max_speed)
    points, objective_value, solver, status, leg_dt_h = optimize_dummy_node_path(
        map_obj,
        start_xy,
        end_xy,
        set_sequence,
        sail_time_h=_sailing_time_h(itinerary),
        max_speed_mps=max_speed_mps,
        requested_solver=args.solver,
        verbose=args.verbose,
    )

    diagnostics = segment_diagnostics(
        points,
        set_sequence,
        map_obj.set_ineq,
        samples_per_segment=int(args.samples),
    )
    solution = DummySolution(
        points=points,
        set_sequence=[int(z) for z in set_sequence],
        objective_value=objective_value,
        solver=solver,
        status=status,
        leg_dt_h=leg_dt_h,
        segment_diagnostics=diagnostics,
    )

    output_path = args.output
    if output_path is None:
        output_path = RESULTS / f"dummy_node_only_no_boundary_{case_dir.name}.png"
    output_path = output_path.resolve()

    plot_dummy_solution(
        map_obj,
        solution,
        output_path=output_path,
        samples_per_segment=int(args.samples),
        show=bool(args.show),
    )
    print_summary(map_obj, solution, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
