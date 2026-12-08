import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional,List, Any
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
import pickle

from lib.paths import PLOTS
from lib.utils import _halfspace_polygon_4ineq
from lib.experiment import solution_solver_status
from lib import logging_utils as log

# ====================== PLOTTING UTILITIES ======================

PLOT_TEXT_SIZE_CHOICES = ("small", "default", "big")
SMALL_PLOT_FONT_SIZE = 7
DEFAULT_PLOT_FONT_SIZE = 12
BIG_PLOT_FONT_SIZE = 16
SMALL_PLOT_FONT_SCALE = SMALL_PLOT_FONT_SIZE / DEFAULT_PLOT_FONT_SIZE
BIG_PLOT_FONT_SCALE = BIG_PLOT_FONT_SIZE / DEFAULT_PLOT_FONT_SIZE
MIN_PDF_PAD_INCHES = 0.05
PLOT_LINEWIDTH = 2.0
PLOT_MARKERSIZE = 5.5
PLOT_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p")
PLOT_MAX_MARKERS = 14
MAP_OUTSIDE_LEGEND_ASPECT_RATIO = 1.5
PREFERRED_LEGEND_MONOSPACE_FAMILIES = [
    "Computer Modern Typewriter",
    "CMU Typewriter Text",
    "DejaVu Sans Mono",
    "Courier New",
]
FALLBACK_LEGEND_MONOSPACE_FAMILY = "DejaVu Sans Mono"
_LEGEND_MONOSPACE_FAMILIES = None
MAP_X0_SYMBOL = r"$x^0$"
MAP_X1_SYMBOL = r"$x^1$"
MAP_X0_LABEL_KM = rf"{MAP_X0_SYMBOL} (km)"
MAP_X1_LABEL_KM = rf"{MAP_X1_SYMBOL} (km)"
JOPSPO_C_HELPER_POINT_COLOR = "tab:red"
JOPSPO_C_HELPER_POINT_LABEL = "JoPSPo-C helper points"
WEATHER_DISTURBANCE_LABEL = "Disturbance"
WEATHER_DISTURBANCE_SHADE_COLOR = "tab:red"
WEATHER_DISTURBANCE_SHADE_ALPHA = 0.14
SPEED_MAG_LEGEND_KWARGS = {
    "loc": "lower center",
    "bbox_to_anchor": (0.75, 0.03),
    "borderaxespad": 0.0,
    "ncol": 1,
    "columnspacing": 1.1,
}


def normalize_plot_text_size(text_size: str | bool = "default") -> str:
    if isinstance(text_size, bool):
        return "big" if text_size else "default"

    value = str(text_size).strip().lower()
    if value == "ieee":
        value = "default"
    if value not in PLOT_TEXT_SIZE_CHOICES:
        raise ValueError(
            f"text_size must be one of {PLOT_TEXT_SIZE_CHOICES}, got {text_size!r}."
        )
    return value


def plot_font_scale(text_size: str | bool = "default") -> float:
    text_size = normalize_plot_text_size(text_size)
    if text_size == "small":
        return SMALL_PLOT_FONT_SCALE
    if text_size == "big":
        return BIG_PLOT_FONT_SCALE
    return 1.0


def _installed_font_family_names():
    return {font.name for font in fontManager.ttflist}


def _legend_monospace_families():
    global _LEGEND_MONOSPACE_FAMILIES

    if _LEGEND_MONOSPACE_FAMILIES is None:
        installed_by_lower = {
            name.lower(): name
            for name in _installed_font_family_names()
        }
        candidates = [
            *PREFERRED_LEGEND_MONOSPACE_FAMILIES,
            FALLBACK_LEGEND_MONOSPACE_FAMILY,
        ]
        for family in candidates:
            installed_family = installed_by_lower.get(family.lower())
            if installed_family is not None:
                _LEGEND_MONOSPACE_FAMILIES = [installed_family]
                break
        else:
            _LEGEND_MONOSPACE_FAMILIES = [FALLBACK_LEGEND_MONOSPACE_FAMILY]

    return list(_LEGEND_MONOSPACE_FAMILIES)


def set_ieee_plot_style():
    """
    Minimal IEEE-like plot style:
    - Reasonable figure size for 1-column plots
    - Serif fonts, readable labels
    - Clear lines and grid
    """
    plt.rcParams.update({
        "figure.figsize": (3.5, 2.6),
        "figure.dpi": 150,
        "font.family": "serif",
        "font.monospace": _legend_monospace_families(),
        "font.size": DEFAULT_PLOT_FONT_SIZE,
        "axes.labelsize": DEFAULT_PLOT_FONT_SIZE,
        "axes.titlesize": DEFAULT_PLOT_FONT_SIZE,
        "xtick.labelsize": DEFAULT_PLOT_FONT_SIZE,
        "ytick.labelsize": DEFAULT_PLOT_FONT_SIZE,
        "legend.fontsize": DEFAULT_PLOT_FONT_SIZE,
        "lines.linewidth": PLOT_LINEWIDTH,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.linewidth": 0.5,
        "legend.frameon": True,
        "legend.edgecolor": "black",
        "legend.facecolor": "white",
        "legend.framealpha": 1.0,
        "savefig.dpi": 300,
    })


def _scale_figure_text(fig, font_scale: float = 1.0):
    if font_scale == 1.0:
        return

    for ax in fig.get_axes():
        if ax.title:
            ax.title.set_fontsize(ax.title.get_fontsize() * font_scale)

        if ax.xaxis.label:
            ax.xaxis.label.set_fontsize(ax.xaxis.label.get_fontsize() * font_scale)
        if ax.yaxis.label:
            ax.yaxis.label.set_fontsize(ax.yaxis.label.get_fontsize() * font_scale)
        if hasattr(ax, "zaxis") and ax.zaxis.label:
            ax.zaxis.label.set_fontsize(ax.zaxis.label.get_fontsize() * font_scale)

        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontsize(label.get_fontsize() * font_scale)
        if hasattr(ax, "get_zticklabels"):
            for label in ax.get_zticklabels():
                label.set_fontsize(label.get_fontsize() * font_scale)

        leg = ax.get_legend()
        if leg is not None:
            for text in leg.get_texts():
                text.set_fontsize(text.get_fontsize() * font_scale)


def _strip_plot_titles(fig):
    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is not None:
        suptitle.set_text("")

    for ax in fig.get_axes():
        ax.set_title("")
        ax.set_title("", loc="left")
        ax.set_title("", loc="right")


def _pdf_output_path(directory, name: str) -> Path:
    name_path = Path(str(name))
    if name_path.suffix:
        name_path = name_path.with_suffix(".pdf")
    else:
        name_path = Path(f"{name_path}.pdf")
    return Path(directory) / name_path


def _capitalize_axis_label(label: str) -> str:
    if label is None:
        return label

    text = str(label)
    stripped = text.lstrip()
    if not stripped or stripped.startswith(("$", "\\")):
        return text

    offset = len(text) - len(stripped)
    first = text[offset]
    if not first.isalpha():
        return text
    return f"{text[:offset]}{first.upper()}{text[offset + 1:]}"


def _legend_font_properties():
    return FontProperties(
        family=_legend_monospace_families(),
        size=plt.rcParams.get("legend.fontsize", DEFAULT_PLOT_FONT_SIZE),
    )


def _style_legend(ax, *args, **kwargs):
    if "handles" not in kwargs and not args:
        handles, _ = ax.get_legend_handles_labels()
        if not handles:
            return None

    kwargs.setdefault("loc", "best")
    kwargs.setdefault("frameon", True)
    kwargs.setdefault("prop", _legend_font_properties())
    legend = ax.legend(*args, **kwargs)
    if legend is None:
        return None

    frame = legend.get_frame()
    frame.set_visible(True)
    frame.set_edgecolor("black")
    frame.set_linewidth(0.8)
    frame.set_facecolor("white")
    frame.set_alpha(1.0)
    for text in legend.get_texts():
        text.set_fontfamily(_legend_monospace_families())
    return legend


def _solution_time_series_legend_kwargs(filename: str) -> dict[str, Any]:
    if filename == "cmp_speed_mag":
        return dict(SPEED_MAG_LEGEND_KWARGS)
    return {}


def _map_extent_aspect_ratio(map_obj):
    info = getattr(map_obj, "info", None)
    try:
        width = float(getattr(info, "span_km_east"))
        height = float(getattr(info, "span_km_north"))
    except (AttributeError, TypeError, ValueError):
        return np.nan

    if not np.isfinite(width) or not np.isfinite(height) or width <= 0.0:
        return np.nan
    return height / width


def _map_legend_kwargs(ax, map_obj):
    aspect_ratio = _map_extent_aspect_ratio(map_obj)
    if not np.isfinite(aspect_ratio):
        try:
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            width = abs(float(xlim[1]) - float(xlim[0]))
            height = abs(float(ylim[1]) - float(ylim[0]))
            aspect_ratio = height / width if width > 0.0 else np.nan
        except (TypeError, ValueError, IndexError):
            aspect_ratio = np.nan

    if np.isfinite(aspect_ratio) and aspect_ratio >= MAP_OUTSIDE_LEGEND_ASPECT_RATIO:
        return {
            "loc": "upper left",
            "bbox_to_anchor": (1.02, 1.0),
            "borderaxespad": 0.0,
        }

    return {"loc": "best"}


def _plot_markevery(x):
    arr = np.asarray(x, dtype=float).reshape(-1)
    finite_count = int(np.count_nonzero(np.isfinite(arr)))
    if finite_count <= 0:
        return None
    return max(1, finite_count // PLOT_MAX_MARKERS)


def _plot_marker_kwargs(index: int, x=None):
    kwargs = {
        "marker": PLOT_MARKERS[int(index) % len(PLOT_MARKERS)],
        "markersize": PLOT_MARKERSIZE,
        "markerfacecolor": "white",
        "markeredgewidth": 0.9,
    }
    if x is not None:
        markevery = _plot_markevery(x)
        if markevery is not None:
            kwargs["markevery"] = markevery
    return kwargs


def _ieee_axes(ax):
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.tick_params(direction="in", top=True, right=True)
    _tight_x_axis(ax)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def _tight_x_axis(ax):
    try:
        ax.margins(x=0)
    except (TypeError, ValueError):
        return

    if not ax.get_autoscalex_on():
        return

    try:
        ax.autoscale(enable=True, axis="x", tight=True)
    except (TypeError, ValueError):
        pass


def _finalize_axis(ax, xlabel: str, ylabel: str, title: Optional[str] = None):
    ax.set_xlabel(_capitalize_axis_label(xlabel))
    ax.set_ylabel(_capitalize_axis_label(ylabel))
    ax.set_title("")
    _ieee_axes(ax)
    ax.figure.tight_layout()


def _save_and_maybe_show(
    fig,
    name: str,
    show: bool = False,
    directory=PLOTS,
    font_scale: float = 1.0,
    file_format: str = "pdf",
    pad_inches: float = MIN_PDF_PAD_INCHES,
):
    os.makedirs(directory, exist_ok=True)
    path = _pdf_output_path(directory, name)
    path.parent.mkdir(parents=True, exist_ok=True)

    _scale_figure_text(fig, font_scale=font_scale)
    _strip_plot_titles(fig)
    for ax in fig.get_axes():
        _tight_x_axis(ax)

    fig.tight_layout(pad=0.4)

    save_pad_inches = max(float(pad_inches), MIN_PDF_PAD_INCHES)
    fig.savefig(
        path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=save_pad_inches,
        dpi=300,
    )
    log.debug("[SAVED] %s", path)

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_iteration_objective(
    iterations,
    evaluated_costs,
    *,
    best_iteration=None,
    show: bool = False,
    directory=PLOTS,
    filename: str = "iteration_objective",
    text_size: str | bool = "default",
    propulsion_energy: bool = False,
):
    set_ieee_plot_style()
    font_scale = plot_font_scale(text_size)
    iterations = np.asarray(iterations, dtype=int).reshape(-1)
    evaluated_costs = np.asarray(evaluated_costs, dtype=float).reshape(-1)
    if iterations.shape != evaluated_costs.shape:
        raise ValueError("iterations and evaluated_costs must have the same shape.")

    fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=150)
    finite = np.isfinite(evaluated_costs)
    if np.any(finite):
        ax.plot(
            iterations,
            evaluated_costs,
            "-o",
            linewidth=PLOT_LINEWIDTH,
            markersize=PLOT_MARKERSIZE,
            label="modeled propulsion energy" if propulsion_energy else "evaluated objective",
        )
        if best_iteration is not None:
            best_mask = (iterations == int(best_iteration)) & finite
            if np.any(best_mask):
                ax.scatter(
                    iterations[best_mask],
                    evaluated_costs[best_mask],
                    s=42,
                    marker="*",
                    color="tab:red",
                    zorder=3,
                    label="best feasible",
                )
        _style_legend(ax)
    else:
        ax.text(
            0.5,
            0.5,
            "No successful speed iterations" if propulsion_energy else "No feasible evaluated iterations",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_ylim(0.0, 1.0)

    if iterations.size:
        ax.set_xticks(iterations)
    objective_label = "modeled propulsion energy [MWh]" if propulsion_energy else "evaluated objective [$]"
    _finalize_axis(ax, "iteration", objective_label)
    path = _pdf_output_path(directory, filename)
    _save_and_maybe_show(
        fig,
        filename,
        show,
        directory=directory,
        font_scale=font_scale,
    )
    return path

def _get_solution_positions(sol, n_expected=None):
    if not hasattr(sol, "ship_pos") or sol.ship_pos is None:
        return None

    pos = np.asarray(sol.ship_pos, dtype=float)

    if pos.ndim != 2 or pos.shape[1] != 2:
        return None

    if n_expected is not None:
        pos = pos[:n_expected]

    return pos


_PLOT_TIME_EPS = 1e-9
_OVERLAP_CURVE_RTOL = 1e-9
_OVERLAP_CURVE_ATOL = 1e-9
_OVERLAP_DOT_LENGTH_PT = 1.2
_OVERLAP_DOT_SPACING_PT = 2.8


def _parse_plot_datetime(value):
    if value is None:
        return None

    try:
        if hasattr(value, "to_pydatetime"):
            value = value.to_pydatetime()
        elif isinstance(value, np.datetime64):
            if np.isnat(value):
                return None
            value = value.astype("datetime64[us]").astype(datetime)
        elif isinstance(value, str):
            raw = value.strip()
            if not raw:
                return None
            if raw.endswith("Z"):
                raw = f"{raw[:-1]}+00:00"
            value = datetime.fromisoformat(raw)
    except (TypeError, ValueError, OverflowError):
        return None

    return value if isinstance(value, datetime) else None


def _plot_time_origin_datetime(sol):
    for attr in ("time_origin_datetime", "plot_time_origin_datetime"):
        origin = _parse_plot_datetime(getattr(sol, attr, None))
        if origin is not None:
            return origin
    return None


def _solutions_have_clock_time(solutions):
    return bool(solutions) and all(
        _plot_time_origin_datetime(sol) is not None for sol in solutions
    )


def _plot_time_axis_values(sol, elapsed_h, use_clock_time: bool):
    x = np.asarray(elapsed_h, dtype=float)
    if not use_clock_time:
        return x

    origin = _plot_time_origin_datetime(sol)
    if origin is None:
        return x

    out = np.full(x.shape, np.nan, dtype=float)
    finite = np.isfinite(x)
    if np.any(finite):
        out[finite] = mdates.date2num(
            [origin + timedelta(hours=float(offset)) for offset in x[finite]]
        )
    return out


def _plot_datetime_as_naive_utc(value):
    dt = _parse_plot_datetime(value)
    if dt is None:
        return None
    if dt.tzinfo is not None and dt.utcoffset() is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _solution_weather_override(sol):
    for attr in (
        "weather_override",
        "plot_weather_override",
        "synthetic_weather_override",
    ):
        override = getattr(sol, attr, None)
        if isinstance(override, dict) and bool(override.get("enabled", True)):
            return override
    return None


def _weather_override_window_datetimes(override):
    start = _parse_plot_datetime(
        override.get("start")
        or override.get("from")
        or override.get("start_datetime")
        or override.get("target_start")
    )
    end = _parse_plot_datetime(
        override.get("end")
        or override.get("until")
        or override.get("to")
        or override.get("end_datetime")
        or override.get("target_end")
    )
    if start is None or end is None:
        return None

    try:
        if not float(mdates.date2num(end)) > float(mdates.date2num(start)):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return start, end


def _weather_override_plot_window(sol, use_clock_time: bool):
    override = _solution_weather_override(sol)
    if override is None:
        return None

    window = _weather_override_window_datetimes(override)
    if window is None:
        return None
    start, end = window

    if use_clock_time:
        try:
            return float(mdates.date2num(start)), float(mdates.date2num(end))
        except (TypeError, ValueError, OverflowError):
            return None

    origin = _plot_datetime_as_naive_utc(_plot_time_origin_datetime(sol))
    start = _plot_datetime_as_naive_utc(start)
    end = _plot_datetime_as_naive_utc(end)
    if origin is None or start is None or end is None:
        return None

    return (
        (start - origin).total_seconds() / 3600.0,
        (end - origin).total_seconds() / 3600.0,
    )


def _weather_override_plot_windows(solutions, use_clock_time: bool):
    windows = []
    seen = set()
    for sol in solutions:
        window = _weather_override_plot_window(sol, use_clock_time)
        if window is None:
            continue
        x0, x1 = window
        if not (np.isfinite(x0) and np.isfinite(x1)) or x1 <= x0:
            continue
        key = (round(float(x0), 9), round(float(x1), 9))
        if key in seen:
            continue
        seen.add(key)
        windows.append((float(x0), float(x1)))
    return windows


def _finite_x_bounds_from_curves(curves):
    bounds = []
    for curve in curves:
        if curve is None:
            continue
        try:
            x = np.asarray(curve[0], dtype=float).reshape(-1)
        except (TypeError, ValueError, IndexError):
            continue
        finite = x[np.isfinite(x)]
        if finite.size:
            bounds.append((float(np.min(finite)), float(np.max(finite))))

    if not bounds:
        return None

    x0 = min(item[0] for item in bounds)
    x1 = max(item[1] for item in bounds)
    if not (np.isfinite(x0) and np.isfinite(x1)) or x1 <= x0:
        return None
    return x0, x1


def _clip_plot_window(window, x_bounds):
    if x_bounds is None:
        return None

    x0, x1 = window
    xmin, xmax = sorted((float(x_bounds[0]), float(x_bounds[1])))
    if not (np.isfinite(xmin) and np.isfinite(xmax)) or xmax <= xmin:
        return None

    x0 = max(float(x0), xmin)
    x1 = min(float(x1), xmax)
    if x1 <= x0 + _PLOT_TIME_EPS:
        return None
    return x0, x1


def _shade_weather_override_windows(ax, solutions, use_clock_time: bool, curves):
    x_bounds = _finite_x_bounds_from_curves(curves)
    if x_bounds is None:
        return []

    patches = []
    label_pending = True
    for window in _weather_override_plot_windows(solutions, use_clock_time):
        clipped = _clip_plot_window(window, x_bounds)
        if clipped is None:
            continue
        x0, x1 = clipped
        patches.append(
            ax.axvspan(
                x0,
                x1,
                color=WEATHER_DISTURBANCE_SHADE_COLOR,
                alpha=WEATHER_DISTURBANCE_SHADE_ALPHA,
                linewidth=0.0,
                label=WEATHER_DISTURBANCE_LABEL if label_pending else "_nolegend_",
                zorder=0.1,
            )
        )
        label_pending = False

    return patches


def _format_solution_time_axis(ax, use_clock_time: bool) -> str:
    if not use_clock_time:
        return "elapsed time [h]"

    _tight_x_axis(ax)
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))

    label = "time of day"
    formatter = "%H:%M"
    xlim = ax.get_xlim()
    if np.all(np.isfinite(xlim)):
        xmin, xmax = sorted(xlim)
        start = mdates.num2date(xmin).replace(tzinfo=None)
        end = mdates.num2date(xmax).replace(tzinfo=None)
        if start.date() != end.date():
            label = "date / time of day"
            formatter = "%b %d\n%H:%M"

    ax.xaxis.set_major_formatter(mdates.DateFormatter(formatter))
    return label


def _plot_timestep_dt(sol, T):
    timestep_dt = getattr(sol, "timestep_dt_h", None)
    if timestep_dt is not None:
        arr = np.asarray(timestep_dt, dtype=float).reshape(-1)
        if arr.shape == (T,):
            return arr

    return np.ones(T, dtype=float)


def _plot_timestep_boundaries(sol, T):
    timestep_dt = _plot_timestep_dt(sol, T)
    return np.concatenate(([0.0], np.cumsum(timestep_dt)))


def _plot_timestep_midpoints(sol, T):
    boundaries = _plot_timestep_boundaries(sol, T)
    return 0.5 * (boundaries[:-1] + boundaries[1:])


def _plot_segment_dt(sol, T, H):
    segment_dt = getattr(sol, "segment_dt_h", None)
    if segment_dt is not None:
        arr = np.asarray(segment_dt, dtype=float)
        if arr.shape == (T, H):
            return arr
        if H == 1 and arr.shape == (T,):
            return arr[:, None]

    timestep_dt = _plot_timestep_dt(sol, T)
    if H == 1:
        return timestep_dt[:, None]

    return np.repeat((timestep_dt / H)[:, None], H, axis=1)


def _plot_segment_midpoints_and_mask(sol, T, H):
    segment_dt = _plot_segment_dt(sol, T, H)
    starts = _plot_timestep_boundaries(sol, T)[:-1]
    offsets = np.cumsum(segment_dt, axis=1) - 0.5 * segment_dt
    x = starts[:, None] + offsets
    mask = segment_dt > _PLOT_TIME_EPS

    if not np.any(mask):
        mask = np.ones_like(segment_dt, dtype=bool)

    return x.reshape(-1), mask.reshape(-1)


def _plot_series_xy(sol, value):
    arr = np.asarray(value, dtype=float)

    if arr.ndim == 1:
        return _plot_timestep_midpoints(sol, arr.shape[0]), arr

    if arr.ndim == 2:
        T, H = arr.shape
        x, mask = _plot_segment_midpoints_and_mask(sol, T, H)
        return x[mask], arr.reshape(-1)[mask]

    y = arr.reshape(-1)
    return np.arange(len(y), dtype=float), y


def _plot_segment_boundaries_and_mask(sol, T, H):
    segment_dt = _plot_segment_dt(sol, T, H)
    timestep_starts = _plot_timestep_boundaries(sol, T)[:-1]
    segment_offsets = np.cumsum(segment_dt, axis=1) - segment_dt
    starts = timestep_starts[:, None] + segment_offsets
    ends = starts + segment_dt
    mask = segment_dt > _PLOT_TIME_EPS

    if not np.any(mask):
        mask = np.ones_like(segment_dt, dtype=bool)

    return starts.reshape(-1), ends.reshape(-1), mask.reshape(-1)


def _step_xy_from_intervals(starts, ends, values):
    starts = np.asarray(starts, dtype=float).reshape(-1)
    ends = np.asarray(ends, dtype=float).reshape(-1)
    values = np.asarray(values, dtype=float).reshape(-1)

    if values.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    return (
        np.concatenate([starts, [ends[-1]]]),
        np.concatenate([values, [values[-1]]]),
    )


def _plot_interval_series_xy(sol, value):
    arr = np.asarray(value, dtype=float)

    if arr.ndim == 1:
        boundaries = _plot_timestep_boundaries(sol, arr.shape[0])
        return _step_xy_from_intervals(boundaries[:-1], boundaries[1:], arr)

    if arr.ndim == 2:
        T, H = arr.shape
        starts, ends, mask = _plot_segment_boundaries_and_mask(sol, T, H)
        values = arr.reshape(-1)[mask]
        return _step_xy_from_intervals(starts[mask], ends[mask], values)

    y = arr.reshape(-1)
    x = np.arange(len(y), dtype=float)
    return x, y


def _plot_generator_interval_xy(sol, value):
    arr = np.asarray(value, dtype=float)

    if arr.ndim == 2:  # [nb_gen, T]
        nb_gen, T = arr.shape
        boundaries = _plot_timestep_boundaries(sol, T)
        if T == 0:
            return boundaries, np.empty((nb_gen, 0), dtype=float)
        y = np.concatenate([arr, arr[:, -1:]], axis=1)
        return boundaries, y

    if arr.ndim == 3:  # [nb_gen, T, H]
        nb_gen, T, H = arr.shape
        starts, ends, mask = _plot_segment_boundaries_and_mask(sol, T, H)
        values = arr.reshape(nb_gen, -1)[:, mask]
        if values.shape[1] == 0:
            return np.array([], dtype=float), values
        x = np.concatenate([starts[mask], [ends[mask][-1]]])
        y = np.concatenate([values, values[:, -1:]], axis=1)
        return x, y

    raise ValueError(f"Generator array must be [nb_gen,T] or [nb_gen,T,H], got {arr.shape}")


def _plot_line_curve(ax, x, y, label, curve_index, overlap_position=(1, 0), **kwargs):
    line_kwargs = {
        "linewidth": PLOT_LINEWIDTH,
        "alpha": 0.95,
        "label": label,
    }
    line_kwargs.update(_overlap_line_kwargs(*overlap_position))
    line_kwargs.update(_plot_marker_kwargs(curve_index, x))
    line_kwargs.update(kwargs)
    return ax.plot(x, y, **line_kwargs)


def _plot_step_curve(ax, x, y, label, curve_index, overlap_position=(1, 0), **kwargs):
    line_kwargs = {
        "linewidth": PLOT_LINEWIDTH,
        "alpha": 0.95,
        "label": label,
    }
    line_kwargs.update(_overlap_line_kwargs(*overlap_position))
    line_kwargs.update(_plot_marker_kwargs(curve_index, x))
    line_kwargs.update(kwargs)
    return ax.step(x, y, where="post", **line_kwargs)


def _same_plot_curve(curve_a, curve_b) -> bool:
    xa, ya = curve_a
    xb, yb = curve_b

    xa = np.asarray(xa, dtype=float)
    ya = np.asarray(ya, dtype=float)
    xb = np.asarray(xb, dtype=float)
    yb = np.asarray(yb, dtype=float)

    if xa.shape != xb.shape or ya.shape != yb.shape:
        return False

    return (
        np.allclose(
            xa,
            xb,
            rtol=_OVERLAP_CURVE_RTOL,
            atol=_OVERLAP_CURVE_ATOL,
            equal_nan=True,
        )
        and np.allclose(
            ya,
            yb,
            rtol=_OVERLAP_CURVE_RTOL,
            atol=_OVERLAP_CURVE_ATOL,
            equal_nan=True,
        )
    )


def _overlap_group_positions(curves):
    positions = [(1, 0)] * len(curves)
    groups = []

    for index, curve in enumerate(curves):
        if curve is None:
            continue

        for group in groups:
            if _same_plot_curve(curve, curves[group[0]]):
                group.append(index)
                break
        else:
            groups.append([index])

    for group in groups:
        for group_index, curve_index in enumerate(group):
            positions[curve_index] = (len(group), group_index)

    return positions


def _overlap_line_kwargs(group_size: int = 1, group_index: int = 0):
    group_size = max(int(group_size), 1)
    group_index = int(group_index) % group_size

    if group_size == 1:
        return {"linestyle": "-"}
    else:
        cycle = group_size * _OVERLAP_DOT_SPACING_PT
        gap = cycle - _OVERLAP_DOT_LENGTH_PT
        offset = (cycle * group_index) / group_size

    return {
        "linestyle": (offset, (_OVERLAP_DOT_LENGTH_PT, gap)),
        "dash_capstyle": "round",
    }


def _solution_map_trajectory_xy(sol, pos):
    fixed_path_xy = getattr(sol, "fixed_path_waypoints", None)
    crossing_point = getattr(sol, "crossing_point", None)

    if fixed_path_xy is not None:
        fixed_path_xy = np.asarray(fixed_path_xy, dtype=float)
        if (
            fixed_path_xy.ndim == 2
            and fixed_path_xy.shape[1] == 2
            and fixed_path_xy.shape[0] >= 2
        ):
            return fixed_path_xy[:, 0], fixed_path_xy[:, 1]

    if crossing_point is not None:
        Q = np.asarray(crossing_point, dtype=float)
        if Q.ndim == 2 and Q.shape[1] == 2 and Q.shape[0] == pos.shape[0] - 1:
            broken_x = []
            broken_y = []

            for t in range(pos.shape[0] - 1):
                p0 = pos[t]
                q = Q[t]
                p1 = pos[t + 1]

                broken_x.extend([p0[0], q[0], p1[0], np.nan])
                broken_y.extend([p0[1], q[1], p1[1], np.nan])

            return np.asarray(broken_x, dtype=float), np.asarray(broken_y, dtype=float)

        return None

    return pos[:, 0], pos[:, 1]


def _valid_xy_points(points):
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None

    finite = np.all(np.isfinite(arr), axis=1)
    arr = arr[finite]
    if arr.shape[0] == 0:
        return None

    return arr


def _scatter_xy_points(ax, points, **kwargs):
    arr = _valid_xy_points(points)
    if arr is None:
        return False

    ax.scatter(arr[:, 0], arr[:, 1], **kwargs)
    return True


def _is_jopspo_c_solution(sol, label) -> bool:
    values = [label, getattr(sol, "first_stage_optimizer", None)]

    for value in values:
        if value is None:
            continue
        key = "".join(ch for ch in str(value).lower() if ch.isalnum())
        if "jopspoc" in key or "jopsposeqc" in key:
            return True
        if "jointpath" in key and "continuousspeed" in key:
            return True

    return False


def _plot_generator_xy(sol, value):
    arr = np.asarray(value, dtype=float)

    if arr.ndim == 2:  # [nb_gen, T]
        return _plot_timestep_midpoints(sol, arr.shape[1]), arr

    if arr.ndim == 3:  # [nb_gen, T, H]
        nb_gen, T, H = arr.shape
        x, mask = _plot_segment_midpoints_and_mask(sol, T, H)
        return x[mask], arr.reshape(nb_gen, -1)[:, mask]

    raise ValueError(f"Generator array must be [nb_gen,T] or [nb_gen,T,H], got {arr.shape}")


def _plot_soc_xy(sol, value):
    y = np.asarray(value, dtype=float).reshape(-1)
    if y.size <= 1:
        return np.arange(len(y), dtype=float), y

    return _plot_timestep_boundaries(sol, y.size - 1), y


def _plot_set_index_xy(sol, set_idx):
    y = np.asarray(set_idx, dtype=float).reshape(-1)
    if y.size <= 1:
        return np.arange(len(y), dtype=float), y

    return _plot_timestep_boundaries(sol, y.size - 1), y


def _set_polygons_from_ineq(set_ineq, eps_poly=1e-9):
    polygons = []
    nb_sets = set_ineq.shape[2]

    for z in range(nb_sets):
        A = np.column_stack([
            set_ineq[1, :, z],  # x coefficient
            set_ineq[0, :, z],  # y coefficient
        ])
        b = set_ineq[2, :, z].astype(float)

        verts, _ = _halfspace_polygon_4ineq(A, b, eps=eps_poly)
        if verts is not None:
            polygons.append((z, verts))

    return polygons


def _draw_feasibility_map(ax, map_obj, alpha=0.35):
    navigability_map = getattr(map_obj, "navigability_map_path", None)
    if navigability_map is None:
        log.warning("[WARN] map object has no navigability_map_path")
        return False

    if not os.path.exists(navigability_map):
        log.warning("[WARN] navigability map not found: %s", navigability_map)
        return False

    nav = np.load(navigability_map)

    ax.imshow(
        nav,
        cmap="Greys",
        origin="lower",
        extent=[
            0.0,
            float(map_obj.info.span_km_east),
            0.0,
            float(map_obj.info.span_km_north),
        ],
        interpolation="nearest",
        alpha=alpha,
        zorder=0,
    )
    return True


def _draw_colored_sets(ax, set_ineq, alpha=0.25, eps_poly=1e-9, label_sets=True):
    polygons = _set_polygons_from_ineq(set_ineq, eps_poly=eps_poly)
    cmap = plt.get_cmap("tab20")

    all_verts = []

    for z, verts in polygons:
        color = cmap(z % cmap.N)
        all_verts.append(verts)

        ax.fill(
            verts[:, 0],
            verts[:, 1],
            color=color,
            alpha=alpha,
            zorder=2,
        )
        ax.plot(
            np.r_[verts[:, 0], verts[0, 0]],
            np.r_[verts[:, 1], verts[0, 1]],
            color=color,
            linewidth=1.0,
            zorder=3,
        )

        if label_sets:
            c = verts.mean(axis=0)
            ax.text(
                c[0],
                c[1],
                str(z),
                fontsize=8,
                ha="center",
                va="center",
                zorder=4,
            )

    return all_verts


def _plot_solution_map_overlay(
    solutions,
    labels,
    map_obj,
    T,
    show=False,
    directory=PLOTS,
    name="cmp_ship_pos_xy_map",
    draw_feasibility=True,
    draw_sets=True,
    show_positions=False,
    show_crossing_points=False,
    show_optimizer_points=False,
    font_scale: float = 1.0,
):
    positions = [_get_solution_positions(sol, T + 1) for sol in solutions]
    trajectory_curves = [
        _solution_map_trajectory_xy(sol, pos)
        if pos is not None and pos.shape[0] > 0
        else None
        for sol, pos in zip(solutions, positions)
    ]
    overlap_positions = _overlap_group_positions(trajectory_curves)

    if not any(pos is not None and pos.shape[0] > 0 for pos in positions):
        log.warning("[WARN] No valid ship_pos found; skipping solution map overlay.")
        return

    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=150)

    all_xy = []

    if draw_feasibility:
        _draw_feasibility_map(ax, map_obj)

    if draw_sets:
        set_polys = _draw_colored_sets(ax, map_obj.set_ineq)
        all_xy.extend(set_polys)

    jopspo_c_helper_label_added = False

    for curve_index, (sol, pos, label, overlap_position) in enumerate(
        zip(solutions, positions, labels, overlap_positions)
    ):
        if pos is None or pos.shape[0] == 0:
            continue

        pos = np.asarray(pos, dtype=float)

        fixed_path_xy = getattr(sol, "fixed_path_waypoints", None)
        crossing_point = getattr(sol, "crossing_point", None)

        color = ax._get_lines.get_next_color()

        # ============================================================
        # FIXED PATH SOLUTIONS
        # ============================================================
        if fixed_path_xy is not None:

            fixed_path_xy = np.asarray(fixed_path_xy, dtype=float)

            if (
                fixed_path_xy.ndim == 2
                and fixed_path_xy.shape[1] == 2
                and fixed_path_xy.shape[0] >= 2
            ):
                all_xy.append(fixed_path_xy)

                # Main displayed trajectory
                _plot_line_curve(
                    ax,
                    fixed_path_xy[:, 0],
                    fixed_path_xy[:, 1],
                    label,
                    curve_index,
                    overlap_position,
                    color=color,
                    zorder=10,
                )

                # Optional timestep positions
                if show_positions:
                    _scatter_xy_points(
                        ax,
                        pos,
                        s=24,
                        marker="o",
                        color=color,
                        zorder=12,
                    )

                if show_optimizer_points:
                    _scatter_xy_points(
                        ax,
                        fixed_path_xy,
                        s=28,
                        marker="D",
                        facecolors="none",
                        edgecolors=color,
                        linewidths=0.9,
                        zorder=13,
                    )

        # ============================================================
        # GLOBAL / BROKEN SEGMENT SOLUTIONS
        # ============================================================
        elif crossing_point is not None:

            Q = np.asarray(crossing_point, dtype=float)

            log.debug("[PLOT DEBUG] %s", label)
            log.debug("pos shape: %s", pos.shape)
            log.debug("crossing_point shape: %s", Q.shape)
            log.debug("fixed_path_waypoints is None: %s", fixed_path_xy is None)

            if (
                Q.ndim == 2
                and Q.shape[1] == 2
                and Q.shape[0] == pos.shape[0] - 1
            ):

                broken_x = []
                broken_y = []

                for t in range(pos.shape[0] - 1):

                    p0 = pos[t]
                    q = Q[t]
                    p1 = pos[t + 1]

                    broken_x.extend([p0[0], q[0], p1[0], np.nan])
                    broken_y.extend([p0[1], q[1], p1[1], np.nan])

                broken_xy = np.column_stack([broken_x, broken_y])
                all_xy.append(broken_xy[np.isfinite(broken_xy[:, 0])])

                # Main displayed trajectory
                _plot_line_curve(
                    ax,
                    broken_x,
                    broken_y,
                    label,
                    curve_index,
                    overlap_position,
                    color=color,
                    zorder=10,
                )

                # Optional timestep positions
                if show_positions:
                    _scatter_xy_points(
                        ax,
                        pos,
                        s=22,
                        marker="o",
                        color=color,
                        zorder=12,
                    )

                # Optional transition/crossing points
                if show_crossing_points:
                    if _is_jopspo_c_solution(sol, label):
                        point_label = (
                            JOPSPO_C_HELPER_POINT_LABEL
                            if not jopspo_c_helper_label_added
                            else None
                        )
                        did_scatter = _scatter_xy_points(
                            ax,
                            Q,
                            s=42,
                            marker="X",
                            color=JOPSPO_C_HELPER_POINT_COLOR,
                            edgecolors="white",
                            linewidths=0.5,
                            label=point_label,
                            zorder=14,
                        )
                        jopspo_c_helper_label_added = (
                            jopspo_c_helper_label_added or did_scatter
                        )
                    else:
                        _scatter_xy_points(
                            ax,
                            Q,
                            s=28,
                            marker="x",
                            color=color,
                            zorder=13,
                        )

        # ============================================================
        # FALLBACK
        # ============================================================
        else:

            all_xy.append(pos)

            _plot_line_curve(
                ax,
                pos[:, 0],
                pos[:, 1],
                label,
                curve_index,
                overlap_position,
                color=color,
                zorder=10,
            )

            if show_positions:
                _scatter_xy_points(
                    ax,
                    pos,
                    s=24,
                    marker="o",
                    color=color,
                    zorder=12,
                )

        # Start/end markers
        ax.scatter(
            pos[0, 0],
            pos[0, 1],
            s=70,
            marker="s",
            color=color,
            zorder=15,
        )

        ax.scatter(
            pos[-1, 0],
            pos[-1, 1],
            s=90,
            marker="*",
            color=color,
            zorder=15,
        )

    # ============================================================
    # AXIS LIMITS
    # ============================================================
    if all_xy:
        all_xy = np.vstack(all_xy)

        xmin, ymin = np.nanmin(all_xy, axis=0)
        xmax, ymax = np.nanmax(all_xy, axis=0)

        dx = max(xmax - xmin, 1e-6)
        dy = max(ymax - ymin, 1e-6)

        pad = 0.08

        ax.set_xlim(xmin - pad * dx, xmax + pad * dx)
        ax.set_ylim(ymin - pad * dy, ymax + pad * dy)

    else:
        ax.set_xlim(0, map_obj.info.span_km_east)
        ax.set_ylim(0, map_obj.info.span_km_north)

    ax.set_aspect("equal", adjustable="box")

    _style_legend(ax, **_map_legend_kwargs(ax, map_obj))

    _finalize_axis(
        ax,
        xlabel=MAP_X0_LABEL_KM,
        ylabel=MAP_X1_LABEL_KM,
        title="Ship trajectory over feasibility map",
    )

    _save_and_maybe_show(fig, name, show, directory=directory, font_scale=font_scale)

# ====================== MAIN SUMMARY / PLOTTING FUNCTIONS ======================
def _print_cost_summary_vs_benchmark(solutions, labels, benchmark_label):
    """
    Print absolute costs and percentage difference relative to a benchmark.

    Percentage formula:
        (sol.cost - benchmark.cost) / benchmark.cost * 100

    Negative percentage  -> cheaper than benchmark
    Positive percentage  -> more expensive than benchmark
    """

    def _cost_or_nan(sol):
        try:
            return float(sol.estimated_cost)
        except (TypeError, ValueError, AttributeError):
            return np.nan

    def _status_label(sol):
        status = solution_solver_status(sol)
        if status:
            return status
        if getattr(sol, "is_valid", True) is False and not np.isfinite(_cost_or_nan(sol)):
            return "failed"
        return "N/A"

    costs = np.array([_cost_or_nan(sol) for sol in solutions], dtype=float)

    log.verbose("=" * 80)
    log.verbose("COST SUMMARY VS BENCHMARK")
    log.verbose("=" * 80)

    # Find benchmark
    if benchmark_label not in labels:
        log.warning("[WARN] Benchmark '%s' not found in labels: %s", benchmark_label, labels)
        benchmark_idx = None
        benchmark_cost = np.nan
    else:
        benchmark_idx = labels.index(benchmark_label)
        benchmark_cost = costs[benchmark_idx]
        if not np.isfinite(benchmark_cost):
            log.warning(
                "[WARN] Benchmark '%s' does not have a finite cost; percentage differences are unavailable.",
                benchmark_label,
            )

    log.verbose("Benchmark: %s", benchmark_label)
    log.verbose("-" * 80)
    has_finite_benchmark = np.isfinite(benchmark_cost)

    for label, sol, cost in zip(labels, solutions, costs):

        solve_time = getattr(sol, "solve_time", np.nan)
        validity_label = "" if getattr(sol, "is_valid", True) else " [INVALID]"
        fit_warning_label = (
            " [FIT WARN]"
            if getattr(sol, "fit_range_warnings", {}) or {}
            else ""
        )
        quality_label = f"{validity_label}{fit_warning_label}"
        status_text = _status_label(sol)

        if not np.isfinite(cost):
            solve_text = f"{solve_time:>8.2f} s" if np.isfinite(solve_time) else f"{'N/A':>8s} s"
            log.verbose(
                f"{label:<35s}: "
                f"{'N/A':>12s} $          "
                f"{solve_text}   "
                f"{status_text:>10s}   "
                f"{'N/A':>10s}{fit_warning_label}"
            )
            continue

        if not has_finite_benchmark or abs(benchmark_cost) < 1e-12:
            percent_diff = np.nan
        else:
            percent_diff = (
                (cost - benchmark_cost) / benchmark_cost
            ) * 100.0

        delta = cost - benchmark_cost if has_finite_benchmark else np.nan

        if label == benchmark_label and benchmark_idx is not None:
            log.verbose(
                f"{label:<35s}: "
                f"{cost:>12,.6f} ${quality_label:<21s}"
                f"{solve_time:>8.2f} s   "
                f"{status_text:>24s}   "
                f"(benchmark)"
            )
        else:
            percent_text = (
                f"{percent_diff:>10.4f}%"
                if np.isfinite(percent_diff)
                else f"{'N/A':>10s}"
            )
            delta_text = (
                f"(Delta = {delta:,.6f} $)"
                if np.isfinite(delta)
                else "(Delta = N/A $)"
            )
            log.verbose(
                f"{label:<35s}: "
                f"{cost:>12,.6f} ${quality_label:<21s}"
                f"{solve_time:>8.2f} s   "
                f"{status_text:>24s}   "
                f"{percent_text}   "
                f"{delta_text}"
            )

    log.verbose("=" * 80)

    def _segment_dt(sol, T, H):
        segment_dt = getattr(sol, "segment_dt_h", None)
        if segment_dt is not None:
            arr = np.asarray(segment_dt, dtype=float)
            if arr.shape == (T, H):
                return arr
            if arr.shape == (T,) and H == 1:
                return arr[:, None]

        timestep_dt = getattr(sol, "timestep_dt_h", None)
        if timestep_dt is None:
            return np.ones((T, H), dtype=float)

        timestep_dt = np.asarray(timestep_dt, dtype=float).reshape(-1)
        if timestep_dt.shape != (T,):
            return np.ones((T, H), dtype=float)

        if H == 1:
            return timestep_dt[:, None]
        return np.repeat((timestep_dt / H)[:, None], H, axis=1)

    def _time_weighted_sum(sol, value):
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 3:
            T, H = arr.shape[1], arr.shape[2]
            dt = _segment_dt(sol, T, H)
            return float(np.sum(arr * dt[None, :, :]))
        if arr.ndim == 2:
            T, H = arr.shape
            dt = _segment_dt(sol, T, H)
            return float(np.sum(arr * dt))
        if arr.ndim == 1:
            T = arr.shape[0]
            dt = _segment_dt(sol, T, 1)[:, 0]
            return float(np.sum(arr * dt))
        return float(np.sum(arr))

    def _generator_time_weighted_sum(sol, value):
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 3:
            T, H = arr.shape[1], arr.shape[2]
            dt = _segment_dt(sol, T, H)
            return float(np.sum(arr * dt[None, :, :]))
        if arr.ndim == 2:
            T = arr.shape[1]
            dt = _segment_dt(sol, T, 1)[:, 0]
            return float(np.sum(arr * dt[None, :]))
        return _time_weighted_sum(sol, arr)

    log.verbose("COMPONENT SUMMARY")
    log.verbose("-" * 80)
    log.verbose(
        f"{'Label':<35s} "
        f"{'dist km':>10s} "
        f"{'prop MWh':>10s} "
        f"{'gen $':>12s} "
        f"{'shore $':>10s} "
        f"{'SOC f':>10s}"
    )

    for label, sol in zip(labels, solutions):
        required = ("gen_costs", "shore_power_cost", "prop_power", "SOC")
        if any(not hasattr(sol, name) for name in required):
            continue
        transition_cost = float(getattr(sol, "generator_transition_cost", 0.0) or 0.0)
        gen_cost = _generator_time_weighted_sum(sol, sol.gen_costs) + transition_cost
        shore_cost = _time_weighted_sum(sol, sol.shore_power_cost)
        prop_energy = _time_weighted_sum(sol, sol.prop_power)
        final_soc = float(np.asarray(sol.SOC, dtype=float).reshape(-1)[-1])
        total_distance = float(getattr(sol, "total_distance", np.nan))
        log.verbose(
            f"{label:<35s} "
            f"{total_distance:>10.3f} "
            f"{prop_energy:>10.3f} "
            f"{gen_cost:>12.3f} "
            f"{shore_cost:>10.3f} "
            f"{final_soc:>10.3f}"
        )

    log.verbose("=" * 80)

def plot_solutions(
    solutions,
    labels=None,
    benchmark_label=None,
    show=False,
    subfolder=None,
    map=None,
    output_root=None,
    text_size: str = "default",
):
    set_ieee_plot_style()
    font_scale = plot_font_scale(text_size)

    if labels is None:
        labels = [f"Solution {i}" for i in range(len(solutions))]

    if len(labels) != len(solutions):
        raise ValueError("labels must have the same length as solutions.")

    summary_solutions = list(solutions)
    summary_labels = list(labels)
    plot_pairs = []
    for label, sol in zip(summary_labels, summary_solutions):
        try:
            cost = float(getattr(sol, "estimated_cost", np.nan))
        except (TypeError, ValueError):
            cost = np.nan
        if hasattr(sol, "T_future") and np.isfinite(cost):
            plot_pairs.append((label, sol))
    labels = [label for label, _ in plot_pairs]
    solutions = [sol for _, sol in plot_pairs]

    directory = output_root if output_root is not None else PLOTS
    if subfolder is not None:
        directory = os.path.join(directory, subfolder)
    os.makedirs(directory, exist_ok=True)

    if benchmark_label is not None:
        _print_cost_summary_vs_benchmark(summary_solutions, summary_labels, benchmark_label)

    if not solutions:
        return

    T = max(int(sol.T_future) for sol in solutions)
    use_clock_time = _solutions_have_clock_time(solutions)

    def _plot_attr(attr, title, ylabel, filename):
        fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)

        curves = []
        for curve_index, (sol, label) in enumerate(zip(solutions, labels)):
            if not hasattr(sol, attr) or getattr(sol, attr) is None:
                continue

            x, y = _plot_interval_series_xy(sol, getattr(sol, attr))
            if len(y) == 0:
                continue
            x = _plot_time_axis_values(sol, x, use_clock_time)
            curves.append((x, y, label, curve_index))

        overlap_positions = _overlap_group_positions(
            [(x, y) for x, y, _, _ in curves]
        )

        for (x, y, label, curve_index), overlap_position in zip(curves, overlap_positions):
            _plot_step_curve(ax, x, y, label, curve_index, overlap_position)

        _shade_weather_override_windows(ax, solutions, use_clock_time, curves)
        _style_legend(ax, **_solution_time_series_legend_kwargs(filename))
        _finalize_axis(
            ax,
            xlabel=_format_solution_time_axis(ax, use_clock_time),
            ylabel=ylabel,
            title=title,
        )
        _save_and_maybe_show(fig, filename, show, directory=directory, font_scale=font_scale)

    # ============================================================
    # 1) Map overlay
    # ============================================================
    if map is not None:
        _plot_solution_map_overlay(
            solutions=solutions,
            labels=labels,
            map_obj=map,
            T=T,
            show=show,
            directory=directory,
            name="cmp_ship_pos_xy_map",
            draw_feasibility=True,
            draw_sets=True,
            font_scale=font_scale,
        )
        _plot_solution_map_overlay(
            solutions=solutions,
            labels=labels,
            map_obj=map,
            T=T,
            show=show,
            directory=directory,
            name="cmp_ship_pos_xy_map_points",
            draw_feasibility=True,
            draw_sets=True,
            show_positions=True,
            show_crossing_points=True,
            show_optimizer_points=True,
            font_scale=font_scale,
        )

    # ============================================================
    # 2) Scalar / timestep-or-segment series
    # ============================================================
    _plot_attr("speed_mag", "Ship speed magnitude", "speed [m/s]", "cmp_speed_mag")
    _plot_attr("speed_rel_water_mag", "Ship water-relative speed magnitude", "speed [m/s]", "cmp_speed_rel_mag")
    _plot_attr("prop_power", "Propulsion power", "propulsion power [MW]", "cmp_prop_power")

    for attr, title in [
        ("wind_resistance", "Wind resistance"),
        ("calm_water_resistance", "Calm-water resistance"),
        ("total_resistance", "Total resistance"),
    ]:
        _plot_attr(attr, title, "force / resistance [MN]", f"cmp_{attr}")

    for attr, title, ylabel in [
        ("solar_power", "Solar power", "power [MW]"),
        ("shore_power", "Shore power", "power [MW]"),
        ("battery_charge", "Battery charge", "power [MW]"),
        ("battery_discharge", "Battery discharge", "power [MW]"),
        ("shore_power_cost", "Shore power cost", "cost rate / cost command"),
    ]:
        _plot_attr(attr, title, ylabel, f"cmp_{attr}")

    # ============================================================
    # 3) SOC
    # ============================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)

    curves = []
    for curve_index, (sol, label) in enumerate(zip(solutions, labels)):
        x, y = _plot_soc_xy(sol, sol.SOC)
        x = _plot_time_axis_values(sol, x, use_clock_time)
        curves.append((x, y, label, curve_index))

    overlap_positions = _overlap_group_positions([(x, y) for x, y, _, _ in curves])

    for (x, y, label, curve_index), overlap_position in zip(curves, overlap_positions):
        _plot_line_curve(ax, x, y, label, curve_index, overlap_position)

    _shade_weather_override_windows(ax, solutions, use_clock_time, curves)
    _style_legend(ax)
    _finalize_axis(
        ax,
        xlabel=_format_solution_time_axis(ax, use_clock_time),
        ylabel="SOC [MWh]",
        title="Battery state of charge",
    )
    _save_and_maybe_show(fig, "cmp_SOC", show, directory=directory, font_scale=font_scale)

    # ============================================================
    # 4) Total generation power
    # ============================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)

    curves = []
    for curve_index, (sol, label) in enumerate(zip(solutions, labels)):
        x, gen_power = _plot_generator_interval_xy(sol, sol.generation_power)
        y = np.sum(gen_power, axis=0)
        if len(y) == 0:
            continue
        x = _plot_time_axis_values(sol, x, use_clock_time)
        curves.append((x, y, label, curve_index))

    overlap_positions = _overlap_group_positions([(x, y) for x, y, _, _ in curves])

    for (x, y, label, curve_index), overlap_position in zip(curves, overlap_positions):
        _plot_step_curve(ax, x, y, label, curve_index, overlap_position)

    _shade_weather_override_windows(ax, solutions, use_clock_time, curves)
    _style_legend(ax)
    _finalize_axis(
        ax,
        xlabel=_format_solution_time_axis(ax, use_clock_time),
        ylabel="total generation power [MW]",
        title="Total generation power",
    )
    _save_and_maybe_show(fig, "cmp_total_generation_power", show, directory=directory, font_scale=font_scale)

    # ============================================================
    # 5) Total generator cost
    # ============================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)

    curves = []
    for curve_index, (sol, label) in enumerate(zip(solutions, labels)):
        x, gen_costs = _plot_generator_interval_xy(sol, sol.gen_costs)
        y = np.sum(gen_costs, axis=0)
        if len(y) == 0:
            continue
        x = _plot_time_axis_values(sol, x, use_clock_time)
        curves.append((x, y, label, curve_index))

    overlap_positions = _overlap_group_positions([(x, y) for x, y, _, _ in curves])

    for (x, y, label, curve_index), overlap_position in zip(curves, overlap_positions):
        _plot_step_curve(ax, x, y, label, curve_index, overlap_position)

    _shade_weather_override_windows(ax, solutions, use_clock_time, curves)
    _style_legend(ax)
    _finalize_axis(
        ax,
        xlabel=_format_solution_time_axis(ax, use_clock_time),
        ylabel="total generator cost [$ / h]",
        title="Total generator cost",
    )
    _save_and_maybe_show(fig, "cmp_total_generator_cost", show, directory=directory, font_scale=font_scale)

    # ============================================================
    # 6) Set index
    # ============================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)

    curves = []
    for curve_index, (sol, label) in enumerate(zip(solutions, labels)):
        set_selection = np.asarray(sol.set_selection, dtype=float)
        set_idx = np.argmax(set_selection, axis=1)
        x, y = _plot_set_index_xy(sol, set_idx)
        x = _plot_time_axis_values(sol, x, use_clock_time)
        curves.append((x, y, label, curve_index))

    overlap_positions = _overlap_group_positions([(x, y) for x, y, _, _ in curves])

    for (x, y, label, curve_index), overlap_position in zip(curves, overlap_positions):
        _plot_step_curve(ax, x, y, label, curve_index, overlap_position)

    _shade_weather_override_windows(ax, solutions, use_clock_time, curves)
    _style_legend(ax)
    _finalize_axis(
        ax,
        xlabel=_format_solution_time_axis(ax, use_clock_time),
        ylabel="set index",
        title="Selected set",
    )
    _save_and_maybe_show(fig, "cmp_set_index", show, directory=directory, font_scale=font_scale)

    # ============================================================
    # 7) Total estimated cost summary
    # ============================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)

    costs = [float(sol.estimated_cost) for sol in solutions]
    ax.bar(np.arange(len(costs)), costs)
    ax.set_xticks(np.arange(len(costs)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    for tick in ax.get_xticklabels():
        tick.set_fontfamily(_legend_monospace_families())

    _finalize_axis(
        ax,
        xlabel="solution",
        ylabel="estimated cost [$]",
        title="Estimated total cost",
    )
    _save_and_maybe_show(fig, "cmp_estimated_cost", show, directory=directory, font_scale=font_scale)


def load_solutions_from_pkl(
    filenames: List[str],
    subfolder: str | None = None,
    output_root=None,
) -> List[Any]:
    """
    Load a list of solution objects from pickle files.

    Parameters
    ----------
    filenames : list of str
        List of .pkl filenames (not full paths).
    subfolder : str | None
        Optional subfolder inside PLOTS where files are stored.

    Returns
    -------
    solutions : list
        List of loaded solution objects.
    """

    # Resolve directory (same logic as in plot_solutions)
    root = output_root if output_root is not None else PLOTS
    base_dir = os.path.join(root, subfolder) if subfolder else root

    solutions = []

    for fname in filenames:
        fpath = os.path.join(base_dir, fname)

        if not os.path.exists(fpath):
            raise FileNotFoundError(f"File not found: {fpath}")

        with open(fpath, "rb") as f:
            sol = pickle.load(f)

        solutions.append(sol)

    log.verbose("Loaded %d solution(s) from: %s", len(solutions), base_dir)
    return solutions

def plot_weather_snapshot(
    map,
    weather,
    variable="current_x",
    t_index=0,
    show: bool = False,
    output_root=None,
    text_size: str = "default",
):
    """
    Quick 2D visualization of a weather variable at a given timestep.

    variable: one of [
        "current_x", "current_y", "wind_x", "wind_y",
        "irradiance", "temperature"
    ]

    Figure is saved in PLOTS.
    """
    set_ieee_plot_style()
    font_scale = plot_font_scale(text_size)

    data = getattr(weather, variable)[:, t_index]
    centroids = map.set_centroids

    xs = centroids[:, 0]
    ys = centroids[:, 1]

    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=150)
    sc = ax.scatter(xs, ys, c=data, s=200, cmap="viridis", edgecolor="k")

    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(f"{variable} at t={t_index}")

    ax.set_aspect("equal", adjustable="box")
    _finalize_axis(
        ax,
        xlabel=MAP_X0_LABEL_KM,
        ylabel=MAP_X1_LABEL_KM,
        title=f"Weather snapshot: {variable} (t={t_index})",
    )

    directory = output_root if output_root is not None else PLOTS
    _save_and_maybe_show(
        fig,
        f"weather_snapshot_{variable}_t{t_index}",
        show,
        directory=directory,
        font_scale=font_scale,
    )

def plot_sets_and_points(
    ship_pos: np.ndarray,
    set_ineq: np.ndarray,
    eps_in: float = 0.0,
    eps_poly: float = 1e-9,
    name: str = "sets_and_trajectory",
    show: bool = False,
    output_root=None,
    text_size: str = "default",
):
    set_ieee_plot_style()
    font_scale = plot_font_scale(text_size)
    ship_pos = np.asarray(ship_pos, dtype=float)

    if ship_pos.ndim == 1:
        assert ship_pos.shape == (2,), \
            f"ship_pos must be shape (2,) or (T,2), got {ship_pos.shape}"
        ship_pos = ship_pos[None, :]

    assert ship_pos.ndim == 2 and ship_pos.shape[1] == 2, \
        f"ship_pos must be shape (T,2), got {ship_pos.shape}"

    T = ship_pos.shape[0]
    nb_sets = set_ineq.shape[2]

    x = ship_pos[:, 0]
    y = ship_pos[:, 1]

    vals_all = (
        y[:, None, None] * set_ineq[0, :, :]
        + x[:, None, None] * set_ineq[1, :, :]
        + set_ineq[2, :, :]
    )
    in_set = np.all(vals_all >= -eps_in, axis=1).astype(int)

    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=140)
    cmap = plt.get_cmap("tab20")
    any_poly = False

    for z in range(nb_sets):
        A = np.column_stack([
            set_ineq[1, :, z],
            set_ineq[0, :, z],
        ])
        b = set_ineq[2, :, z].astype(float)

        verts, _ = _halfspace_polygon_4ineq(A, b, eps=eps_poly)

        color = cmap(z % cmap.N)
        if verts is not None:
            any_poly = True
            ax.fill(verts[:, 0], verts[:, 1], alpha=0.25, color=color)
            ax.plot(
                np.r_[verts[:, 0], verts[0, 0]],
                np.r_[verts[:, 1], verts[0, 1]],
                linewidth=1.0,
                color=color,
            )
            c = verts.mean(axis=0)
            ax.text(c[0], c[1], str(z), fontsize=9 if font_scale > 1.0 else plt.rcParams["font.size"])

    ax.plot(
        x,
        y,
        "-o",
        linewidth=PLOT_LINEWIDTH,
        markersize=PLOT_MARKERSIZE,
        label="trajectory",
    )
    ax.scatter(x[0], y[0], s=80, marker="s", label="start")
    ax.scatter(x[-1], y[-1], s=80, marker="*", label="end")

    if any_poly:
        all_verts = []
        for z in range(nb_sets):
            A = np.column_stack([set_ineq[1, :, z], set_ineq[0, :, z]])
            b = set_ineq[2, :, z].astype(float)
            verts, _ = _halfspace_polygon_4ineq(A, b, eps=eps_poly)
            if verts is not None:
                all_verts.append(verts)

        if all_verts:
            all_verts = np.vstack(all_verts)
            xmin, ymin = all_verts.min(axis=0)
            xmax, ymax = all_verts.max(axis=0)
            dx = max(1e-6, xmax - xmin)
            dy = max(1e-6, ymax - ymin)
            pad = 0.08
            ax.set_xlim(xmin - pad * dx, xmax + pad * dx)
            ax.set_ylim(ymin - pad * dy, ymax + pad * dy)
    else:
        xmin, ymin = ship_pos.min(axis=0)
        xmax, ymax = ship_pos.max(axis=0)
        ax.set_xlim(xmin - 50, xmax + 50)
        ax.set_ylim(ymin - 50, ymax + 50)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.set_xlabel(MAP_X0_SYMBOL)
    ax.set_ylabel(MAP_X1_SYMBOL)
    _style_legend(ax)

    directory = output_root if output_root is not None else PLOTS
    _save_and_maybe_show(fig, name, show, directory=directory, font_scale=font_scale)
    return in_set
