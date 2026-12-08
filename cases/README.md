# Test Cases

Each test case is a self-contained folder with the editable inputs for one run:

- `case.toml`: run switches and output/cache options
- `ship.toml`: ship and power-system parameters
- `map.toml`: map parameters and optional speed limits
- `itinerary.toml`: ports, timing, fuel price, SOC targets, auxiliary load
- `weather.toml`: paths to the NetCDF weather files in `weather_data/`
- `map/`: generated map arrays used by the optimizer

Run a case with:

```powershell
python optimize.py --case cases/sept-iles-gaspe
```

Cases can define multiple experiment scenarios in `case.toml`. When scenarios
are present, `python optimize.py --case <case>` runs every scenario by default
unless `[run].scenarios` names a smaller default set:

```toml
[run]
scenarios = ["jan01", "mar01"]  # optional; omit to run all [[scenario]] entries

[[scenario]]
name = "jan01"
departure_date = "2025-01-01"
weather_variant = "jan01"

[[scenario]]
name = "mar01"
departure_date = "2025-03-01"
weather_variant = "mar01"
```

FiPSPo-TI re-freezes trajectory-indexed weather iteratively. Configure the total
number of FiPSPo-TI solves in `case.toml`; the first solve is the original
constant-speed-reference solve:

```toml
[run]
fipspo_ti_iterations = 5  # default; total solves, not extra refinement solves
```

FiPSPo-Seq-TI uses the same iteration count and constant-speed starting
reference. Each iteration minimizes voyage propulsion energy and uses the resulting
speed profile to sample weather for the next iteration. It retains the successful
iteration with the lowest modeled propulsion energy, then minimizes dispatch cost
once with that profile's propulsion demand and solar inputs fixed. The iteration
CSV records the propulsion energy and selected iteration. FiPSPo-Seq-TI runs in
the default `1D` and `both` suites.

```powershell
python optimize.py --case cases/halifax-grande-entree --optimizer fipspo_seq_ti --variant nov01
```

FiPSPo-Seq-SA and FiPSPo-Seq-ST use the same fixed route and weather model as
FiPSPo-SA and FiPSPo-ST, respectively. Each minimizes propulsion energy before
fixing the speed profile and optimizing dispatch. FiPSPo-Seq-ST also fixes the
speed solve's segment assignments for the solar availability calculation. Both
sequential benchmarks run in the default `1D` and `both` suites.

```powershell
python optimize.py --case cases/halifax-grande-entree --optimizer fipspo_seq_sa --variant jan01
python optimize.py --case cases/halifax-grande-entree --optimizer fipspo_seq_st --variant jan01
```

The run summary includes modeled and evaluated propulsion energy in MWh alongside
operating cost and final SOC. A failed sequential solve identifies the speed or
dispatch stage in `failure_reason`.

JoPSPo-Seq-D and JoPSPo-Seq-C use the route and speed formulations of JoPSPo-D
and JoPSPo-C, respectively. First they optimize the path and speed together to
minimize total voyage propulsion energy. Then they fix the path, zone assignments,
and propulsion demand and minimize dispatch cost. Seq-D uses two half-timestep
dispatch slots, while Seq-C uses one per timestep. Seq-D runs in the default
`2D` and `both` suites, and Seq-C runs in the default `both` suite.

```powershell
python optimize.py --case cases/halifax-grande-entree --optimizer jopspo_seq_d --variant nov01
python optimize.py --case cases/halifax-grande-entree --optimizer jopspo_seq_c --variant nov01
```

Limit each MOSEK-backed CVXPY solve from `case.toml`:

```toml
[run]
solve_time_limit_hours = 12
```

Enable cost-aware power-balance repair and Greedy dispatch in `case.toml`.

```toml
[run]
prefer_cheaper_generators = true
```

When more power is needed at port, the evaluator and Greedy controller increase
online generator output while its marginal fuel cost (including the itinerary's
fuel price) is below the shore tariff. They use shore power at equal or higher
generator cost, then draw on remaining generator capacity if shore power is
insufficient. The evaluator uses the same priority when restoring terminal
battery charge. Set the option to `false` or omit it to use shore power first.

Weather variants stay in `weather.toml`:

```toml
[variants.jan01.files]
currents = "../../weather_data/hal_ge/jan01/currents.nc"
atmo = "../../weather_data/hal_ge/jan01/atmo.nc"
sun = "../../weather_data/hal_ge/jan01/sun.nc"
```

For scenario-driven dates, `itinerary.toml` may use a schedule template instead
of hard-coded transit datetimes:

```toml
[schedule]
departure_time = "06:00"
sail_time_h = 30
origin_port_time_h = 3
destination_port_time_h = 3
```

Run or resume scenario batches with:

```powershell
python optimize.py --case cases/halifax-grande-entree
python optimize.py --resume-batch results/batches/<batch_id>
python optimize.py --case cases/halifax-grande-entree --optimizer jopspo_d --variant jan01
```

`optimize.py` generates one shortest path for the case and uses it as the fixed
route for the downstream speed-power modules. The generated route is saved
before any optimizer is called.

To fit models across the ship's operating range, enable the option in `case.toml`.

```toml
[fit_range]
fit_all_operating_range = true
```

This fits over speeds from 1 m/s to the configured maximum, the configured
propulsion power limits, and resistance from zero to the estimated peak total
thrust within the propeller RPM and shaft-power limits. The setting takes
precedence over any fitting factors in the same table.

When the option is omitted or `false`, CVXship uses the SPaCS-derived fit range.
Adjust it per case with the fitting factors shown below.

```toml
[fit_range]
lower_speed_factor = 0.85
upper_speed_factor = 1.1
lower_res_factor = 0.7
upper_res_factor = 1.2
lower_prop_factor = 0.7
upper_prop_factor = 1.2
```

Every run saves the generated route:

- `results/runs/<run_id>/routes/path_solution.json`: CVXship-ready projected
  waypoints, set sequence, and distance.
- `results/runs/<run_id>/routes/path_waypoints.csv`: the same waypoints in a
  spreadsheet-friendly format.

To reuse a previously saved CVXship path:

```toml
[run]
path_generator = "saved"
path_solution_json = "../../results/runs/<run_id>/routes/path_solution.json" # relative to the case dir
```

Build or edit a case map with:

```powershell
python build_map.py --case cases/sept-iles-gaspe
```

Seed a fresh case map from exact coordinate-defined sets with:

```powershell
python seed_coordinate_sets.py --case cases/sept-iles-gaspe
```

The script reads `coordinate_sets.toml` from the case directory unless
`--coordinate-sets` points to another file. If the case already has files in
`map/`, it asks before deleting them and rebuilding the map from only the
coordinate-defined sets. Use `--yes` for non-interactive runs. Set IDs are
assigned in the same order as the TOML tables and can be referenced from
`map.toml` speed limits.

Example `coordinate_sets.toml`:

```toml
[[set]]
name = "dynamic_shipping_zone_a"
points = [
  { lat = "49 41 N", lon = "065 00 W" },
  { lat = "49 20 N", lon = "065 00 W" },
  { lat = "49 11 N", lon = "064 00 W" },
  { lat = "49 22 N", lon = "064 00 W" },
]
```

Each run writes to `results/runs/<timestamp>_<name>/` with input snapshots,
plots, solution pickles, `summary.csv`, `summary.json`, `manifest.json`, and
`console.log`.

`fit_range_report.csv` lists the non-port minimum and maximum, fit bounds,
and comparison status for each optimizer's reported solution. It includes
ground speed for the wind fit, through-water speed for the calm-water fit,
and advance speed, resistance per propeller, and total shaft power for the
propulsion fit. The report uses finite samples in intervals with a sailing
fraction above 1%, excludes zero-duration segments, and applies the fit
warnings' absolute tolerance of `1e-6` in each quantity's units.

The optimizer rows use the solver values. FiPSPo-TI and FiPSPo-Seq-TI use the
selected iteration. SPaCS and Greedy use their evaluated values and the same case's
1D wind fit as a speed reference. A failed solve without solution values
has status `no_solution`. A resumed result from before this report was
available has status `not_recorded`.

Use `relaxation_slack/summary.csv` to find the worst signed slack in native
units and the worst relative slack for each relaxed equality. Each worst sample
is selected independently by magnitude and includes its solve and location.
The files under `relaxation_slack/samples/` contain the solved value, the bound
from the actual optimization constraint, and `slack = value - bound`. Relative
slack divides the signed slack by the magnitude of the bound. For ground and
through-water leg distances, the numerator and bound sum both legs of the
timestep, and the summary counts that ratio once. Both leg rows show the same
timestep ratio alongside their individual absolute slacks. A zero bound or an
incomplete pair leaves the relative result blank. Relative slack is a ratio in
the CSVs (`0.01` means 1%) and a percentage in the log.

Zero slack indicates equality, a positive value indicates a loose bound,
and a negative value indicates a residual on the infeasible side. Timestep,
leg, generator, and dispatch slot indices are zero-based within the solve. The
report includes only intervals with a positive sailing fraction, using the
parent timestep for each generator dispatch slot. Wind entries cover the selected branch of each
conditional bound. Ground-leg distance slack is reported for JoPSPo-C, where
the leg distances determine speed. Scenario batches also write
`relaxation_slack/summary.csv` in the batch folder with the worst samples across
the scenario runs for each constraint.

Comparison plots are under `plots/optimizer_vs_evaluated_variables/`. The
`reconstruction.*` and `approximation.*` metrics in `debug.log` describe
reconstructed quantities and fit errors.

The path-aligned 2D wind fit defaults to a `0.001 MN` lower bound on the
coefficient of normalized linear ground speed. Rebuild older path-aligned
wind caches with `new_weather = true` before reusing them.

To create another test case, copy an existing named case folder, edit the TOMLs,
and run the new folder with `--case`.

Speed limits in `map.toml` are applied conservatively to whole itinerary
intervals. A `from`/`until` window activates every timestep interval it overlaps;
boundary-only spatial contact with a speed-limited path segment is ignored using
a `1e-5 km` tolerance.
