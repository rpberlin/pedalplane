# Pedalplane

Windows users: start with [the Windows setup guide](docs/WINDOWS_SETUP.md).

Exploratory Python tools for a pedal-powered aircraft: airfoil analysis, wing
geometry, propeller performance, and a Blender rider model.

## Current analysis

Wing section analysis and QPROP parameter fitting now use **FlexFoil 1.1.4**.
The original **XFOIL 6.99** runner remains for historical comparisons. Propeller
performance still uses **QPROP 1.22**, with a local executable path in
`src/propeller_layout.py`. FlexFoil reads the repository's `airfoils/` directory,
uses 160-node repaneling, and does not write to its global database.

Use Python 3.10 or later:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

`src/human_stl_maker_blender.py` runs inside Blender with its `bpy` module.

## Main scripts

- `src/simple_wing.py`: single-point DAE11 lift, profile drag, and power estimate.
- `src/flexfoil_wrapper.py`: CL/CD/CM calculation, polar sweeps, and direct QPROP fitting.
- `src/fit_qprop_airfoil.py`: command-line fit generation with saved diagnostics.
- `src/xfoil_wrapper.py`: legacy XFOIL execution and comparison utilities; its old
  fitting entry point forwards to FlexFoil.
- `src/wing_layout.py`: wing sections, geometry plots, and thickness exploration.
- `src/propeller_layout.py`: propeller geometry, QPROP execution and output parsing.
- `src/propeller_optimizer.py`: fixed-power RPM solve and mixed chord/twist/DAE search.
- `src/optimize_propeller.py`: command-line optimizer and saved results.
- `src/simple_prop.py`: experimental propeller workflow; currently calls missing
  power-to-RPM and optimization methods.
- `src/qprop_wrapper.py`: separate QPROP propeller-file writer.
- `src/human_stl_maker_blender.py`: seated rider mesh generation.

`airfoils/` contains coordinate files and historical polar data.
`carbonTubeStiffness.xlsx` and the PDFs are supporting engineering material.

## Washout redesign and stall screening

```sh
MPLBACKEND=Agg python3 src/wing_stall.py
python3 -m unittest discover -s tests -p test_wing_stall.py -v
```

The script saves a separate wing in `results/wing_design/20m_3deg_washout`,
replacing the existing uneven twist with `root_twist - 3 * halfspan_fraction`.
Existing chords, airfoil names, section locations and metre-valued offsets are
preserved. Cruise speed is solved again at 250 W wing drag power, retaining the
baseline aircraft incidence. Cruise is verified with 64 and 96 lifting-line
modes. This is a geometric redesign with an aerodynamic comparison, not a new
maximum-lift optimization.

The stall screen interpolates the same airfoil/Reynolds polar law used by the
wing solver and measures effective-angle headroom to its supported lift peak.
A peak requires converged coverage and an observed post-peak drop; a truncated
rising polar is not treated as an established stall limit. During approach,
aircraft incidence increases while speed is reduced to hold the revised cruise
lift constant. The 250 W constraint applies to cruise, not to this stall scan.
It stops at the first polar-peak crossing; no progressive post-stall flow or
aileron effectiveness is predicted. Near-onset refinement warnings are retained.

A preferable future optimization constraint is root-first onset with outboard
reserve: when the inner 40% reaches its local peak, retain a specified effective
angle margin over 70–95% half-span (initial target 2 degrees). This target must
be validated over Reynolds number, loading, surface condition and elastic twist.
The current script evaluates margins; it does not enforce this target in the
wing optimizer. Nine-profile resultant-stack plots are refreshed using the new
cruise loads, but remain geometric previews requiring another aerodynamic solve
if their restacking translations are adopted.

## Wing structural screening

```sh
MPLBACKEND=Agg python3 src/wing_structure.py
python3 -m unittest discover -s tests -p test_wing_structure.py -v
```

The structural solver reads the saved 20 m wing and cruise spanwise loads from
`results/wing_optimizer/span20m_250W_7profiles_30min`. It models each half-wing
as a center-supported segmented Euler–Bernoulli cantilever, with isotropic
E = 52 GPa, density = 1,500 kg/m³, assumed Poisson ratio = 0.30 and G = 20 GPa.
It includes vertical lift, tube self-weight, discrete solid-rib self-weight,
quarter-chord pitching moment translated to C/5, and rib-weight pitching moment.
Dragwise bending is reported separately. This is a one-way calculation with
fixed aerodynamic loads, not a coupled aeroelastic equilibrium.

The 6 m center 40/36 tube, two 6 m intermediate 30/27 tubes, and two 1 m outer
15/14 tubes overlap by four diameters of the inserted tube. Both physical tubes
contribute mass in overlaps; only the larger outside tube contributes stiffness.
Joints transmit load perfectly. Tubes end at ±9.82 m; the remaining 180 mm of
each tip is an ideal rigid load collector with unknown additional flex and mass.
No bracing or covering stiffness is included.

For the washout wing, pass its `wing.json` and `spanwise.csv` with `--wing`
and `--loads`. Optional `--spine-alignment resultant-camber` evaluates the
geometric moment-free stacking preview using the same fixed cruise loads.
It cancels section aerodynamic torque where a camber/resultant intersection
exists and retains rib-weight torque. Nonintersecting tip cells use an explicit
C/5-camber fallback; their uncertain torque makes small residual twist sensitive
to tip treatment and resolution. Aligned fit data is included in `ribs.csv`.
Neither alignment reduces spanwise bending in this uncoupled straight-beam model.

`python3 src/plot_wing_spine.py` saves the larger-tube geometric preview in
`results/wing_structure/50mm_forward_wall_stack`: 50/46.5 mm center tube,
38/34.5 mm intermediates and unchanged 15/14 mm outer tubes. It puts the tube
center aft on the camber line until the cruise resultant/camber intersection
lies exactly on the forward circular wall. On a curved camber line this is the
upstream camber/wall crossing, not necessarily the circle's minimum-x point.
The nine-panel plot uses the seven design stations plus 9 and 9.75 m to include
the short outer tubes; all panels use equal physical axis scales. Force arrows
show direction at a common display length, not relative force magnitude.
`profiles.csv` records center positions, exact wall-distance errors, clearances
and nonzero moments about the aft-shifted spine. `tube_settings.json` preserves
the new dimensions for subsequent structural calculations. The tip remains an
explicit no-intersection/no-tube case. This preview does not demonstrate
torsional or aircraft stability and does not modify the source aerodynamic wing.

For the corrected rear-wall placement (resultant aft of the spine center):

```sh
MPLBACKEND=Agg python3 src/plot_wing_spine.py --wall rear \
  --output results/wing_structure/50mm_rear_wall_cruise
MPLBACKEND=Agg python3 src/wing_structure.py \
  --wing results/wing_design/20m_3deg_washout/wing.json \
  --loads results/wing_design/20m_3deg_washout/spanwise.csv \
  --settings results/wing_structure/50mm_rear_wall_cruise/tube_settings.json \
  --spine-alignment resultant-rear-wall \
  --output results/wing_structure/50mm_rear_wall_cruise
```

The structural solver uses the same rear-wall/camber geometry at every beam
cell and rib, retains self-weight and ideal joint assumptions, and calculates
the nonzero nose-down cruise torque about the spine. This is a fixed-load,
uncoupled calculation. Nose-down trim torque is not proof of restoring stability.

Add symmetric wire bracing with `--wire-attach 5 --wire-drop 1.5
--wire-diameter-mm 2` to the structural command and choose a separate output
directory. There is one wire per side, initially just taut with zero pretension,
with a rigid lower anchor on the midplane. A solid steel section is assumed
(E = 200 GPa, density = 7,850 kg/m³); actual stranded cable requires its metallic
area and effective modulus. Hooke's law and the cable's displaced length and
direction are solved together with the linear beam's attachment compliance.
The resulting downward force is applied as a point load with zero torsion.
Half of the wire self-weight is assigned to each endpoint. Spanwise compression
is reported, but beam axial shortening, beam-column effects, buckling, sag,
pretension, connection flexibility and wire/termination strength are not modeled.
`wire_deflection.png` compares braced and unbraced displacement, and
`weight_breakdown.csv` itemizes tubes, solid ribs and the two wires. End fittings
and lower-anchor structure remain outside the mass budget.

For two wire stations per side, add `--wire-diameter-mm 2.5
--second-wire-attach 6 --second-wire-diameter-mm 1.5` to the 5 m wire case.
All wires use the same lower-anchor drop. Their forces are solved simultaneously
through the full beam compliance matrix, including mutual unloading and slack
wires. The figure expands to 3×2: the original four panels plus EI versus span
and a deflection view with equal horizontal and vertical scales. The ideal rigid
tip extension is marked separately rather than assigned a finite physical EI;
`stiffness.csv` records the same distinction.

## Wing spine buckling screen

```sh
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python3 src/wing_buckling.py
python3 -m unittest discover -s tests -p test_wing_buckling.py -v
```

Defaults read the latest 5 m / 7.5 m wire case and save `buckling.json`, axial
compression, mode CSVs and a plot under its `buckling/` subdirectory. Override
`--structure`, `--output` or `--elements-per-m` for another saved case.
Hermite Euler–Bernoulli elements retain the stepped tube EI, largest-OD-only
overlap stiffness, fixed centerline and free outer tube end. Each wire's
spanwise force compresses the tube inboard of its attachment. Ribs are not
assumed to supply restraint to ground or an unspecified covering structure.

The eigenproblem is `(K_beam + K_wire_material) v = lambda
(G_beam - K_wire_geometric) v`: compression and wire prestress scale together,
with cable geometry and axial tangent material stiffness frozen at cruise.
Vertical cable support includes axial-extension and tension-induced geometric
stiffness. Fore-aft support includes the taut wire's tension/length stiffness,
even though the wire lies in the span/vertical plane. A no-wire-restraint case
is retained as a conservative comparison. A multiplier below one flags cruise
demand above the modeled threshold; it is not an allowable load or safety factor.

The current 5 m / 7.5 m design fails the fore-aft global buckling screen, so
the earlier linear deflection alone cannot establish a stable cruise shape.
This calculation excludes finite prebending, joint flexibility, imperfections,
local tube-wall buckling, composite compression allowables and skin stiffness.
Ideal pin-ended bay formulas are supplementary comparisons, not proof of actual
wire restraint. Euler benchmarks cover fixed-free, pinned-pinned and fixed-fixed
columns, load scaling and added spring restraint; the case also receives a
doubled-mesh check.

`OPENBLAS_NUM_THREADS=1 python3 src/compare_wing_tubes.py` compares the current
50/38 mm backbone with a 40 mm intermediate, a 60 mm center, both changes and
a 60/50 mm alternative. Each case independently solves wire forces, self-weight,
rear-wall spine placement and updated overlaps before the buckling calculation.
Results and doubled-mesh checks are saved under
`results/wing_structure/tube_size_comparison`. Exceeding multiplier one only
clears the idealized linear threshold; it does not establish a design allowance.

## Two-spine drag truss

```sh
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python3 src/wing_drag_truss.py
python3 -m unittest discover -s tests -p test_wing_drag_truss.py -v
```

This separate chord-plane frame screen uses the existing 50/38 mm main spine,
shifted forward by 0.1 chord from its rear-wall/camber stacking rule, and a
20/19 mm rear spine near 0.7 chord. Main-spine position is defined locally on
camber and profiles translate to keep the main spine straight. The rear spine
follows the resulting planform with ideal bonded joints. Both spine roots are
fixed to a rigid center frame. Carbon ribs are finite axial ties with 52 GPa
assumed modulus and 1 mm sheet times minimum profile depth between the spines;
no rib bending restraint is credited.

Default internal wires are 1 mm solid steel, initially taut with zero
pretension; `--diagonal-mm 1.5` changes this trial assumption. The script compares
no diagonals, one alternating diagonal per 1 m bay and crossed diagonals in each
bay. It solves unilateral tension-only equilibrium for cruise drag, reversed
drag and compression alone, then uses the active-wire tangent stiffness and
the axial force in every beam/bar for an ideal global buckling screen. The
existing vertical lift-wire compression and prestress are retained; added mass
does not yet feed a 3D flight-load redistribution. Internal bracing ends at 9 m,
with no unfinished tip-cap restraint credited.

Results are in `results/wing_structure/two_spine_drag_truss`. They include wire
active sets, diagonal tension, compression in both spines, camber fit, mass and
doubled-mesh checks. Slack-wire changes make tangent buckling multipliers
load-state dependent; they are not structural safety factors. A crude pin-ended
flat-strip rib check flags the unreinforced sheet's possible out-of-plane
buckling, without credit for printed edge stiffeners. This is not a full 3D
vertical bending/torsion, bond qualification, root attachment or aeroelastic
calculation; previous single-spine deflections cannot be carried across.

## Sandwich rib sensitivity

`python3 src/assess_sandwich_ribs.py` assesses a supplied 5 mm total thickness
and 2.14 kg/m² sandwich against the existing 1.5 mm diagonal-wire rib loads.
Results are under `two_spine_drag_truss_1p5mm/sandwich_assessment`. The nominal
illustration assumes two 0.5 mm carbon faces (52 GPa) and a 4 mm core; these
are not known product specifications. They match the supplied areal mass if
carbon density is 1,500 kg/m³ and core density is 160 kg/m³, ignoring glue mass.
Face separation gives 61 times the 1 mm solid sheet's out-of-plane bending
rigidity. A conservative core-only shear stiffness is used in the approximate
strip capacity `1/P = 1/P_Euler + 1/(G_core * width * core_thickness)`.

The existing rib compression is frozen for this sensitivity assessment, not
recomputed in a 3D model. Nominal total carbon face thickness and assumed axial
stiffness match the previous rib ties. Mass uses unchanged gross rib outlines,
including no cutouts. Face wrinkling, core crushing/shear strength, delamination,
inserts, bond strength and loads at cut edges remain unchecked. Total thickness
and areal density alone cannot establish the panel's actual structural capacity.

## Wing component mass stackup

`python3 src/wing_weight_stackup.py` saves component CSVs, both alternating rib
phases and assumptions in `results/wing_structure/hybrid_rib_weight_stackup`.
The selected phase uses sandwich ribs at ±1, ±3, ±5, ±7 and ±9 m, reinforcing the
governing ±1 m stations; the center and even-metre ribs remain 1 mm sheet.
The result is a subtotal of specified components for either internal diagonal
layout, not a finished-wing mass. Printed shoulders, outlines, couplers,
adhesive, wire terminations/adjusters, root/lower-anchor structure, covering and
tip/control structures remain unweighed and are listed separately, without
invented zero-mass allowances. Rib weights use full outlines without holes.

One solid rib blank is placed at every integer metre from −10 through +10 m
(21 ribs, center counted once), using measured sheet areal density 1.48333 kg/m².
Chord, twist and airfoil ordinates interpolate between the saved design sections.
Rib mass includes the full outline without tube holes or other cutouts. Sleeves,
adhesive, adapters, covering, mounts and tip structure are excluded.

For this straight-backbone screening case, the tube axis is the C/5 chord-line
point and prior section offsets are removed; the original aerodynamic loads
are retained as an approximation. The fit check reports the largest circle
at this point, and separately the circle achievable by vertically repositioning
the profile while keeping the tube at 20% chord. No section enlargement is
applied automatically. Sleeve clearances are not yet included.

Outputs in `results/wing_structure/20m_tube_backbone` include settings/results
JSON, itemized tube and rib CSVs, design-profile fit checks, internal loads,
deflections and plots. Use `--wing`, `--loads`, `--output`, `--cells-per-m` or
`--settings overrides.json` to select another case. Settings overrides use SI
fields defined in `Settings` in `src/wing_structure.py`; shorter spans require
explicitly shortening the tube lengths.

The default unbraced case produces very large slopes and twist, outside the
linear model's validity. Its displacement numbers diagnose insufficient
stiffness and must not be interpreted as a physical deformed shape. There are
no composite strength allowables, local buckling or joint failure calculations.

For a nine-station cruise-resultant stack, run:

```sh
MPLBACKEND=Agg python3 src/stack_wing_resultants.py
```

This samples the existing seven-profile wing at nine uniformly spaced half-span
stations, retaining chord and twist. It intersects the camber line with the
equivalent aerodynamic resultant line computed from saved lift, total drag and
quarter-chord moment, then translates each intersection onto a common spine
axis. Cruise aircraft incidence is included in the plotted rotation. This
replaces prior offsets for the plot and does not change the optimized wing file.
CSV output records translations, moment residuals and tube clearances. The tip
has no intersection under the zero-circulation endpoint approximation; its
dashed outline uses an explicitly labeled C/5 camber plotting fallback. Loads
must be recomputed after restacking for a consistent aerodynamic design.

## Solver comparison checkpoint

From the repository root:

```sh
MPLBACKEND=Agg python3 src/compare_wing_solvers.py
```

This runs independent cold-start DAE11 analyses at Re=100,000, Mach=0, Ncrit=9,
200 iterations, and angles from -6 to +12 degrees in 1-degree steps. It compares
XFOIL with FlexFoil using identical original nodes and FlexFoil's default
160-node repaneling. Running it overwrites the baseline comparison outputs in
`results/wing_solver_comparison/`; review changes before committing new results.

That directory contains coefficients, convergence flags, discrepancy statistics,
a plot, settings, detailed findings, and supplementary 800-iteration checks.
Unconverged FlexFoil iterates are retained in the CSV but excluded from plots and
comparison statistics. The supplementary checks are saved observations and are
not regenerated by the main comparison command.

Most mutually converged identical-node results agree near XFOIL's printed
precision. Differences at -4, -1, and 0 degrees and several convergence failures
remain unresolved; see `results/wing_solver_comparison/findings.txt`.

## FlexFoil QPROP fitting

```sh
MPLBACKEND=Agg python3 src/fit_qprop_airfoil.py dae21.dat --re 1000000 \
  --output results/my_fit
```

The command writes `polar.csv`, `fit.json`, and, when a candidate exists,
`fit.png`. It exits with status 1 when the fit is rejected and retains the data
and rejection reason. Inspect the report before using the parameters.

Defaults: independent solves every 0.5 degrees over -1 to 8 degrees, lift
regression over 0 to 6 degrees, Mach=0, Ncrit=9, 200 iterations, and Reynolds
numbers 0.5, 1, and 2 times the reference. These windows are explicit assumptions,
not automatic detection of attached flow or stall. Customize with `--fit-range`,
`--lift-range`, and `--re-factors`.

The fitter regresses CL against angle in radians and directly fits QPROP's model:

```text
CD = (CD0 + CD2 * (CL - CLCD0)^2) * (Re / Re_ref)^Re_exp
CD2 = Cd2u above CLCD0, otherwise Cd2l
```

CD0, CLCD0, both curvatures, and the Reynolds exponent are fitted jointly.
Reynolds effects use interpolation at matching CL inside the shared measured
range; no extrapolation is used to construct Reynolds comparisons. CM is kept
in the polar and plotted, but QPROP does not consume moment coefficients.
CL limits are conservative sampled fit-window limits, not detected stall values.
The plotted equations are the exported pre-stall model; QPROP adds its own stall
and compressibility treatment during a propeller calculation.

Only successful, converged, finite samples with positive CD enter fits. The
fitter checks point counts, monotonic CL, common CL coverage, support on both
sides of the drag minimum, angular gaps, and parameter-bound hits. Quality limits
are CL RMSE <=0.03 in the lift interval, maximum CL error <=0.1 across the
reference drag interval and each Reynolds lift interval, and relative CD RMSE
<=10%. These are screening thresholds, not experimental validation. Missing
angles and actual fit coverage are recorded in diagnostics.

`--allow-poor-fit` permits quality-warning candidates for explicit diagnostic
review (status `review_required`); it does not bypass missing-data or
non-monotonic-polar errors. The Python API defaults to rejecting poor fits with
`QpropFitError`; `return_details=True` returns parameters, diagnostics, and polar
data for accepted fits. The error carries available polar data and diagnostics.

Saved migration checks in `results/flexfoil_qprop_fit/` include an accepted
DAE21 fit at Re=1,000,000 and rejected DAE11/DAE21 cases at Re=100,000. The
low-Re reports used a wider diagnostic sweep (-2 to 10 degrees) and narrower
Reynolds factors (0.8, 1, 1.2). Their metadata records those settings. The accepted
fit has approximately 0.006 CL RMSE and 5.2% relative CD RMSE. The saved QPROP run
is a file-format/execution check, not propeller performance validation at matched
Reynolds numbers.

## Remaining limitations

Wing geometry now loads the local airfoil database, scales section chords
correctly, and calculates aspect ratio as span squared divided by area. The new
wing comparison uses coupled spanwise aerodynamics; `simple_wing.py` remains a
separate 2D reference calculation. The simple wing calculation uses 2D coefficients without
induced drag; it now raises an error on solver failure rather than substituting
zero. `simple_prop.py` still requires its missing optimization methods, and its
current Re=100,000 setup may be rejected by the fit-quality checks. Use the fit
command to inspect an airfoil and operating range before constructing a propeller.

## Fixed-power propeller optimization

```sh
MPLBACKEND=Agg python3 src/optimize_propeller.py \
  --diameter 3 --hub-diameter 1 --power 250 --speed 8 \
  --profiles 3 --blades 2 --chord-bounds 0.15 0.5 \
  --rpm-bounds 100 800 --evaluations 120 \
  --library results/propeller_optimizer/dae_library.json \
  --output results/propeller_optimizer/example
```

Dimensions are metres, power is mechanical shaft watts, speed is axial m/s,
angles are degrees, and RPM bounds are rev/min. Speed zero means static thrust.
Diameter, hub diameter, blade count, and profile count remain fixed during a run.
Profiles are uniformly spaced from the hub to 99.9% of physical tip radius;
QPROP cannot accept exactly zero radius or the exact tip. A zero-diameter hub
therefore starts at 0.1% of tip radius. Chord, twist, and DAE airfoil name are
independent design variables at each profile. QPROP interpolates the station
geometry and aerodynamic coefficients between profiles.

The library is built with FlexFoil when the supplied library path does not
exist, and reused explicitly afterward. The initial build evaluates all five
DAE airfoils over multiple Reynolds numbers and can take several minutes.
Failed points and rejected models are saved. Only quality-approved models enter
the search; a DAE airfoil with no accepted fit is listed as unavailable. Library
loads verify the solver version and airfoil coordinate hashes. Delete or choose
a new library path to rebuild after changing fit settings. `--library-re` sets
the Reynolds grid on a new build (at least three positive values).

For each candidate, the optimizer scans RPM for positive-power brackets and
solves shaft torque times angular speed = requested power. It selects a
positive-thrust root with increasing power versus RPM and checks the final power
error (default 0.2%). This is a fixed-power operating equilibrium, not a model
of a rider's torque/RPM characteristics. The log-spaced scan is finite and can
miss narrow or disconnected solution branches.

The search uses multiple seeds followed by bounded coordinate/pattern search,
trying chord, twist, and each available DAE name at every station. The run is
repeatable for a fixed library, seed, and settings. `--evaluations` bounds design
attempts, not QPROP calls: each design may require several RPM solves and
Reynolds-fit updates. This is a local mixed-variable optimization and does not
guarantee a global maximum. Increase the budget and compare different seeds.

Final radial points must lie within both surrounding section fits' approved
Re/CL envelopes. Reynolds-fit selection is iterated using QPROP's radial Re;
cycling or unsupported points reject the candidate. A Mach limit (default 0.3)
prevents the search from exploiting high-speed extrapolation. QPROP convergence
warnings, failed RPM solves, and polar extrapolation reject candidates and are
recorded in the history. Interpolated chord/twist overshoot beyond the specified
bounds is rejected too. No feasible design is a reported failure, not a zero
thrust result. Broader polar coverage or different geometry may be needed.

Outputs: `optimization.json` (settings, initial/best designs, power error,
termination reason, unavailable airfoils, and trial history), `best.prop`,
`profiles.csv`, and `radial.csv`. The JSON history is also saved if no feasible
seed is found. Check termination and fit coverage before interpreting the result.
This aerodynamic optimizer does not impose structural, manufacturing, blade
clearance, or smoothness constraints beyond its chord and twist bounds.

Validation runs saved with the optimizer:

| Case | Profiles | Airspeed | Seed-best thrust | Search-best thrust | Shaft RPM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `example/` | 3 | 8 m/s | 27.83 N | 28.20 N | 112.82 |
| `static_example/` | 4 | 0 m/s | 82.31 N | 86.87 N | 179.50 |

Both use a 3 m diameter, 1 m hub, 2 blades, 250 W shaft power, 0.15–0.5 m chord
bounds, and 100–800 RPM bounds. The moving-air run used 120 design evaluations;
the static run used 60. Both ended at the evaluation budget. `verification.json`
records an independent QPROP replay of each saved propeller at its reported
RPM; each met the 0.2% power tolerance without a convergence warning. These are
numerical demonstrations, not validated aircraft designs. `optimization.png`
shows search history and initial/best chord and twist distributions.

## Wing loading and planform comparison

```sh
MPLBACKEND=Agg python3 src/compare_wings.py
MPLBACKEND=Agg python3 src/compare_wings.py --alpha 5 \
  --output results/wing_comparison/alpha5
```

This compares the original 9 m × 1.5 m rectangular DAE11 wing with the 17 m
DAE11-to-DAE51 wing. The latter retains its original chord fractions, 6°–1°
twist, and offsets: `(0,0), (0,0), (0,0), (-0.05,0.05), (-0.1,0.05)` in metres.
Offsets position the local C/5 point in `(x,z)`, with positive x aft and positive
z upward. Chord scaling and rotation occur around C/5 before applying offsets.
Planforms show nominal chords without twist foreshortening; z offsets are not
visible in top view. The C/5 stacking line bends with the retained offsets.

Default conditions are 10 m/s, 10° aircraft incidence, density 1.22 kg/m³, and
viscosity 1.81e-5 Pa·s. Stored twist adds to aircraft incidence: the tapered wing's
root geometric incidence is therefore 16° in that case, not 10°. The 5° case
has a root geometric incidence of 11°. These compare the existing designs at
equal speed/incidence, not equal lift or equal root incidence.

`wing_aerodynamics.py` solves a symmetric Fourier lifting-line system using
FlexFoil CL(alpha, Re) values. It retains tabulated CD and CM without fitting a
QPROP model. Section polars are interpolated in angle and log(Re), then blended
between adjacent profile definitions. Blending coefficients approximates an
intermediate section; it is not a new FlexFoil solve of interpolated geometry.
Failed samples remain missing. Final solutions cannot extrapolate alpha/Re or
bridge angular gaps exceeding 2°. Trial Newton iterates can use linear
continuation, but accepted solutions must pass strict polar coverage checks.

Downwash couples circulation across the whole span. The planar reference uses
Prandtl's Fourier kernel. Small sweep and vertical offsets are included through
the difference between offset and baseline 3D horseshoe-vortex influence
matrices. This is a small-offset approximation, not a general swept-wing VLM or
post-stall flow solver. Offset slopes over 0.15 are rejected. The correction
uses a finite core of 5% of minimum chord, excludes self-bound vortex segments,
and leaves the analytical planar kernel unchanged. Changing the core fraction
from 2.5% to 10% changed total lift by approximately 0.02% and induced drag by
0.13% in the saved 10° sensitivity check. Nonplanar induced drag is integrated
from lift times induced angle; its planar Fourier component is recorded
separately rather than claimed as an independent nonplanar drag validation.

Outputs include spanwise lift, profile drag, induced drag, circulation, effective
angle, Reynolds number, and local quarter-chord moment; total forces; planforms;
and grid convergence at 12, 24, 40, and 64 modes. Moments are local section
moments and do not include whole-aircraft trim or all offset force moment arms.
The wing reference areas are 13.5 and 15.385 m², and aspect ratios 6 and 18.785.

At 5° aircraft incidence, both final solutions stay on positive-slope polar
branches. Predicted lift is approximately 728.5 and 1279.0 N, with induced drag
35.73 and 30.94 N respectively. Increasing from 40 to 64 modes changes total
lift by less than 0.02% and induced drag by less than 0.06%; doubling force
quadrature from 400 to 800 points changes the offset wing's induced drag by less
than 0.005%. At 10°, part of the tapered wing is on a negative-slope polar branch:
its steady solution is saved and plotted as provisional, not validated stall
behavior. Off-grid section CL residuals and warnings are included in each report.

Numerical tests cover an analytical elliptic wing (including e=1 and induced
drag), rectangular-wing grid convergence, area/chord/C/5 geometry, unsupported
polar coverage, and offset translation invariance. The underlying induced-drag
reference is [NASA's lifting-line description](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/induced-drag-coefficient/).
The numerical checks are not experimental aerodynamic validation.

## Maximum-lift wing optimization at fixed drag power

```sh
MPLBACKEND=Agg python3 src/optimize_wing.py --power 250 --evaluations 100
```

Defaults use the 17 m main wing, keeping its section span fractions and original
C/5 `(x,z)` offsets fixed. The search changes every chord and DAE airfoil name,
non-root twists, and aircraft cruise incidence. Root twist stays at the input
value (6° for the main wing), fixing the otherwise redundant reference between
all-section twist and aircraft incidence. Local geometric incidence equals the
output aircraft incidence plus each section's stored twist.

Default bounds are chord 0.5–1.5 m, twist -5° to 12°, aircraft incidence -2° to
8°, and speed 5–15 m/s. Span stays fixed unless `--span` is supplied before the
search. `--base rectangular` selects the 9 m wing. `--profiles N` optionally
resamples the template onto uniform half-span locations, interpolating chords,
twists and offsets and selecting the nearest template airfoil as a seed. Without
that option, original section positions and offsets are retained exactly.

Each design solves the speed-dependent equation

```text
(profile drag(V) + induced drag(V)) * V = specified aerodynamic power
```

Reynolds numbers, section coefficients, circulation, and downwash are recalculated
at each speed. Failed samples cannot be bridged by the root solver. The highest-
lift positive-slope root found in the bounded speed scan is used. All DAE11,
DAE21, DAE31, DAE41, and DAE51 choices are tried in a budgeted mixed coordinate
search. This is a local search, not a guaranteed global optimum; try more
iterations/seeds and inspect whether chord or incidence limits are active.

Only supported polars and positive-slope section lift branches enter the search.
Coarse search calculations use 24 modes; the top candidates repeat the speed
solve at 64 modes, with stricter off-grid section residual checks. The best
candidate is replayed independently at 64 modes and checked at 96 modes / 800
quadrature points. The export requires power balance within 0.2% on replay,
within 1% at the refined resolution, and lift agreement within 1% between final
resolutions. A search/final lift discrepancy over 2% rejects a finalist.

The optimizer uses a wider FlexFoil table than the wing comparison (Re=150,000
to 1,700,000). `build_polar_library` reuses compatible measured rows and only
computes missing Reynolds tables when expanding a cache. Geometry hashes,
solver version, and polar settings are checked before reuse.

Results go to `results/wing_optimizer/main_250W/` by default:

- `wing.json`: reusable C/5 wing definition, original offsets, and cruise speed,
  aircraft incidence, atmosphere, lift, and aerodynamic power.
- `optimization.json`: settings, seed-best and verified-best designs, trials,
  termination reason, polar provenance, and verification checks.
- `profiles.csv`, `spanwise.csv`, and `optimization.png`/`.svg`.
- `search_history.json`: progress snapshots while a run is in progress.

`wing_from_definition(json.load(...))` reconstructs the exported geometry.
The 250 W is **wing aerodynamic drag power**, not shaft or rider power. The model
omits fuselage/tail drag, propulsive losses, structural mass, deformation, trim,
control authority, and stability. The reported cruise point is the modeled
wing-only operating condition; predicted lift is not payload capacity.

The saved 100-design main-wing run found a verified 1001.92 N lift at
11.341 m/s (40.83 km/h), aircraft incidence 0°, and 250.000 W wing drag power.
Profile drag is 7.47 N and induced drag 14.58 N. The seed-best candidate was
964.15 N. The final 96-mode replay gives 1001.89 N and 249.914 W: lift changes
by 0.0038%, and power remains within 0.035% of the target. All offsets are
unchanged. The run exhausted its evaluation budget, and the 0.5 m tip-chord
lower bound is active, so this is not a claim of an unconstrained maximum.

To continue searching from a saved design:

```sh
MPLBACKEND=Agg python3 src/optimize_wing.py \
  --wing-definition results/wing_optimizer/main_250W/wing.json \
  --power 250 --evaluations 200 --output results/wing_optimizer/continued
```

Timed continuation with additional profiles:

```sh
MPLBACKEND=Agg python3 src/optimize_wing.py \
  --wing-definition results/wing_optimizer/main_250W/wing.json \
  --add-profiles 0.15 0.45 --duration-minutes 30 --power 250 --seed 7 \
  --output results/wing_optimizer/main_250W_7profiles_30min
```

`--add-profiles` inserts new half-span fractions without moving or changing any
existing section or offset. Chord, twist and offsets are interpolated to seed
new stations; airfoil names use the nearest original profile. Unlike
`--profiles`, this does not resample the original definition. The example creates
seven stations at fractions 0, 0.15, 0.3, 0.45, 0.6, 0.8, and 1.

`--duration-minutes` sets a monotonic wall-clock search budget. Fine-grid
verification/export follows afterward, so total process time is slightly longer.
Without an explicit `--evaluations`, timed runs use a high evaluation ceiling.
When local step tolerance is reached early, the search starts perturbed local
searches around the globally best candidate while retaining that global best.
The deadline prevents new candidate solves from starting; a solve already in
progress can finish. `run_status.json`, `search_history.json`, and
`best_search_checkpoint.json` are refreshed at seed/round/restart checkpoints.
Checkpoint candidates are search-resolution results, not final verified exports.


### Current wing covering selection

Use ORALIGHT opaque at **48 g/m²**, including its factory adhesive, until a colour
is selected. The shared 3D wing frame solver loads `data/materials/wing_covering.json`
and includes gravity and pitching moment from covering on both airfoil contour
surfaces. A wing definition can override this with its `covering` object. No skin
stiffness, shrink tension, overlap/patch allowance or additional attachment mass
is included. The prior upper-guy optimization remains a historical 50 g/m² study;
its results have not been relabelled as a new structural solve. For its 30.0779 m²
surface, this selection gives 1.4437 kg of covering and 11.5924 kg total modeled
wing mass, a mass-only update with the same geometry and rigging.
