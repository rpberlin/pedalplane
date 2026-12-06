# Windows setup: FlexFoil → QPROP → optimizer

Use native Windows x64 with **CPython 3.11 x64**. FlexFoil 1.1.4 has a prebuilt
wheel for that combination. Windows ARM and other Python versions need separate
compatibility checks. No Fortran or Rust compiler is needed for this route.
These instructions are prepared from the current CLI; native Windows execution
has not yet been verified by this project.

Clone https://github.com/rpberlin/pedalplane into a short local directory such as
`C:\aero\pedalplane`, outside OneDrive, and open PowerShell there. GitHub access
may be required if the repository is private.

## Python environment

```powershell
py -0p
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: flexfoil==1.1.4
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import sys,struct,importlib.metadata as m; import flexfoil,numpy,scipy,pandas,matplotlib,pint; print(sys.executable); print(struct.calcsize('P')*8); print(m.version('flexfoil'))"
$env:MPLBACKEND = "Agg"
```

Expect 64 bits and FlexFoil 1.1.4. Use this environment's Python explicitly;
activation and execution-policy changes are unnecessary. If FlexFoil attempts a
source build, check interpreter version/architecture instead of installing Rust
or silently upgrading the solver.

## QPROP

Download the official Windows QPROP 1.22 archive from
https://web.mit.edu/drela/Public/web/qprop/ (contains `qprop.exe` and `qmil.exe`).

```powershell
New-Item -ItemType Directory -Force tools\qprop | Out-Null
Invoke-WebRequest -Uri "https://web.mit.edu/drela/Public/web/qprop/qprop1.22.zip" -OutFile tools\qprop1.22.zip
Expand-Archive -Path tools\qprop1.22.zip -DestinationPath tools\qprop -Force
Get-ChildItem tools\qprop -Recurse -Filter qprop.exe
```

Set the **actual discovered absolute path**, adjusting this example:

```powershell
$env:QPROP_EXE = "C:\aero\pedalplane\tools\qprop\qprop.exe"
& $env:QPROP_EXE
```

The wrapper now accepts `QPROP_EXE`, otherwise searches PATH, and resolves the
executable to an absolute path before running in a temporary working directory.
There is no need to edit a Mac path. Keep executables local, outside Git.
A banner is only a launch check: require a real analysis below.

## Verify in stages

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_qprop_executable.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_flexfoil_fitter.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_propeller_optimizer.py
.\.venv\Scripts\python.exe src\fit_qprop_airfoil.py dae21.dat --re 1000000 --output results\windows_smoke\dae21_fit
```

Inspect `fit.json`, `polar.csv`, and `fit.png`. Require an accepted fit; do not
bypass rejection with `--allow-poor-fit`. Unit tests may mock solver calls and
therefore do not establish that the Windows executable works.

Before a long search, use an existing `.prop` file under `results/propeller_optimizer/`
to perform a real call through `qprop_evaluate_point` in `src/propeller_layout.py`.
Capture stdout and verify finite thrust/torque, correct RPM/airspeed and absence
of convergence failures. Read the API before constructing the call.

Then run a small optimizer job (new output folder):

```powershell
.\.venv\Scripts\python.exe src\optimize_propeller.py --diameter 3 --hub-diameter 0.3 --power 250 --speed 11.111111 --profiles 5 --blades 2 --evaluations 10 --seed 1 --library results\windows_smoke\dae_library.json --output results\windows_smoke\optimizer_10
```

Dimensions are metres, speed is m/s (11.111111 = 40 km/h), and power is shaft
watts. The first run builds a quality-checked airfoil library and can take longer
than the search. Reuse it afterward; the loader checks solver version and airfoil
geometry hashes. Preserve rejected diagnostics and do not weaken quality checks.
If no feasible design is found, inspect `optimization.json` and distinguish
numerical/design failure from installation failure.

A successful run writes `optimization.json` with status `completed`, `best.prop`,
`profiles.csv`, `radial.csv`, and `optimization.png`. Independently rerun the
winner and confirm shaft power = torque × RPM × 2π / 60 using the existing
power tolerance. Only then increase `--evaluations`, in a separate output folder.

## Classic XFOIL is optional

The current optimizer uses **FlexFoil**, not the legacy XFOIL subprocess wrapper.
For comparisons only, official Windows XFOIL 6.99 is linked at
https://web.mit.edu/drela/Public/web/xfoil/. The legacy wrapper still needs its
own configurable executable path if you choose to use it. Do not equate the two
solvers' numerical results.

Saved historical result JSON may contain original Mac absolute paths. Fresh
propeller fits/optimization use repository-local airfoils and new output paths;
the broader wing/overnight scripts have not been comprehensively ported.

Keep a version snapshot with `python -m pip freeze`. When asking an assistant for
help, give it this guide and the actual error; require a successful real QPROP
calculation and small optimization before declaring the installation complete.
