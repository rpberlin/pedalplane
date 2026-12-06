"""FlexFoil section analysis and direct fitting of QPROP's aerodynamic model.

No database writes. Fits use only successful, converged, finite solver results.
CM is retained as polar data; QPROP's section model does not accept CM.
"""
from functools import lru_cache
from pathlib import Path
import time
import warnings

import flexfoil
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

AIRFOIL_DB = Path(__file__).resolve().parents[1] / 'airfoils'


class QpropFitError(ValueError):
    """Rejected candidate, with diagnostics available for review."""
    def __init__(self, message, parameters=None, diagnostics=None):
        super().__init__(message)
        self.parameters = parameters
        self.diagnostics = diagnostics
        self.polar = None


@lru_cache(maxsize=32)
def _load_airfoil(path, mtime_ns, n_panels):
    return flexfoil.load(path, n_panels=n_panels)


def run_flexfoil(airfoil, Re, AoA, Ncrit=9, Mach=0.0, max_iter=200,
                 n_panels=160, debug=False):
    """Independent viscous solve, returning Cl/Cd/Cm or explicit missing values."""
    if not np.isfinite([Re, AoA, Ncrit, Mach]).all() or Re <= 0 or Ncrit <= 0 or not 0 <= Mach < 1:
        raise ValueError('Require finite inputs, Re>0, Ncrit>0 and 0<=Mach<1.')
    if max_iter < 1 or n_panels < 40:
        raise ValueError('Require max_iter>=1 and n_panels>=40.')
    path = Path(airfoil)
    if not path.is_absolute():
        path = AIRFOIL_DB / path
    path = path.resolve(strict=True)
    foil = _load_airfoil(str(path), path.stat().st_mtime_ns, n_panels)
    start = time.perf_counter()
    r = foil.solve(alpha=float(AoA), Re=float(Re), mach=float(Mach),
                   ncrit=float(Ncrit), max_iter=max_iter, store=False)
    good = bool(r.success and r.converged and np.isfinite([r.cl, r.cd, r.cm]).all() and r.cd > 0)
    result = dict(Cl=r.cl if good else None, Cd=r.cd if good else None,
                  Cm=r.cm if good else None, converged=good,
                  iterations=r.iterations, residual=r.residual,
                  elapsed_s=time.perf_counter()-start,
                  error=None if good else (r.error or 'non_convergence_or_invalid_coefficients'))
    if debug:
        print(result)
    return result


def sweep_aoa_re(airfoil, Re_list, AoA_list, **kwargs):
    """Return every requested point, including failures, without interpolation."""
    rows = []
    AoA_list = tuple(AoA_list)
    for re in Re_list:
        for alpha in AoA_list:
            rows.append(dict(Re=float(re), alpha_deg=float(alpha),
                             **run_flexfoil(airfoil, re, alpha, **kwargs)))
    return pd.DataFrame(rows)


def evaluate_qprop_model(params, alpha_deg, Re):
    """Exported pre-stall model (Mach=0); QPROP adds its own stall treatment."""
    alpha, re = np.broadcast_arrays(np.asarray(alpha_deg, float), np.asarray(Re, float))
    cl = params['CL0'] + params['CL_a'] * np.deg2rad(alpha)
    return cl, qprop_drag(params, cl, re)


def qprop_drag(params, cl, Re):
    cl, re = np.broadcast_arrays(np.asarray(cl, float), np.asarray(Re, float))
    if np.any(re <= 0):
        raise ValueError('Re must be positive.')
    curvature = np.where(cl >= params['CLCD0'], params['Cd2u'], params['Cd2l'])
    return (params['CD0'] + curvature * (cl-params['CLCD0'])**2) * (re/params['Re_ref'])**params['Re_exp']


def _metrics(observed, predicted):
    delta = np.asarray(predicted)-np.asarray(observed)
    return dict(rmse=float(np.sqrt(np.mean(delta**2))), max_abs=float(np.max(np.abs(delta))))


def fit_qprop_polars(polar, Re_ref, fit_alpha_range=(-1.0, 8.0),
                     lift_alpha_range=(0.0, 6.0), *, allow_poor_fit=False):
    """Fit CL(alpha) and the asymmetric CD(CL,Re) equation used by QPROP.

    Windows are explicit engineering assumptions, not automatic stall detection.
    Re scaling uses CL-matched interpolation inside each measured CL domain.
    At least two Reynolds numbers and two points per drag branch are required.
    Returns parameters and diagnostics. Poor fits raise QpropFitError unless
    allow_poor_fit=True is explicitly supplied for diagnostic review.
    """
    if not np.isfinite(Re_ref) or Re_ref <= 0:
        raise ValueError('Re_ref must be finite and positive.')
    lo, hi = fit_alpha_range
    llo, lhi = lift_alpha_range
    if not lo < hi or not lo <= llo < lhi <= hi:
        raise ValueError('Lift interval must lie inside the drag fit interval.')
    data = polar.copy()
    required = ['Re', 'alpha_deg', 'Cl', 'Cd', 'Cm', 'converged']
    if not set(required).issubset(data.columns):
        raise ValueError(f'Polar requires columns {required}.')
    for column in ['Re','alpha_deg','Cl','Cd','Cm']:
        data[column] = pd.to_numeric(data[column], errors='coerce')
    data = data.reset_index(drop=True)
    if data.duplicated(['Re', 'alpha_deg']).any():
        raise ValueError('Duplicate (Re, alpha) samples must be resolved before fitting.')
    valid = (data.converged.eq(True) & np.isfinite(data[['Re','alpha_deg','Cl','Cd','Cm']]).all(axis=1)
             & (data.Re > 0) & (data.Cd > 0))
    good = data[valid & data.alpha_deg.between(lo, hi)].copy()
    ref = good[np.isclose(good.Re, Re_ref, rtol=1e-10, atol=0)].sort_values('alpha_deg')
    lift = ref[ref.alpha_deg.between(llo, lhi)]
    if len(lift) < 5 or lift.alpha_deg.nunique() != len(lift) or np.ptp(lift.alpha_deg) < 4:
        raise ValueError('Need >=5 distinct converged reference-Re lift points spanning >=4 degrees.')
    if np.any(np.diff(lift.Cl) <= 0):
        raise ValueError('Lift fit interval is not monotonic; choose an attached-flow interval.')
    slope, intercept = np.polyfit(np.deg2rad(lift.alpha_deg), lift.Cl, 1)
    if slope <= 0:
        raise ValueError('Lift slope must be positive.')
    if len(ref) < 7:
        raise ValueError('Need >=7 converged reference-Re drag points.')

    # Compare Reynolds effects at the SAME CL, never the same angle of attack.
    # Reject multi-valued polars instead of arbitrarily sorting separated branches.
    groups = []
    requested_re = sorted(data.loc[data.alpha_deg.between(lo, hi), 'Re'].unique())
    for re in requested_re:
        group = good[good.Re == re].sort_values('alpha_deg')
        if len(group) < 5:
            raise ValueError(f'Insufficient converged drag samples at Re={re:g}.')
        if np.any(np.diff(group.Cl) <= 0):
            raise ValueError(f'Non-monotonic CL at Re={re:g}; narrow fit_alpha_range.')
        groups.append((float(re), group))
    if len(groups) < 2:
        raise ValueError('Need at least two Reynolds numbers to estimate Re_exp.')
    cl_low = max(float(g.Cl.min()) for _, g in groups)
    cl_high = min(float(g.Cl.max()) for _, g in groups)
    if cl_high-cl_low < 0.1:
        raise ValueError('Insufficient common CL range across Reynolds numbers.')
    grid = np.linspace(cl_low, cl_high, 25)
    cl_samples, re_samples, cd_samples = [], [], []
    for re, group in groups:
        cl_samples.extend(grid)
        re_samples.extend(np.full(len(grid), re))
        cd_samples.extend(np.interp(grid, group.Cl, group.Cd))
    cl_samples, re_samples, cd_samples = map(np.asarray, (cl_samples, re_samples, cd_samples))
    # Include the reference polar outside the common CL interval to constrain
    # the drag minimum and both branches, without extrapolating Reynolds data.
    cl_samples = np.r_[cl_samples, ref.Cl]
    re_samples = np.r_[re_samples, ref.Re]
    cd_samples = np.r_[cd_samples, ref.Cd]
    vertex0 = float(ref.loc[ref.Cd.idxmin(), 'Cl'])
    lower_vertex, upper_vertex = sorted(ref.Cl)[1], sorted(ref.Cl)[-2]
    if upper_vertex <= lower_vertex:
        raise ValueError('Not enough CL spread to identify both drag branches.')
    def unpack(x):
        return dict(CD0=x[0], CLCD0=x[1], Cd2u=x[2], Cd2l=x[3], Re_exp=x[4], Re_ref=float(Re_ref))
    def residual(x):
        # Relative residuals give low-drag samples comparable influence.
        return (qprop_drag(unpack(x), cl_samples, re_samples)-cd_samples)/cd_samples
    x0 = [float(ref.Cd.min()), np.clip(vertex0, lower_vertex+1e-8, upper_vertex-1e-8), .05, .05, -.3]
    optimum = least_squares(residual, x0, bounds=([1e-7,lower_vertex,0,0,-2],
                                                [np.inf,upper_vertex,np.inf,np.inf,1]),
                            x_scale='jac', max_nfev=3000)
    if not optimum.success or not np.isfinite(optimum.x).all():
        raise ValueError(f'Drag fit failed: {optimum.message}')
    params = unpack(optimum.x)
    below = int((ref.Cl < params['CLCD0']).sum())
    above = int((ref.Cl >= params['CLCD0']).sum())
    if min(below, above) < 2:
        raise ValueError('Drag minimum is not bracketed by >=2 reference points on each side; widen the window.')
    # These are conservative sampled bounds, not claims of measured stall limits.
    params.update(CL0=float(intercept), CL_a=float(slope),
                  Cl_min=float(ref.Cl.min()), Cl_max=float(ref.Cl.max()))
    messages = []
    lift_by_re = {}
    coverage = {}
    for re, group in groups:
        requested = data[(data.Re == re) & data.alpha_deg.between(lo, hi)]
        coverage[str(re)] = dict(used_angles=group.alpha_deg.tolist(),
                                 failed_angles=requested.loc[~valid.loc[requested.index], 'alpha_deg'].tolist(),
                                 max_gap_deg=float(np.diff(group.alpha_deg).max()),
                                 actual_alpha_range=[float(group.alpha_deg.min()), float(group.alpha_deg.max())])
        if np.diff(group.alpha_deg).max() > 2 or group.alpha_deg.min()-lo > 1 or hi-group.alpha_deg.max() > 1:
            messages.append(f'Insufficient angular coverage at Re={re:g}; review missing points before interpolation.')
    for re, group in groups:
        section = group[group.alpha_deg.between(llo, lhi)]
        if len(section):
            lift_by_re[str(re)] = _metrics(section.Cl, intercept+slope*np.deg2rad(section.alpha_deg))
    if any(v['max_abs'] > .1 for v in lift_by_re.values()):
        messages.append('Re-independent CL model deviates by >0.1 in the lift interval at some Reynolds numbers.')
    lift_error = _metrics(lift.Cl, intercept+slope*np.deg2rad(lift.alpha_deg))
    full_cl_error = _metrics(ref.Cl, intercept+slope*np.deg2rad(ref.alpha_deg))
    cd_pred = qprop_drag(params, good.Cl.to_numpy(), good.Re.to_numpy())
    drag_error = _metrics(good.Cd, cd_pred)
    relative_rmse = float(np.sqrt(np.mean(((cd_pred-good.Cd.to_numpy())/good.Cd.to_numpy())**2)))
    if lift_error['rmse'] > .03:
        messages.append('CL linear-fit RMSE exceeds 0.03; revise the lift interval.')
    if full_cl_error['max_abs'] > .1:
        messages.append('Linear CL model deviates by >0.1 over the drag interval; narrow the operating range.')
    if relative_rmse > .1:
        messages.append('CD relative RMSE exceeds 10%; a single QPROP polar may be inadequate.')
    if np.any(optimum.active_mask):
        messages.append('Drag fit reached parameter bounds; fitted parameters may be poorly identified.')
    diagnostics = dict(fit_alpha_range=list(fit_alpha_range), lift_alpha_range=list(lift_alpha_range),
                       total_points=len(data), failed_points=int((~valid).sum()), used_points=len(good),
                       lift_points=len(lift), branch_points=dict(lower=below, upper=above),
                       reynolds_numbers=[re for re, _ in groups], coverage=coverage, common_cl_range=[cl_low,cl_high],
                       lift_error=lift_error, lift_error_by_re=lift_by_re, cl_error_over_drag_interval=full_cl_error,
                       drag_error=drag_error, drag_relative_rmse=relative_rmse,
                       warnings=messages, cl_limits='conservative sampled fit-window bounds, not detected stall',
                       moment_model='CM retained in polar only; QPROP does not consume CM')
    if messages and not allow_poor_fit:
        raise QpropFitError('QPROP fit rejected: ' + ' '.join(messages), params, diagnostics)
    for message in messages:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return params, diagnostics


def plot_qprop_fit(polar, params, diagnostics):
    """Plot the actual exported equations, with failed points omitted."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    good = polar[polar.converged.eq(True)].dropna(subset=['Cl','Cd','Cm'])
    lo, hi = diagnostics['fit_alpha_range']
    alpha = np.linspace(lo, hi, 150)
    cl, _ = evaluate_qprop_model(params, alpha, params['Re_ref'])
    for re, group in good.groupby('Re'):
        axes[0].plot(group.alpha_deg, group.Cl, '.', label=f'Re={re:g}')
        axes[1].plot(group.Cl, group.Cd, '.', label=f'Re={re:g}')
        axes[2].plot(group.alpha_deg, group.Cm, '.', label=f'Re={re:g}')
        axes[1].plot(cl, qprop_drag(params, cl, re), '-', label=f'QPROP Re={re:g}')
    axes[0].plot(alpha, cl, 'k-', label='QPROP linear CL')
    for ax, xlabel, ylabel in zip(axes, ['Alpha (deg)','CL','Alpha (deg)'], ['CL','CD','CM (solver only)']):
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def get_qprop_fit_params(airfoil, Re, makeplot=False, *,
                         fit_alpha_range=(-1.0, 8.0), lift_alpha_range=(0.0, 6.0),
                         Re_factors=(0.5, 1.0, 2.0), alphas=None,
                         return_details=False, allow_poor_fit=False, **solver_options):
    """Calculate polars and fit them; preserve existing QPROP parameter keys."""
    factors = np.asarray(Re_factors, float)
    if not np.isfinite(factors).all() or np.any(factors <= 0) or not np.any(factors == 1):
        raise ValueError('Re_factors must be positive and include reference factor 1.')
    if solver_options.get('Mach', 0) != 0:
        raise ValueError('Fit at Mach=0; QPROP handles its own compressibility corrections.')
    if alphas is None:
        lo, hi = fit_alpha_range
        alphas = np.arange(lo, hi+0.001, 0.5)
    solver_options.setdefault('max_iter', 200)
    polar = sweep_aoa_re(airfoil, np.unique(factors)*Re, alphas, **solver_options)
    try:
        params, diagnostics = fit_qprop_polars(polar, Re, fit_alpha_range, lift_alpha_range,
                                               allow_poor_fit=allow_poor_fit)
    except ValueError as exc:
        error = exc if isinstance(exc, QpropFitError) else QpropFitError(str(exc))
        error.polar = polar
        if error is exc:
            raise
        raise error from exc
    if makeplot:
        plot_qprop_fit(polar, params, diagnostics)
        import matplotlib.pyplot as plt
        plt.show()
    return (params, diagnostics, polar) if return_details else params
