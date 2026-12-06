"""Generate reviewable FlexFoil polar data and a QPROP fit report."""
import argparse
import importlib.metadata
import json
from pathlib import Path

from flexfoil_wrapper import get_qprop_fit_params, plot_qprop_fit, QpropFitError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('airfoil')
    parser.add_argument('--re', type=float, default=1e5)
    parser.add_argument('--fit-range', nargs=2, type=float, default=(-1,8), metavar=('MIN','MAX'))
    parser.add_argument('--lift-range', nargs=2, type=float, default=(0,6), metavar=('MIN','MAX'))
    parser.add_argument('--re-factors', nargs='+', type=float, default=(.5,1,2))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-poor-fit', action='store_true', help='Save a diagnostic candidate despite quality warnings.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(airfoil=args.airfoil, Re_ref=args.re, flexfoil_version=importlib.metadata.version('flexfoil'),
                  n_panels=160, Mach=0, Ncrit=9, max_iter=200, alpha_step_deg=.5,
                  fit_alpha_range=args.fit_range, lift_alpha_range=args.lift_range,
                  Re_factors=args.re_factors, initialization='independent cold starts')
    try:
        params, diagnostics, polar = get_qprop_fit_params(
            args.airfoil, args.re, return_details=True, fit_alpha_range=args.fit_range,
            lift_alpha_range=args.lift_range, Re_factors=args.re_factors,
            allow_poor_fit=args.allow_poor_fit)
        report.update(status='review_required' if diagnostics['warnings'] else 'accepted',
                      parameters=params, diagnostics=diagnostics)
    except QpropFitError as exc:
        params, diagnostics, polar = exc.parameters, exc.diagnostics, exc.polar
        report.update(status='rejected', error=str(exc), candidate_parameters=params, diagnostics=diagnostics)
    if polar is not None:
        polar.to_csv(args.output / 'polar.csv', index=False)
    if params is not None:
        fig = plot_qprop_fit(polar, params, diagnostics)
        fig.savefig(args.output / 'fit.png', dpi=160)
    (args.output / 'fit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    return 0 if report['status'] != 'rejected' else 1


if __name__ == '__main__':
    raise SystemExit(main())
