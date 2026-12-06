# Two-spine torsion study

Run `MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python3 src/wing_torsion_study.py` from the repository root. Completed case files are reused; remove a case output directory before rerunning it after source or input changes. `comparison.json` summarizes results; each case includes its equilibrium and spanwise displacements. The original wing definition is unchanged.

All cases retain the alternating 1.5 mm internal diagonals, hybrid ribs, 50/46.5 central, 38/34.5 intermediate, 15/14 outer and 20/19 rear tubes. Additional rear guys attach at the rear spine's 0.7c location, to the same fixed lower root anchor (1.5 m below the forward spine). They are initially taut at the unloaded geometry, with no pretension, and act as finite-geometry tension-only cables. Each point attachment transmits force and no nodal moment; separation from the forward spine supplies a torque reaction through the ribs. Wire mass includes both half-wings but excludes fittings, anchor reinforcement and aerodynamic drag. Added wire gravity is apportioned equally to the root and wing attachment, with root weight supported directly by the fixed frame.

Section rotation is measured from the deformed front-to-rear spine line relative to its unloaded orientation. It differs slightly from the main tube's material rotation. These are elastic angle changes, additional to the geometric washout. Neither value establishes the full deformed airfoil shape between its attachments.

E = 52 GPa and tube density = 1500 kg/m³; tube G = 3.5 GPa remains provisional. Steel wires use E = 200 GPa and density = 7850 kg/m³; reported stress is not a strength approval because wire grade and termination allowables are unspecified. The previous rigid-wing 250 W cruise aerodynamic loads are fixed. Large baseline rotations, ideal bonds and roots, assumed sandwich rib properties and the absence of aerodynamic feedback limit the model. There is no gust, reversed-load, fatigue, local shell, bond or wire termination qualification. All listed wire variants converged with positive tangents, which does not establish those checks.

`rigid_rib_sensitivity` multiplies all rib elastic stiffness by 100 without adding mass. It is an artificial diagnostic, not a buildable design. `rear_1p5mm_outer` adds another rear wire at 9 m and illustrates overcorrection into nose-up twist. Increasing wire diameter is therefore not a sufficient design objective. The 1.5 mm rear guys at 5 and 7.5 m improve cruise deformation, but tip-torque stiffness increases by only about 8%, and approximately 4.4 degrees maximum section rotation remains.

`ideal_closed_box.json` is a separate analytical sizing calculation, not another 3D equilibrium solution. It encloses the region between the current front spine and 0.7c with upper and lower airfoil skins plus vertical closure webs. Every wall has the listed uniform thickness. Thin-wall closed-cell torsion uses GJ = 4 A² / integral(ds / (G t)), assuming G = 3.44 GPa and density = 1500 kg/m³ for every carbon wall. Main/rear tube GJ is added under the ideal assumption of perfectly bonded, undistorted cross-sections sharing the same twist. Twist integrates the baseline external torque over span. Added box self-weight, skin buckling, laminate layup, shear lag, joints and section distortion are excluded. The box continues over the ideal tip cap. These numbers compare concepts and are not a manufacturing specification.

## One guy per spine per half-wing

At the user's request, four simpler arrangements replace both previous forward guys with one forward guy and one rear guy, each 2 mm in diameter, per half-wing. Both use the same lower root anchor and initially taut, unpretensioned lengths. `guy_pairs.png` compares these with the prior baseline. Wire count and mass accounting were checked independently.

| Forward / rear station | Component mass | Tip rise | Tip section rotation | Maximum absolute section rotation |
| --- | --- | --- | --- | --- |
| 5 / 5 m | 9.006 kg | 2.296 m | +7.27 degrees | 7.96 degrees |
| 7.5 / 7.5 m | 9.246 kg | 0.510 m | -19.78 degrees | 25.98 degrees |
| 5 / 7.5 m | 9.126 kg | 0.385 m | +3.58 degrees | 11.13 degrees |
| 7.5 / 5 m | 9.126 kg | 0.134 m | +16.19 degrees | 26.44 degrees |

Large deformation and twist make these diagnostic comparisons rather than reliable final flight shapes. These four discrete layouts do not establish an optimum or prove all two-guy layouts inadequate. The forward-5/rear-7.5 layout is the most promising compromise tested, but has excessive inboard twist despite modest tip rotation. Its forward and rear tensions are approximately 747 and 506 N per half-wing, respectively; stress is approximately 238 and 161 MPa. No termination or steel-grade strength check is implied.

For comparison, retaining both original front guys and adding 1.5 mm rear guys at 5 and 7.5 m gives about 4.4 degrees maximum section rotation at 9.318 kg. A refined mesh for that case changes main tip twist from -3.280 to -3.062 degrees and tip rise from 0.2975 to 0.3059 m. That four-guy-per-half-wing layout is a useful benchmark, not a selected final arrangement. Attachment positions and unloaded wire lengths require further design, followed by aerodynamic feedback and asymmetric/reversed load cases before adoption.
