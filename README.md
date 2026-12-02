# Multi-state model of youth NEET status dynamics — code

Code and data for the numerical study in

> N. M. Zhabborov, S. G. To'ychiyev.
> *Multi-state mathematical model of youth NEET status dynamics: based on education,
> unemployment, employment, and migration factors.* Manuscript submitted to the
> International Journal of Dynamics and Control (Springer).

The model is a five-compartment linear-affine system dX/dt = AX + b for young people in
education or training (E), NEET status (N), active job search (U), employment (W) and
labour migration (M). Every number, table and figure in Section 5 of the manuscript is
produced by the scripts in this repository.

## Contents

| File | What it does |
|---|---|
| `neet_model.py` | Main computation: calibration, equilibrium, eigenvalues, trajectories, local and global (LHS/PRCC) sensitivity, β×γ sweep, policy scenario. Writes `results.json` and the figures `figs/1–11` in PNG, PDF and EPS. |
| `neet_national.py` | The same baseline for the national youth age band of Uzbekistan (18–30 years, μ = ω = 1/12), in two readings of γ. Writes `results_national.json`. |
| `plot_solution.py` | Stand-alone script: numerical solution of the system and its plot (`numerical_solution.png/.pdf/.eps`). |
| `check_numbers.py` | Checks that every number printed in the manuscript agrees with `results.json` and `results_national.json`. Needs the manuscript source `manuscript.tex` (not included). |
| `results.json`, `results_national.json` | Results of the runs reported in the manuscript. |
| `data/` | Labour-market series of the Statistics Agency of Uzbekistan, 2010–2025, by region (SDMX/CSV export): 515 labour resources, 554 economically active population, 566 economically inactive population, 567 employed, 1313 unemployed (thousand persons). Source: https://stat.uz/uz/rasmiy-statistika/labor-market-2 |

## Requirements

Python 3.11 or newer with numpy, scipy and matplotlib:

```bash
pip install -r requirements.txt
```

The reported results were produced with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and
Matplotlib 3.11.2 (also recorded in `results.json`).

## How to run

```bash
python3 neet_model.py              # main study -> results.json, figs/
python3 neet_model.py --selftest   # failure controls: every check must detect a planted error
python3 neet_national.py           # national age band 18-30 -> results_national.json
python3 plot_solution.py           # numerical solution plot
python3 check_numbers.py           # optional: compare manuscript.tex with the results
```

`neet_model.py` stops with an error if any of its checks fails: residual of the equilibrium,
mass balance, column sums and Metzler structure of A, non-negativity, the spectral bound
Re λ ≤ −min(μ, ω), the exponential bound of Theorem 3 along a computed trajectory, and the
accounting identities of the statistical data (active = employed + unemployed;
labour resources = active + inactive).

## Which parameters come from data

Only the job-finding rate γ is tied to data: it is calibrated so that the model youth
unemployment rate equals 2.5 × the 2025 all-age unemployment rate of Uzbekistan
(the ratio 2.5 is taken from UNDP Uzbekistan, 2018). μ and ω follow from the age band,
Λ is a normalisation, and the other twelve rates are illustrative; their influence is
assessed by the global sensitivity analysis.

## How to cite

Please cite the article (once published) and this code archive; see `CITATION.cff`.

## Licence

Code: MIT licence (see `LICENSE`). The files in `data/` are official statistics of the
Statistics Agency under the President of the Republic of Uzbekistan and are redistributed
here unchanged for reproducibility; the MIT licence does not apply to them.
