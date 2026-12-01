# S1 Code — numerical results for "A closed-loop structured population model for environmentally regulated physiological progression with prescribed recruitment"

The scripts reproduce every number, table and computed figure in the section
"Verifiable example" (Tables 1–3, Fig 5, Fig 6).

## Requirements
Tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11. No other packages are needed.

## Run order (from this folder)
```
python verify_spectrum.py     # equilibria, gain identity, certified root counts  -> spectrum_results.json (Tables 1-2)
python run_simulations.py     # nonlinear closed-loop simulations                 -> simulation_results.json (Table 3)
python branches.py            # equilibrium branches vs phi, fold, certified omega_0 -> branches.json, fold.json
python make_figures.py        # Fig 5 and Fig 6                                    -> figs/fig5.*, figs/fig6.*
```
Total run time is about one minute on a laptop.

## Files
| file | content |
|---|---|
| `model.py` | closed forms of the example: Q_E, Phi, Phi', the velocity/mortality split of Phi', kernel kappa, transfer function calE, static dual gain |
| `roots.py` | a priori root disc R_sigma, argument-principle winding number with adaptive refinement, Newton polishing |
| `verify_spectrum.py` | Tables 1 and 2 |
| `simulate.py` | characteristic scheme (exact transport for l-independent coefficients), discrete equilibrium, BV norm, test perturbations |
| `run_simulations.py` | Table 3, the quadratic-remainder test and the unstable-equilibrium runs |
| `branches.py` | branches of Scenario B for phi in [-1.30, 0.20], fold location |
| `make_figures.py` | Fig 5 and Fig 6 (PDF, EPS, PNG) |

## Notes
* Root counts: for a trial abscissa sigma, all roots with Re(lambda) >= sigma lie in
  [sigma, R_sigma+1] x [-R_sigma, R_sigma] (Theorem 7(iv)); the count is the winding number of
  1 - calE around this rectangle, sampled with 400 points per side and bisected until the
  argument increment is below 0.25 rad.
* Simulations: N = 4000 cells (N = 2000 as a grid check); deviations are measured from the
  exact equilibrium of the discrete scheme.
