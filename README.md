# contrastive communication subspace

Python code for **contrastive communication subspace** and also implementations of regular communication subspace (CS) analysis between two neural populations (region 1 and region 2):

- `ReducedRankRegress` - reduced-rank regression (RRR) from region 1 to region 2. The original method used for CS in Semedo et al., 2019
- `CrossDecomposition` - CCA (`method='correlation'`) and PLS-SVD (`method='covariance'`). Other ways of achieving CS
- `cCS` - **contrastive communication subspace**: finds pairs of directions whose coupling between the two regions differs most between two conditions (A and B). Objectives: `'difference'`, `'ratio'`, `'normalized_difference'` and `'normalized_index'`.

All data arrays are `(n_samples, n_features)`.

## Installation

```bash
pip install commsubspace
```

Requires Python >= 3.10, NumPy, SciPy and scikit-learn.

## Quick start

```python
import numpy as np
from commsubspace import cCS, CrossDecomposition, ReducedRankRegress

rng = np.random.default_rng(0)
region1_A, region2_A = rng.standard_normal((500, 20)), rng.standard_normal((500, 15))  # condition A
region1_B, region2_B = rng.standard_normal((400, 20)), rng.standard_normal((400, 15))  # condition B

# Contrastive communication subspace: coupling that differs between conditions A and B.
ccs = cCS(method="normalized_index").fit(region1_A, region2_A, region1_B, region2_B)
print(ccs.region1_loadings_.shape, ccs.contrast_values_.shape)  # (20, N_dim), (N_dim,)

# Canonical correlation analysis between the two regions (condition A only).
cca = CrossDecomposition(method="correlation").fit(region1_A, region2_A)
scores_region1, scores_region2 = cca.transform(region1_A, region2_A)

# Reduced-rank regression of region 2 on region 1, with 3 predictive dimensions.
rrr = ReducedRankRegress(rank=3).fit(region1_A, region2_A)
predicted_region2 = rrr.predict(region1_A)
```

See the docstrings of `cCS`, `CrossDecomposition` and `ReducedRankRegress` for all options, fitted attributes and
units. Fitted `cCS` objects carry a `meta_` dictionary with the parameters, random seed and analysis version.

## Choosing the noise floor from the data

The three generalized objectives of `cCS` divide by the coupling of the conditions, and the noise floor says below
which coupling strength a direction is treated as noise and not normalized. A floor of zero normalizes everything;
a floor above every singular value normalizes nothing, and the components are then the singular vectors of the
numerator (for `'normalized_index'` and `'normalized_difference'`, the components of `'difference'`). The default
(`noise_floor='analytic'`) is a formula that assumes independent samples. How high the floor should be depends on
the data, and `noise_floor='cv'` chooses it by cross-validation:

```python
ccs = cCS(method="normalized_index", noise_floor="cv").fit(region1_A, region2_A, region1_B, region2_B)

ccs.noise_floor_multiplier_       # the chosen floor, in multiples of the analytic floor (inf: no normalization)
ccs.noise_floor_                  # the same as (tau_A, tau_B), the values used for the fit
ccs.cv_results_["multipliers"]    # the candidates: 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, inf
ccs.cv_results_["score"]          # of each candidate: size of the held-out coupling in A minus that in B
ccs.cv_results_["coupling_A"]     # held-out coupling in A, (folds, candidates, components); "coupling_B" likewise
```

What is done:

- Each condition is cut into `cv_folds` (default 5) contiguous blocks of rows, so **rows must be in temporal order**.
  A block needs at least 3 rows. `cv_gap` leaves that many rows unused on each side of a held-out block; use it
  when neighbouring rows are correlated (smoothed or slow signals, calcium imaging, several rows per trial). A pair
  gives one number for condition A and one for condition B: `cv_gap=(7, 1)` if a trial has 7 rows in A and 1 in B.
- For every fold and candidate, cCS is fitted on the rows outside the held-out block, and its first component
  (`cv_components` of them) is scored on the block: the correlation between the scores of region 1 and of region 2,
  in condition A and in condition B. Held-out rows are scaled with the statistics of the training rows.
- The score of a candidate is the absolute value of its mean coupling in A over the folds, minus the absolute value
  of its mean coupling in B (`cv_score='absolute'`, the default). Coupling in B counts against a candidate whatever
  its sign, and coupling whose sign changes from block to block counts as none.
- The candidate with the largest score is used for the fit on all the data. That fit is exactly
  `cCS(noise_floor=ccs.noise_floor_)`. Among candidates with the same score the largest floor is taken: floors
  above every singular value of every fold all give the fit without normalization, and `inf` is the one of them
  that also normalizes nothing in the fit on all the data.

`cv_results_` holds the whole curve along the dial, which is worth plotting: a flat curve means that the choice does
not matter for these data, a peak at `inf` that plain `'difference'` does best. The score of the chosen candidate
is the largest of several, so it is too high as an estimate; for a number to report, fit on one part of the data and
score on another.

The objective of cCS is a difference of cross-covariances, so a component can have coupling of opposite sign in the
two conditions, and the fit then counts it as specific to A. The default score does not: it compares sizes.
`cv_score='signed'` gives the score of the first version of this branch (coupling in A minus coupling in B, signs
kept), which counts coupling of opposite sign in B in favour of a candidate. `coupling_A` and `coupling_B` are
stored separately, so both scores can be computed from one fit.

The choice costs about 2 to 8 plain fits, not one fit per fold and candidate, and gives the numbers of that loop.
The sums over the data and the decompositions are shared, and when a region has more units than the two
conditions together have training rows, or more than twice the units of the other region, the candidates are
solved inside the span of the coupling (see `commsubspace/_floor_selection.py`). Times on one computer (Apple M1 Max), from
`benchmarks/bench_cv_noise_floor.py`; the largest difference is between the held-out coupling of `'cv'` and of the
loop, over all folds and candidates:

| samples per condition | units (region 1 x region 2) | plain fit | fit with `'cv'` | in plain fits | loop of 75 fits | largest difference |
|---|---|---|---|---|---|---|
| 5,000 | 30 x 25 | 0.007 s | 0.026 s | 3.5 | 0.56 s | 2e-14 |
| 20,000 | 100 x 100 | 0.09 s | 0.20 s | 2.2 | 4.5 s | 8e-15 |
| 50,000 | 200 x 150 | 0.41 s | 0.74 s | 1.8 | 20 s | 5e-14 |
| 5,000 | 500 x 500 | 0.35 s | 2.1 s | 6.2 | 23 s | 4e-14 |
| 4,000 | 1,000 x 1,000 | 1.5 s | 11 s | 7.5 | 107 s | 2e-13 |
| 150 | 500 x 450 | 0.13 s | 0.56 s | 4.2 | 8.8 s | 1e-13 |
| 3,000 | 30 x 800 | 0.036 s | 0.077 s | 2.1 | 2.2 s | 8e-14 |

The cost is highest when both regions have many units and there are more rows than units, so that nothing can be
solved inside a smaller span. With `max_basis_dim`, `basis_truncation='noise_floor'` or `condition_number_tol`, the
numbers are still those of the loop, but little more than the passes over the data is saved.

Where a loop of plain fits has no answer, three rules apply:

- A unit that is constant in the training rows of a fold (for example, silent outside the held-out block) is a
  column of zeros in that fold. A plain fit on those rows cannot z-score it. With `normalize=True`, a unit that is
  constant in a whole condition is refused with an error that names it.
- A held-out block in which the scores of a component do not vary (for example, no activity in the block) counts
  as no coupling, with a warning that says in how many blocks this happened.
- A candidate that cannot give `cv_components` components with contrast in a fold has no score (`nan`) and is not
  chosen.

Limits that are known and not repaired (the docstring of `commsubspace/_floor_selection.py` has the numbers):
units of one region that differ in scale by a factor of 1e10 or more, a unit that is constant in a whole
condition of more than about two million rows, and, with `normalize=False`, a mean of thousands of standard
deviations. Every held-out block needs at least three rows; with few rows per block the scores of the
candidates are noisy, and equal scores go to the largest floor, that is, to the least normalization.

A note on `normalize=False`, which holds for a plain fit as well: the cross-covariances are then sums over the
rows and not means, so the condition with more rows weighs more in the contrast. Data that are only z-scored
before such a fit (and not scaled to unit norm) are weighted by the number of rows of each condition.

## License

MIT, see `LICENSE`.
