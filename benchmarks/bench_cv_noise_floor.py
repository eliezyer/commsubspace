# -*- coding: utf-8 -*-
"""Cost of choosing the noise floor by cross-validation, against a plain fit and a loop of plain fits.

For each problem size the script times
  - a plain fit, ``cCS(method='normalized_index')`` (analytic floor),
  - a fit that chooses the floor, ``cCS(method='normalized_index', noise_floor='cv')``
    (15 candidates, 5 folds),
  - the same choice made by a loop of plain fits over folds and candidates (75 fits),
and reports the largest difference in held-out coupling between the last two.

Run from the repository root:
    python benchmarks/bench_cv_noise_floor.py            # the sizes below
    python benchmarks/bench_cv_noise_floor.py --quick    # the three smallest only
"""

import contextlib
import io
import sys
import time

import numpy as np

from commsubspace import cCS
from commsubspace._floor_selection import DEFAULT_MULTIPLIERS

# (samples per condition, units in region 1, units in region 2). The last two are solved inside the span
# of the coupling: fewer samples than units, and one region much larger than the other.
SIZES = [(5000, 30, 25), (20000, 100, 100), (50000, 200, 150), (5000, 500, 500), (4000, 1000, 1000),
         (150, 500, 450), (3000, 30, 800)]
N_FOLDS = 5
FAR_ABOVE_ANY_SINGULAR_VALUE = 1e9  # a floor this high normalizes nothing


def simulate(n_samples, p, q, rng, own_strength):
    """Two regions with a slow signal in common and, if ``own_strength`` > 0, a second shared signal.

    Returns region 1 (n_samples, p) and region 2 (n_samples, q), arbitrary units.
    """
    slow = np.cumsum(rng.standard_normal(n_samples))
    slow = (slow - slow.mean()) / slow.std()
    own = rng.standard_normal(n_samples)
    weights = np.random.default_rng(1).standard_normal((2, p + q))  # the same loadings in every condition
    signal = 1.5 * np.outer(slow, weights[0]) + own_strength * np.outer(own, weights[1])
    data = signal + rng.standard_normal((n_samples, p + q))
    return data[:, :p], data[:, p:]


def quiet_fit(model, arrays):
    """Fit without the package's message about normalization."""
    with contextlib.redirect_stdout(io.StringIO()):
        return model.fit(*arrays)


def clock(function, repeats):
    """Best wall time of a few calls in seconds, and the last result."""
    best, result = np.inf, None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        best = min(best, time.perf_counter() - start)
    return best, result


def normalized_like(rows, training_rows):
    """Held-out rows scaled with the statistics of the training rows."""
    return (rows - training_rows.mean(axis=0)) / training_rows.std(axis=0)


def loop_of_fits(arrays):
    """The choice of the floor by brute force: a plain fit per fold and candidate.

    Returns the held-out coupling in A minus that in B of the first component, (folds, candidates).
    """
    difference = np.empty((N_FOLDS, len(DEFAULT_MULTIPLIERS)))
    blocks = [np.array_split(np.arange(len(array)), N_FOLDS) for array in (arrays[0], arrays[2])]
    for fold in range(N_FOLDS):
        held_out = [np.isin(np.arange(len(arrays[2 * c])), blocks[c][fold]) for c in range(2)]
        train = [arrays[i][~held_out[i // 2]] for i in range(4)]
        test = [arrays[i][held_out[i // 2]] for i in range(4)]
        edge = np.sqrt(train[0].shape[1]) + np.sqrt(train[1].shape[1])
        analytic = [edge / np.sqrt(len(train[0])), edge / np.sqrt(len(train[2]))]
        for index, multiplier in enumerate(DEFAULT_MULTIPLIERS):
            floor = ((FAR_ABOVE_ANY_SINGULAR_VALUE,) * 2 if np.isinf(multiplier)
                     else (multiplier * analytic[0], multiplier * analytic[1]))
            model = quiet_fit(cCS(method='normalized_index', noise_floor=floor), train)
            coupling = []
            for c in range(2):
                first = normalized_like(test[2 * c], train[2 * c]) @ model.region1_loadings_[:, 0]
                second = normalized_like(test[2 * c + 1], train[2 * c + 1]) @ model.region2_loadings_[:, 0]
                coupling.append(np.corrcoef(first, second)[0, 1])
            difference[fold, index] = coupling[0] - coupling[1]
    return difference


def benchmark(n_samples, p, q):
    """One row of the table for one problem size."""
    rng = np.random.default_rng(0)
    arrays = (*simulate(n_samples, p, q, rng, 0.5), *simulate(n_samples, p, q, rng, 0.0))
    repeats = 3 if p * q <= 250000 else 1
    plain, _ = clock(lambda: quiet_fit(cCS(method='normalized_index'), arrays), repeats)
    chosen, model = clock(lambda: quiet_fit(cCS(method='normalized_index', noise_floor='cv'), arrays), repeats)
    loop, by_loop = clock(lambda: loop_of_fits(arrays), 1)
    by_cv = (model.cv_results_['coupling_A'] - model.cv_results_['coupling_B'])[:, :, 0]
    return dict(plain=plain, chosen=chosen, loop=loop, largest_difference=float(np.abs(by_cv - by_loop).max()),
                multiplier=model.noise_floor_multiplier_)


def main():
    sizes = SIZES[:3] if '--quick' in sys.argv else SIZES
    print("samples  units      plain fit   fit with cv   cv / plain   loop of 75 fits   loop / cv   "
          "largest difference   chosen multiple")
    for n_samples, p, q in sizes:
        row = benchmark(n_samples, p, q)
        print(f"{n_samples:7d}  {p:4d} x {q:<4d} {row['plain']:8.3f} s  {row['chosen']:9.3f} s  "
              f"{row['chosen'] / row['plain']:9.1f}    {row['loop']:12.2f} s  {row['loop'] / row['chosen']:9.1f}   "
              f"{row['largest_difference']:16.1e}   {row['multiplier']:g}")


if __name__ == '__main__':
    main()
