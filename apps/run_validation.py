#!/usr/bin/env python3
"""Validation script for fgx experiments.

Parameters are hardcoded in the PARAMETERS section below.
Edit this file to change the experiment configuration and re-run.

Features: x1, x2, x3 | target: y = sin(x1) + x2
Correlations, distributions, and localities are configured via the lists below.

Usage:
    python apps/run_validation.py [--reports-dir DIR] [--force]
"""
# The fgx imports below intentionally follow the sys.path bootstrap so the script
# can run directly from a checkout without installation; E402 is expected here.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ── make local src importable when running without installation ───────────────
for _candidate in [
    Path(__file__).parent.parent / "src",
    Path(__file__).parent / "src",
]:
    _resolved = _candidate.resolve()
    if _resolved.exists() and (_resolved / "fgx").exists():
        if str(_resolved) not in sys.path:
            sys.path.insert(0, str(_resolved))
        break

from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import DatasetPipeline, RegressionDatasetAsset
from fgx.datasetting.modeling import ClosedFormModelBuilder
from fgx.mathing.localiting import DeltaLocality, UniformLocality, silverman_bandwidth
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    EpanechnikovKernel,
    GaussianKernel,
    TriangularKernel,
    UniformKernel,
)
from fgx.mathing.localiting.marginalizing import MarginalLocality
from fgx.mathing.randoming import RandomGenerator
from fgx.validating import ValidationConfiguration, ValidationRunner

# =============================================================================
# PARAMETERS — edit this section and re-run to change the experiment
# =============================================================================

# Random seeds for data generation.
RANDOM_SEEDS: list[int] = [42]

# Number of samples per dataset.
N_SAMPLES: list[int] = [10]

# Pearson correlation between x1 and x2 (via Gaussian copula).
CORRELATIONS: list[float] = [0.0, 0.5]

# Marginal distributions for x1 and x2.
# Supported: "normal" | "uniform" | "exponential" | "laplace"
DISTRIBUTIONS_X1: list[str] = ["normal"]
DISTRIBUTIONS_X2: list[str] = ["normal"]

# Marginal locality bandwidths.
# Each entry is ("silverman", factor) | ("std", factor) | ("value", scalar).
# An empty list means no marginal locality is added to the experiment.
MARGINAL_BANDWIDTHS: list[tuple[str, float]] = [
    ("silverman", 1.0),
]

# Kernel types for kernel-based locality.
# Supported: "gaussian" | "epanechnikov" | "uniform" | "triangular"
KERNEL_TYPES: list[str] = ["gaussian", "epanechnikov"]

# Kernel bandwidth specifications (same format as marginal bandwidths).
KERNEL_BANDWIDTHS: list[tuple[str, float]] = [
    ("silverman", 1.0),
]

# Simple localities that require no bandwidth parameter.
# Subset of ["uniform", "delta"].  Empty list to disable both.
OTHER_LOCALITIES: list[str] = ["uniform", "delta"]

# Feature subsets to validate.  Each inner list is one subset.
FEATURES: list[list[str]] = [
    ["x1"],
    ["x1", "x2"],
    ["x1", "x2", "x3"],
]

# Cross-validation fold count: -1 for leave-one-out, positive integer for k-fold.
K: list[int] = [-1]

# Statistic for reducing the weighted prediction grid.
# Supported: "mean" | "median" | "mode"
STATISTICS: list[str] = ["mean"]

# =============================================================================
# END PARAMETERS
# =============================================================================

FEATURE_COLS = ["x1", "x2", "x3"]

_DISTRIBUTIONS: dict[str, stats.rv_continuous] = {
    "normal": stats.norm,
    "uniform": stats.uniform,
    "exponential": stats.expon,
    "laplace": stats.laplace,
}

_KERNEL_CLASSES = {
    "gaussian": GaussianKernel,
    "epanechnikov": EpanechnikovKernel,
    "uniform": UniformKernel,
    "triangular": TriangularKernel,
}


# ── Dataset ───────────────────────────────────────────────────────────────────


def _make_dataset(
    n: int, corr: float, dist_x1: str, dist_x2: str, seed: int
) -> RegressionDatasetAsset:
    """Generate a dataset with correlated features via a Gaussian copula.

    Marginal distributions of x1 and x2 match dist_x1 and dist_x2 exactly.
    Correlation is induced between the latent standard-normal pair, so the
    linear (Pearson) correlation between x1 and x2 before transformation is
    exactly `corr`.  x3 is an independent standard normal.
    """
    rng = RandomGenerator(seed).numpy
    z1 = rng.standard_normal(n)
    z2 = corr * z1 + np.sqrt(max(1.0 - corr**2, 0.0)) * rng.standard_normal(n)
    z3 = rng.standard_normal(n)

    x1 = _DISTRIBUTIONS[dist_x1].ppf(stats.norm.cdf(z1))
    x2 = _DISTRIBUTIONS[dist_x2].ppf(stats.norm.cdf(z2))

    features = pd.DataFrame({"x1": x1, "x2": x2, "x3": z3})
    target = pd.Series(np.sin(x1) + x2, name="y")

    return RegressionDatasetAsset(
        feature_data=features,
        target_data=target,
        target_name="y",
        dataset_name=f"seed{seed}_n{n}_corr{corr:g}_dx1{dist_x1}_dx2{dist_x2}",
    )


def _model(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    return np.sin(arr[:, 0]) + arr[:, 1]


# ── Bandwidth / distance helpers ──────────────────────────────────────────────


def _kernel_bandwidth(bw_spec: tuple[str, float], data: np.ndarray) -> Bandwidth:
    bw_type, bw_val = bw_spec
    if bw_type == "silverman":
        return Bandwidth.from_silverman(data) * bw_val
    if bw_type == "std":
        return Bandwidth.from_std(data, factor=bw_val)
    if bw_type == "value":
        return Bandwidth.from_diagonal(np.full(data.shape[1], bw_val))
    raise ValueError(f"Unknown kernel bandwidth type: {bw_type!r}")


def _marginal_distance(bw_spec: tuple[str, float], data: np.ndarray) -> np.ndarray:
    bw_type, bw_val = bw_spec
    if bw_type == "silverman":
        # Bins are built per feature, so use the one-feature Silverman rule
        # (as BinLimits.from_silverman_bins does).
        return silverman_bandwidth(data, dimensions=1) * bw_val
    if bw_type == "std":
        return np.std(data, axis=0) * bw_val
    if bw_type == "value":
        return np.full(data.shape[1], float(bw_val))
    raise ValueError(f"Unknown marginal bandwidth type: {bw_type!r}")


# ── Locality factory builders ─────────────────────────────────────────────────


def _kernel_factory(kernel_type: str, bw_spec: tuple[str, float]):
    kernel_cls = _KERNEL_CLASSES[kernel_type]

    def factory(base_config):
        data = base_config.dataset.to_numpy(dtype=float)
        return kernel_cls(_kernel_bandwidth(bw_spec, data))

    return factory


def _marginal_factory(bw_spec: tuple[str, float]):
    def factory(base_config):
        data = base_config.dataset.to_numpy(dtype=float)
        return MarginalLocality.from_distance(data, _marginal_distance(bw_spec, data))

    return factory


# ── Report filename ───────────────────────────────────────────────────────────


def _bw_str(bw_spec: tuple[str, float]) -> str:
    return f"{bw_spec[0]}{bw_spec[1]:g}"


def _report_filename(
    seed: int,
    n: int,
    corr: float,
    dist_x1: str,
    dist_x2: str,
    locality_id: str,
    features: list[str],
    k: int,
    statistic: str,
) -> str:
    features_str = "-".join(features)
    k_str = "loo" if k == -1 else f"k{k}"
    return (
        f"seed{seed}_n{n}_corr{corr:g}"
        f"_dx1{dist_x1}_dx2{dist_x2}"
        f"_loc{locality_id}"
        f"_feats{features_str}"
        f"_{k_str}_{statistic}.npz"
    )


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports-dir",
        default="validation_reports",
        metavar="DIR",
        help="Directory for storing report files (default: validation_reports)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run and overwrite reports that already exist",
    )
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    print(f"Reports directory: {reports_dir.resolve()}")

    # ── Build locality spec list ───────────────────────────────────────────
    # Each entry: (locality_id, locality_or_factory)
    locality_specs: list[tuple[str, object]] = []

    for loc in OTHER_LOCALITIES:
        if loc == "uniform":
            locality_specs.append(("uniform", UniformLocality()))
        elif loc == "delta":
            locality_specs.append(("delta", DeltaLocality()))

    for bw_spec in MARGINAL_BANDWIDTHS:
        locality_id = f"marginal_{_bw_str(bw_spec)}"
        locality_specs.append((locality_id, _marginal_factory(bw_spec)))

    for kernel_type, bw_spec in product(KERNEL_TYPES, KERNEL_BANDWIDTHS):
        locality_id = f"{kernel_type}_{_bw_str(bw_spec)}"
        locality_specs.append((locality_id, _kernel_factory(kernel_type, bw_spec)))

    # ── Count total configurations ─────────────────────────────────────────
    dataset_params = list(
        product(RANDOM_SEEDS, N_SAMPLES, CORRELATIONS, DISTRIBUTIONS_X1, DISTRIBUTIONS_X2)
    )
    total = len(dataset_params) * len(locality_specs) * len(FEATURES) * len(K) * len(STATISTICS)
    print(f"Total configurations: {total}\n")

    runner = ValidationRunner()
    ran = 0
    skipped = 0

    for seed, n, corr, dist_x1, dist_x2 in dataset_params:
        asset = _make_dataset(n=n, corr=corr, dist_x1=dist_x1, dist_x2=dist_x2, seed=seed)
        pipeline = DatasetPipeline(asset, ClosedFormModelBuilder(_model)).fit()
        base_config = pipeline.base_configuration()

        feature_df = asset.feature_dataframe()
        all_feature_confs: dict[str, NumericalFeatureConfiguration] = {
            feat: NumericalFeatureConfiguration.from_default(dataset=feature_df, feature=feat)
            for feat in FEATURE_COLS
        }

        for (locality_id, locality_or_factory), feature_subset, k, stat in product(
            locality_specs, FEATURES, K, STATISTICS
        ):
            report_name = _report_filename(
                seed=seed,
                n=n,
                corr=corr,
                dist_x1=dist_x1,
                dist_x2=dist_x2,
                locality_id=locality_id,
                features=feature_subset,
                k=k,
                statistic=stat,
            )
            report_path = reports_dir / report_name

            if report_path.exists() and not args.force:
                skipped += 1
                continue

            feature_confs = [all_feature_confs[f] for f in feature_subset]
            config = ValidationConfiguration(
                base_configuration=base_config,
                locality=locality_or_factory,
                feature_configurations=feature_confs,
                k=k,
                statistic=stat,
            )

            reports = runner.run(config, verbose=False)
            reports[0].save(report_path)
            ran += 1
            print(f"[{ran + skipped}/{total}] saved: {report_name}")

    print(f"\nDone. ran={ran}  skipped={skipped}  total={ran + skipped}/{total}")


if __name__ == "__main__":
    main()
