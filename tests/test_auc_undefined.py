"""A perturbation the AUC metrics are undefined on must not zero the whole metric.

``compute_generic_auc`` has no value for a perturbation whose real DE table gives it
no significant genes (or makes every gene significant), since there is then no
positive/negative split for the labels to rank. It used to record ``float("nan")``
there. NaN is a float rather than a missing value, so it propagated: the aggregate
``mean`` and ``std`` for that metric became NaN while ``count`` still reported every
row, and ``score_agg_metrics`` maps NaN to 0.0.

The DE tables here are written out rather than computed from counts, so which
perturbation is undefined is structural and does not ride on an FDR threshold.
"""

import logging

import numpy as np
import polars as pl
import pytest

from cell_eval import MetricPipeline, initialize_de_comparison, score_agg_metrics

AUC_METRICS = ("pr_auc", "roc_auc")
SIG, NOT_SIG = 0.001, 0.9
N_GENES = 20
N_SIG = 5
PERTS = ("P0", "P1", "P2", "P3", "P4")
UNDEFINED_PERT = "P0"  # no significant genes in the *real* table


def _de_frame(significant_per_target: dict[str, int]) -> pl.DataFrame:
    rows = []
    for target, n_significant in significant_per_target.items():
        for idx in range(N_GENES):
            fdr = SIG if idx < n_significant else NOT_SIG
            lfc = 2.0 if fdr < 0.05 else 0.01
            rows.append(
                {
                    "target": target,
                    "feature": f"g{idx}",
                    "log2_fold_change": lfc,
                    "abs_log2_fold_change": abs(lfc),
                    "p_value": fdr,
                    "fdr": fdr,
                }
            )
    return pl.DataFrame(rows)


def _run(real_significant: dict[str, int]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Score a prediction that recovers the real significant genes imperfectly."""
    real = _de_frame(real_significant)
    # one extra gene called significant, so the AUCs are high but not 1.0
    pred = _de_frame(
        {p: min(n + 1, N_GENES) for p, n in real_significant.items()},
    )
    pipeline = MetricPipeline(profile=None)
    pipeline.add_metrics([*AUC_METRICS, "overlap_at_N"])
    pipeline.compute_de_metrics(initialize_de_comparison(real=real, pred=pred))
    return pipeline.get_results(), pipeline.get_agg_results()


@pytest.fixture(scope="module")
def mixed() -> tuple[pl.DataFrame, pl.DataFrame]:
    """One perturbation with no significant real genes, four with differing counts.

    The counts differ so the defined perturbations get different AUCs: a mean over
    identical values could not show *which* rows it covers. ``overlap_at_N`` is in
    the pipeline both as a control and to keep the undefined perturbation's row
    alive in the pivot - no metric covering it at all would drop the row entirely.
    """
    return _run({p: n for p, n in zip(PERTS, (0, 3, 5, 7, 9))})


def _stat(agg: pl.DataFrame, statistic: str, column: str) -> float | None:
    return agg.filter(pl.col("statistic") == statistic)[column][0]


def test_fixture_has_a_mix_of_defined_and_undefined(mixed) -> None:
    """Guard: the rest of this module is vacuous unless the mix is real."""
    results, _ = mixed
    for metric in AUC_METRICS:
        undefined = results.filter(pl.col(metric).is_null())["perturbation"].to_list()
        assert undefined == [UNDEFINED_PERT], f"{metric}: undefined for {undefined}"


def test_undefined_perturbation_is_null_not_nan(mixed) -> None:
    """Null is what the aggregate treats as missing; NaN is not."""
    results, _ = mixed
    for metric in AUC_METRICS:
        defined = results[metric].drop_nulls().to_numpy().astype(float)
        assert results[metric].null_count() == 1, metric
        assert not np.isnan(defined).any(), metric


def test_aggregate_mean_covers_the_defined_perturbations(mixed) -> None:
    """The reported mean is a real number, over the perturbations that have one."""
    results, agg = mixed
    for metric in AUC_METRICS:
        defined = results[metric].drop_nulls().to_numpy().astype(float)
        # the fixture varies the significant-gene count, so these really do differ
        assert defined.std() > 0.0, f"{metric}: fixture gave every row the same value"
        mean = _stat(agg, "mean", metric)
        assert mean is not None and np.isfinite(mean), metric
        assert mean == pytest.approx(float(defined.mean())), metric


def test_undefined_perturbations_are_counted_not_hidden(mixed) -> None:
    """count/null_count say how many perturbations the metric was defined on.

    Previously the summary claimed a complete set of observations - count on every
    row, null_count zero - while the mean was NaN.
    """
    results, agg = mixed
    for metric in AUC_METRICS:
        count = _stat(agg, "count", metric)
        null_count = _stat(agg, "null_count", metric)
        assert null_count is not None and null_count >= 1.0, metric
        assert count is not None
        assert count + null_count == pytest.approx(float(results.height)), metric


def test_a_metric_defined_everywhere_is_unaffected(mixed) -> None:
    """Control: a metric with a value for every perturbation still covers them all."""
    results, agg = mixed
    values = results["overlap_at_N"].to_numpy().astype(float)
    assert not np.isnan(values).any()
    assert _stat(agg, "null_count", "overlap_at_N") == pytest.approx(0.0)
    assert _stat(agg, "mean", "overlap_at_N") == pytest.approx(float(values.mean()))


def test_scored_against_a_baseline_the_metric_is_no_longer_zeroed(mixed) -> None:
    """The point of the change: the AUC metrics reach `avg_score` at their real value.

    These are best-value-ONE metrics, normalized as `(user - base) / (1 - base)`.
    With the aggregate poisoned to NaN this was mapped to 0.0 instead.

    The `mae` column is only here so both normalization groups are populated:
    `score_agg_metrics` raises `IndexError` on an empty float index array when every
    column is a best-value-ONE metric. That is independent of this change - it
    reproduces on an aggregate with no undefined values at all - and is what #248
    fixes.
    """
    _, agg = mixed
    agg = agg.with_columns(pl.lit(0.25).alias("mae"))
    weaker = agg.with_columns(
        pl.when(pl.col("statistic") == "mean")
        .then(pl.col(metric) * 0.5)
        .otherwise(pl.col(metric))
        .alias(metric)
        for metric in AUC_METRICS
    )
    scored = score_agg_metrics(results_user=agg, results_base=weaker)

    for metric in AUC_METRICS:
        value = scored.filter(pl.col("metric") == metric)["from_baseline"][0]
        assert np.isfinite(value) and value > 0.0, f"{metric} scored {value}"


def test_metric_undefined_everywhere_is_absent_and_warns(caplog) -> None:
    """Documented consequence: no perturbation defined means no column at all.

    This is what the other per-perturbation DE metrics already do. It is symmetric
    between a run and its baseline, because whether a perturbation is defined is
    decided by the *real* DE table, which both share. It is warned about, so the
    metric does not simply go missing from the results and from the score.
    """
    with caplog.at_level(logging.WARNING, logger="cell_eval._pipeline._runner"):
        results, agg = _run({p: 0 for p in PERTS})

    for metric in AUC_METRICS:
        assert metric not in results.columns, metric
        assert metric not in agg.columns, metric
        assert any(metric in record.message for record in caplog.records), (
            f"no warning naming {metric}"
        )
    assert "overlap_at_N" in results.columns
