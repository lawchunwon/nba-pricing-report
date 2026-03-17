from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import (
    BENCHMARK_COVERAGE_MANIFEST,
    BENCHMARK_DAY_MAE_CEILINGS,
    BENCHMARK_DATES,
    BENCHMARK_SPREAD_BIG_FAVORITE_MARKET_THRESHOLD,
    BENCHMARK_SPREAD_BIG_FAVORITE_MIN_IMPROVEMENT,
    BENCHMARK_SPREAD_BIG_FAVORITE_MIN_IMPROVEMENT_RATE,
    BENCHMARK_SPREAD_MAX_AVG_EDGE_ABS,
    BENCHMARK_SPREAD_MAX_MAE_REGRESSION,
    BENCHMARK_SPREAD_MAX_RAW_GT9_SHARE_DELTA,
    BENCHMARK_SCORED_MANIFEST,
    BENCHMARK_SPREAD_MIN_ACCURACY_AT_1P5,
    BENCHMARK_SPREAD_MIN_ACCURACY_AT_3P5,
    BENCHMARK_SPREAD_MIN_COUNT_AT_1P5,
    BENCHMARK_SPREAD_POSSESSION_MIN_SAMPLE,
    BENCHMARK_SPREAD_POSSESSION_THRESHOLD,
    BENCHMARK_SPREAD_POSSESSION_THRESHOLD_FALLBACK,
    BENCHMARK_TOTAL_BASELINE_SNAPSHOT,
    BENCHMARK_TOTAL_MAX_AVG_EDGE_ABS,
    BENCHMARK_TOTAL_MAX_OU_ACCURACY_DROP,
    BENCHMARK_TOTAL_MIN_MAE_IMPROVEMENT,
    DISAGREEMENT_THRESHOLDS,
    SPREAD_EDGE_DECAY_CAP,
    SPREAD_EDGE_DECAY_FACTOR,
    SPREAD_EDGE_DECAY_THRESHOLD,
    SPREAD_FAVORITE_COOLDOWN_THRESHOLD,
    SPREAD_FAVORITE_COOLDOWN_THRESHOLD_CANDIDATES,
    SPREAD_POSSESSION_PAINT_WEIGHT_CANDIDATES,
    SPREAD_POSSESSION_PAINT_WEIGHTS,
    SPREAD_STAGE_ONE_CAP,
    SPREAD_STAGE_ONE_FACTOR,
    SPREAD_STAGE_ONE_CAP_CANDIDATES,
    SPREAD_STAGE_ONE_FACTOR_CANDIDATES,
    SPREAD_STAGE_ONE_THRESHOLD,
    SPREAD_STAGE_ONE_THRESHOLD_CANDIDATES,
    SPREAD_EDGE_DECAY_FACTOR_CANDIDATES,
    SPREAD_TEAM_BASE_CAP_CANDIDATES,
    SPREAD_CAPS,
    TOTAL_COOLDOWN_CAP,
    TOTAL_COOLDOWN_FLAG_FACTOR,
    TOTAL_COOLDOWN_FLAG_FACTOR_CANDIDATES,
    TOTAL_COOLDOWN_UPLIFT_EXCESS_FACTOR,
    TOTAL_MARKET_SHRINKAGE_CANDIDATES,
    TOTAL_OFFSET_CAP,
    TOTAL_OFFSET_DEAD_ZONE,
    TOTAL_OFFSET_EXP_RATE,
    TOTAL_REGRESSION_CLIP,
    TOTAL_REGRESSION_FEATURE_ORDER,
    TOTAL_REGRESSION_HUBER_DELTA,
    TOTAL_REGRESSION_LARGE_ADJUSTMENT_THRESHOLD,
    TOTAL_REGRESSION_MODEL,
    TOTAL_REGRESSION_RIDGE,
    TOTAL_RESIDUALIZE_CORR_THRESHOLD,
    TOTAL_STABILITY_MAX_CHANGE,
)
from .spread_model import apply_market_spread_shrinkage, compute_favorite_cooldown_adjustment


KEY_COLUMNS = ["game_date", "away_team", "home_team"]
BASELINE_CONTEXT_COLUMNS = ["expected_pace", "expected_combined_efficiency", "total_environment_uplift"]
TOTAL_MAIN_FEATURES = [
    "total_opponent_defense_context",
    "total_b2b_context",
    "total_recent_scoring_context",
    "total_recent_points_allowed_context",
]
TOTAL_INTERACTION_FEATURE = "total_defense_scoring_interaction_context"
REQUIRED_COMPARISON_COLUMNS = {
    "fair_total_raw",
    "fair_total",
    "fair_total_pre_feature",
    "fair_total_pre_offset",
    "total_feature_adjustment",
    "total_uplift_cooldown_adjustment",
    "total_regression_feature_adjustment",
    "total_base_offset",
    "total_market_shrinkage",
    "total_environment_uplift",
    "total_opponent_defense_context",
    "total_b2b_context",
    "total_recent_scoring_context",
    "total_recent_points_allowed_context",
    "total_defense_scoring_interaction_context",
    "total_recent_window_weight",
    "total_large_adjustment_flag",
    "total_cooldown_flag_count",
    "market_total_close",
    "actual_total",
    "fair_spread_home_raw",
    "spread_extreme_gap_adjustment",
    "spread_favorite_cooldown",
    "spread_team_base_raw",
    "spread_team_base",
    "spread_injury_rotation",
    "spread_schedule",
    "spread_matchup",
    "spread_possession_paint_raw",
    "spread_oreb_matchup_adv",
    "spread_rebound_control_edge",
    "spread_ball_security_edge",
    "spread_turnover_pressure_edge",
    "spread_paint_pressure_edge",
    "spread_possession_paint",
    "spread_recent_form",
    "fair_spread_home",
    "market_implied_spread_home_close",
    "actual_home_margin",
    "spread_edge_vs_close_adjusted",
    "spread_pick_result_vs_close_adjusted",
}


def generate_benchmark_review_artifacts(output_dir: Path) -> tuple[tuple[Path, Path, Path] | None, list[str]]:
    coverage_frame, scored_frame, warnings = build_benchmark_frames(output_dir)
    expected_coverage = len(_load_manifest(BENCHMARK_COVERAGE_MANIFEST))
    expected_scored = len(_load_manifest(BENCHMARK_SCORED_MANIFEST))
    if len(coverage_frame) < expected_coverage or len(scored_frame) < expected_scored:
        warnings.append(
            f"Benchmark artifacts skipped because only {len(coverage_frame)}/{expected_coverage} coverage rows and "
            f"{len(scored_frame)}/{expected_scored} scored rows were available."
        )
        return None, warnings

    total_selection = select_total_vnext_configuration(scored_frame)
    spread_selection = select_spread_vnext_configuration(scored_frame)
    spread_sensitivity = analyze_spread_stage2_sensitivity(scored_frame, spread_selection)
    report_path = output_dir.parent / "nba_vnext_benchmark_2026_03_10_to_2026_03_13_zh.md"
    spread_stage2_report_path = output_dir.parent / "nba_vnext_spread_stage2_review_2026_03_10_to_2026_03_13_zh.md"
    csv_path = output_dir / "nba_vnext_benchmark_2026-03-10_to_2026-03-13_scored.csv"
    json_path = output_dir / "nba_vnext_benchmark_2026-03-10_to_2026-03-13_scored.json"

    enriched_frame = total_selection["evaluated_frame"].merge(
        spread_selection["evaluated_frame"][
            KEY_COLUMNS
            + [
                "candidate_fair_spread_home_raw",
                "candidate_fair_spread_home",
                "candidate_spread_team_base",
                "candidate_spread_possession_paint_raw",
                "candidate_spread_possession_paint",
                "candidate_spread_market_shrinkage",
                "candidate_spread_edge_decay",
                "candidate_spread_flip_guard_applied",
                "candidate_spread_flip_guard_stage",
                "candidate_spread_edge_vs_close",
                "candidate_spread_pick_result_vs_close",
                "candidate_spread_abs_error",
            ]
        ],
        on=KEY_COLUMNS,
        how="left",
    )
    enriched_frame.to_csv(csv_path, index=False)
    json_path.write_text(enriched_frame.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(
        _render_benchmark_report(coverage_frame, scored_frame, total_selection, spread_selection),
        encoding="utf-8",
    )
    spread_stage2_report_path.write_text(
        _render_spread_stage2_report(scored_frame, spread_selection, spread_sensitivity),
        encoding="utf-8",
    )
    return (csv_path, json_path, report_path), warnings


def build_benchmark_frames(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    warnings: list[str] = []
    coverage_manifest = _load_manifest(BENCHMARK_COVERAGE_MANIFEST)
    scored_manifest = _load_manifest(BENCHMARK_SCORED_MANIFEST)

    pricing_frames: list[pd.DataFrame] = []
    comparison_frames: list[pd.DataFrame] = []
    for game_date in BENCHMARK_DATES:
        pricing_path = output_dir / f"nba_pricing_{game_date}.csv"
        comparison_path = output_dir / f"nba_market_comparison_{game_date}.csv"
        if pricing_path.exists():
            frame = pd.read_csv(pricing_path)
            frame["report_date"] = game_date
            pricing_frames.append(frame)
        else:
            warnings.append(f"Missing pricing CSV for benchmark date {game_date}.")
        if comparison_path.exists():
            frame = pd.read_csv(comparison_path)
            missing_columns = REQUIRED_COMPARISON_COLUMNS.difference(frame.columns)
            if missing_columns:
                warnings.append(
                    f"Comparison CSV for {game_date} is stale for benchmark use; missing columns: {', '.join(sorted(missing_columns))}."
                )
                continue
            frame["report_date"] = game_date
            comparison_frames.append(frame)
        else:
            warnings.append(f"Missing comparison CSV for benchmark date {game_date}.")

    coverage_frame = pd.concat(pricing_frames, ignore_index=True) if pricing_frames else pd.DataFrame()
    scored_frame = pd.concat(comparison_frames, ignore_index=True) if comparison_frames else pd.DataFrame()
    if not coverage_frame.empty:
        coverage_frame = coverage_frame.merge(coverage_manifest.assign(expected_coverage=True), on=KEY_COLUMNS, how="inner")
    if not scored_frame.empty:
        scored_frame = scored_frame.merge(scored_manifest.assign(expected_scored=True), on=KEY_COLUMNS, how="inner")
    return coverage_frame, scored_frame, warnings


def select_total_vnext_configuration(scored_frame: pd.DataFrame) -> dict[str, Any]:
    sweep_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for flag_coef in TOTAL_COOLDOWN_FLAG_FACTOR_CANDIDATES:
        regression_model = fit_total_regression_model(scored_frame, flag_coef=flag_coef)
        evaluated = evaluate_total_candidate(scored_frame, regression_model, flag_coef=flag_coef, shrink_factor=0.0)
        candidate = {
            "flag_coef": flag_coef,
            "regression_model": regression_model,
            "evaluated_frame": evaluated["frame"],
            "mae": evaluated["mae"],
            "rmse": evaluated["rmse"],
            "avg_edge_total": evaluated["avg_edge_total"],
            "over35_count": evaluated["over35_count"],
            "over30_count": evaluated["over30_count"],
            "offset_trigger_rate": evaluated["offset_trigger_rate"],
            "avg_total_base_offset": evaluated["avg_total_base_offset"],
            "day_mae": evaluated["day_mae"],
            "ou_bucket_2p5": evaluated["ou_bucket_2p5"],
        }
        sweep_rows.append(
            {
                "flag_coef": round(flag_coef, 2),
                "mae": round(evaluated["mae"], 4),
                "avg_edge_total": round(evaluated["avg_edge_total"], 4),
                "over35_count": evaluated["over35_count"],
                "over30_count": evaluated["over30_count"],
            }
        )
        candidates.append(candidate)

    selected = min(
        candidates,
        key=lambda item: (item["mae"], item["over35_count"], abs(item["avg_edge_total"]), item["flag_coef"]),
    )
    total_shrinkage = select_total_shrinkage_candidate(selected["evaluated_frame"])
    selected["cooldown_sweep"] = sweep_rows
    selected["market_shrink_selection"] = total_shrinkage

    final_factor = total_shrinkage["factor"]
    final_evaluated = evaluate_total_candidate(
        scored_frame,
        selected["regression_model"],
        flag_coef=selected["flag_coef"],
        shrink_factor=final_factor,
    )
    selected["evaluated_frame"] = final_evaluated["frame"]
    selected["final_mae"] = final_evaluated["mae"]
    selected["final_rmse"] = final_evaluated["rmse"]
    selected["final_avg_edge_total"] = final_evaluated["avg_edge_total"]
    selected["final_day_mae"] = final_evaluated["day_mae"]
    selected["final_ou_bucket_2p5"] = final_evaluated["ou_bucket_2p5"]
    return selected


def fit_total_regression_model(scored_frame: pd.DataFrame, *, flag_coef: float) -> dict[str, Any]:
    cooldown_adjustment = _compute_cooldown_adjustment_array(scored_frame, flag_coef)
    target = (
        _numeric_series(scored_frame, "actual_total")
        - _numeric_series(scored_frame, "fair_total_pre_feature")
        - cooldown_adjustment
    )
    prepared = _prepare_total_feature_design(scored_frame)
    accepted_features = TOTAL_MAIN_FEATURES + [TOTAL_INTERACTION_FEATURE]

    while True:
        fitted = _fit_huber_model(
            prepared["features"],
            target,
            accepted_features,
        )
        stability = _check_feature_stability(
            prepared["features"],
            target,
            accepted_features,
            fitted,
        )
        if stability["stable"]:
            return {
                "intercept": round(float(fitted["intercept"]), 6),
                "coefficients": {name: round(float(value), 6) for name, value in fitted["coefficients"].items()},
                "means": {name: round(float(value), 6) for name, value in fitted["means"].items()},
                "stds": {name: round(float(value), 6) for name, value in fitted["stds"].items()},
                "residualization": prepared["residualization"],
                "accepted_features": list(accepted_features),
                "interaction_included": TOTAL_INTERACTION_FEATURE in accepted_features,
                "correlations": prepared["correlations"],
                "residualized_features": prepared["residualized_features"],
                "stability_rows": stability["rows"],
            }

        if stability["interaction_unstable"] and TOTAL_INTERACTION_FEATURE in accepted_features:
            accepted_features = [name for name in accepted_features if name != TOTAL_INTERACTION_FEATURE]
            continue

        unstable_main = [name for name in stability["unstable_features"] if name in TOTAL_MAIN_FEATURES]
        if unstable_main:
            accepted_features = [name for name in accepted_features if name not in unstable_main]
            if not accepted_features:
                return {
                    "intercept": 0.0,
                    "coefficients": {name: 0.0 for name in TOTAL_REGRESSION_FEATURE_ORDER},
                    "means": {name: 0.0 for name in TOTAL_REGRESSION_FEATURE_ORDER},
                    "stds": {name: 1.0 for name in TOTAL_REGRESSION_FEATURE_ORDER},
                    "residualization": prepared["residualization"],
                    "accepted_features": [],
                    "interaction_included": False,
                    "correlations": prepared["correlations"],
                    "residualized_features": prepared["residualized_features"],
                    "stability_rows": stability["rows"],
                }
            continue

        return {
            "intercept": round(float(fitted["intercept"]), 6),
            "coefficients": {name: round(float(value), 6) for name, value in fitted["coefficients"].items()},
            "means": {name: round(float(value), 6) for name, value in fitted["means"].items()},
            "stds": {name: round(float(value), 6) for name, value in fitted["stds"].items()},
            "residualization": prepared["residualization"],
            "accepted_features": list(accepted_features),
            "interaction_included": TOTAL_INTERACTION_FEATURE in accepted_features,
            "correlations": prepared["correlations"],
            "residualized_features": prepared["residualized_features"],
            "stability_rows": stability["rows"],
        }


def evaluate_total_candidate(
    scored_frame: pd.DataFrame,
    regression_model: dict[str, Any],
    *,
    flag_coef: float,
    shrink_factor: float,
) -> dict[str, Any]:
    frame = scored_frame.copy()
    cooldown = _compute_cooldown_adjustment_array(frame, flag_coef)
    regression = _apply_regression_model_to_frame(frame, regression_model)
    feature_adjustment = cooldown + regression
    fair_total_pre_offset = _numeric_series(frame, "fair_total_pre_feature") + feature_adjustment
    market_total = _numeric_series(frame, "market_total_close")
    base_offset = np.array(
        [
            compute_dead_zone_total_offset(pre_offset, close_total)
            for pre_offset, close_total in zip(fair_total_pre_offset, market_total)
        ],
        dtype=float,
    )
    fair_total_raw = fair_total_pre_offset + base_offset
    total_market_shrinkage = shrink_factor * (market_total - fair_total_raw)
    fair_total = fair_total_raw + total_market_shrinkage
    actual_total = _numeric_series(frame, "actual_total")
    edge = fair_total - market_total

    frame["candidate_total_uplift_cooldown_adjustment"] = cooldown
    frame["candidate_total_regression_feature_adjustment"] = regression
    frame["candidate_total_feature_adjustment"] = feature_adjustment
    frame["candidate_total_base_offset"] = base_offset
    frame["candidate_total_market_shrinkage"] = total_market_shrinkage
    frame["candidate_fair_total_raw"] = fair_total_raw
    frame["candidate_fair_total"] = fair_total
    frame["candidate_total_large_adjustment_flag"] = np.abs(regression) > TOTAL_REGRESSION_LARGE_ADJUSTMENT_THRESHOLD
    frame["candidate_total_error"] = fair_total - actual_total
    frame["candidate_total_abs_error"] = np.abs(frame["candidate_total_error"])
    frame["candidate_total_edge_vs_close"] = edge

    return {
        "frame": frame,
        "mae": _mae(actual_total, fair_total),
        "rmse": _rmse(actual_total, fair_total),
        "avg_edge_total": float(np.mean(edge)),
        "over35_count": int(np.sum(np.abs(fair_total - actual_total) > 35.0)),
        "over30_count": int(np.sum(np.abs(fair_total - actual_total) > 30.0)),
        "offset_trigger_rate": float(np.mean(base_offset > 0.0)),
        "avg_total_base_offset": float(np.mean(base_offset)),
        "day_mae": _day_mae(frame["game_date"], actual_total, fair_total, "total"),
        "ou_bucket_2p5": _bucket_stats(edge, actual_total, market_total, 2.5),
    }


def select_spread_vnext_configuration(scored_frame: pd.DataFrame) -> dict[str, Any]:
    sweep_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    baseline_candidate: dict[str, Any] | None = None
    possession_threshold = _select_spread_possession_threshold(scored_frame)

    for team_base_cap, favorite_threshold, stage_one_threshold, stage_one_factor, stage_one_cap, stage_two_factor in itertools.product(
        SPREAD_TEAM_BASE_CAP_CANDIDATES,
        SPREAD_FAVORITE_COOLDOWN_THRESHOLD_CANDIDATES,
        SPREAD_STAGE_ONE_THRESHOLD_CANDIDATES,
        SPREAD_STAGE_ONE_FACTOR_CANDIDATES,
        SPREAD_STAGE_ONE_CAP_CANDIDATES,
        SPREAD_EDGE_DECAY_FACTOR_CANDIDATES,
    ):
        evaluated = evaluate_spread_candidate(
            scored_frame,
            team_base_cap=team_base_cap,
            favorite_threshold=favorite_threshold,
            stage_one_threshold=stage_one_threshold,
            stage_one_factor=stage_one_factor,
            stage_one_cap=stage_one_cap,
            stage_two_factor=stage_two_factor,
            possession_threshold=possession_threshold,
        )
        candidate = {
            "team_base_cap": team_base_cap,
            "favorite_threshold": favorite_threshold,
            "stage_one_threshold": stage_one_threshold,
            "stage_one_factor": stage_one_factor,
            "stage_one_cap": stage_one_cap,
            "stage_two_factor": stage_two_factor,
            "evaluated_frame": evaluated["frame"],
            "mae": evaluated["mae"],
            "rmse": evaluated["rmse"],
            "avg_edge_spread": evaluated["avg_edge_spread"],
            "bucket_1p5": evaluated["bucket_1p5"],
            "bucket_3p5": evaluated["bucket_3p5"],
            "day_mae": evaluated["day_mae"],
            "harmful_flip_count": evaluated["harmful_flip_count"],
            "big_favorite": evaluated["big_favorite"],
            "possession_slice": evaluated["possession_slice"],
            "raw_gt9_share": evaluated["raw_gt9_share"],
            "possession_threshold": possession_threshold,
        }
        sweep_rows.append(
            {
                "team_base_cap": team_base_cap,
                "favorite_threshold": favorite_threshold,
                "stage_one_threshold": stage_one_threshold,
                "stage_one_factor": stage_one_factor,
                "stage_one_cap": stage_one_cap,
                "stage_two_factor": stage_two_factor,
                "mae": round(evaluated["mae"], 4),
                "big_favorite_mae": None if evaluated["big_favorite"]["mae"] is None else round(evaluated["big_favorite"]["mae"], 4),
                "harmful_flip_count": evaluated["harmful_flip_count"],
            }
        )
        candidates.append(candidate)
        if (
            team_base_cap == SPREAD_CAPS["team_base"]
            and favorite_threshold == SPREAD_FAVORITE_COOLDOWN_THRESHOLD
            and stage_one_threshold == SPREAD_STAGE_ONE_THRESHOLD
            and stage_one_factor == SPREAD_STAGE_ONE_FACTOR
            and stage_one_cap == SPREAD_STAGE_ONE_CAP
            and stage_two_factor == SPREAD_EDGE_DECAY_FACTOR
        ):
            baseline_candidate = candidate

    assert baseline_candidate is not None
    baseline_big_favorite_mae = baseline_candidate["big_favorite"]["mae"]
    viable = [
        candidate
        for candidate in candidates
        if _spread_candidate_is_viable(candidate, baseline_candidate, baseline_big_favorite_mae)
    ]

    selected = min(
        viable,
        key=lambda item: (
            item["harmful_flip_count"],
            float("inf") if item["big_favorite"]["mae"] is None else item["big_favorite"]["mae"],
            item["mae"],
            abs(item["avg_edge_spread"]),
            item["team_base_cap"],
            item["favorite_threshold"],
            item["stage_one_threshold"],
            item["stage_one_factor"],
            item["stage_one_cap"],
            item["stage_two_factor"],
        ),
    )
    selected["candidates"] = candidates
    selected["sweep_rows"] = sweep_rows
    selected["baseline"] = baseline_candidate
    return selected


def select_spread_parameters(scored_frame: pd.DataFrame) -> dict[str, Any]:
    return select_spread_vnext_configuration(scored_frame)


def evaluate_spread_candidate(
    scored_frame: pd.DataFrame,
    *,
    team_base_cap: float,
    favorite_threshold: float,
    stage_one_threshold: float,
    stage_one_factor: float,
    stage_one_cap: float,
    stage_two_factor: float,
    possession_threshold: float,
    possession_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    frame = scored_frame.copy()
    market_close = _numeric_series(frame, "market_implied_spread_home_close")
    actual = _numeric_series(frame, "actual_home_margin")

    candidate_fair_raw = np.zeros(len(frame), dtype=float)
    candidate_spread = np.zeros(len(frame), dtype=float)
    candidate_shrinkage = np.zeros(len(frame), dtype=float)
    candidate_edge_decay = np.zeros(len(frame), dtype=float)
    candidate_flip_guard_applied = np.zeros(len(frame), dtype=bool)
    candidate_flip_guard_stage = np.zeros(len(frame), dtype=int)
    candidate_team_base = _clip_abs_array(_numeric_series(frame, "spread_team_base_raw"), team_base_cap)
    if possession_weights is None:
        possession_weights = SPREAD_POSSESSION_PAINT_WEIGHTS
    candidate_possession_raw = (
        possession_weights["oreb_matchup_adv"] * _numeric_series(frame, "spread_oreb_matchup_adv")
        + possession_weights["rebound_control_edge"] * _numeric_series(frame, "spread_rebound_control_edge")
        + possession_weights["ball_security_edge"] * _numeric_series(frame, "spread_ball_security_edge")
        + possession_weights["turnover_pressure_edge"] * _numeric_series(frame, "spread_turnover_pressure_edge")
        + possession_weights["paint_pressure_edge"] * _numeric_series(frame, "spread_paint_pressure_edge")
    )
    possession_values = _clip_abs_array(candidate_possession_raw, SPREAD_CAPS["possession_paint"])
    injury_values = _numeric_series(frame, "spread_injury_rotation")
    raw_sum = (
        candidate_team_base
        + injury_values
        + _numeric_series(frame, "spread_schedule")
        + _numeric_series(frame, "spread_matchup")
        + possession_values
        + _numeric_series(frame, "spread_recent_form")
    )

    for idx in range(len(frame)):
        candidate_fair_raw[idx] = raw_sum[idx] + compute_favorite_cooldown_adjustment(
            raw_sum[idx],
            spread_possession_paint=possession_values[idx],
            spread_injury_rotation=injury_values[idx],
            threshold=favorite_threshold,
        )
        adjusted = apply_market_spread_shrinkage(
            candidate_fair_raw[idx],
            market_close[idx],
            spread_team_base=candidate_team_base[idx],
            threshold=stage_one_threshold,
            factor=stage_one_factor,
            cap=stage_one_cap,
            decay_threshold=SPREAD_EDGE_DECAY_THRESHOLD,
            decay_factor=stage_two_factor,
            decay_cap=SPREAD_EDGE_DECAY_CAP,
        )
        candidate_spread[idx] = float(adjusted["fair_spread_home"])
        candidate_shrinkage[idx] = float(adjusted["spread_market_shrinkage"])
        candidate_edge_decay[idx] = float(adjusted["spread_edge_decay"])
        candidate_flip_guard_applied[idx] = bool(adjusted["spread_flip_guard_applied"])
        candidate_flip_guard_stage[idx] = int(adjusted["spread_flip_guard_stage"])

    edge = candidate_spread - market_close
    harmful_flip_mask = (
        np.abs(candidate_fair_raw) >= 1.5
    ) & (_sign_array(candidate_fair_raw) != 0.0) & (_sign_array(candidate_spread) != 0.0) & (_sign_array(candidate_fair_raw) != _sign_array(candidate_spread))

    frame["candidate_fair_spread_home_raw"] = candidate_fair_raw
    frame["candidate_fair_spread_home"] = candidate_spread
    frame["candidate_spread_team_base"] = candidate_team_base
    frame["candidate_spread_possession_paint_raw"] = candidate_possession_raw
    frame["candidate_spread_possession_paint"] = possession_values
    frame["candidate_spread_market_shrinkage"] = candidate_shrinkage
    frame["candidate_spread_edge_decay"] = candidate_edge_decay
    frame["candidate_spread_flip_guard_applied"] = candidate_flip_guard_applied
    frame["candidate_spread_flip_guard_stage"] = candidate_flip_guard_stage
    frame["candidate_spread_edge_vs_close"] = edge
    frame["candidate_spread_pick_result_vs_close"] = _spread_pick_result_array(edge, actual, market_close)
    frame["candidate_spread_abs_error"] = np.abs(candidate_spread - actual)

    return {
        "frame": frame,
        "mae": _mae(actual, candidate_spread),
        "rmse": _rmse(actual, candidate_spread),
        "avg_edge_spread": float(np.mean(edge)),
        "bucket_1p5": _bucket_stats(edge, actual, market_close, 1.5),
        "bucket_3p5": _bucket_stats(edge, actual, market_close, 3.5),
        "day_mae": _day_mae(frame["game_date"], actual, candidate_spread, "spread"),
        "harmful_flip_count": int(np.sum(harmful_flip_mask)),
        "big_favorite": _spread_slice_summary(
            candidate_spread,
            actual,
            market_close,
            np.abs(market_close) >= BENCHMARK_SPREAD_BIG_FAVORITE_MARKET_THRESHOLD,
        ),
        "possession_slice": _spread_slice_summary(
            candidate_spread,
            actual,
            market_close,
            np.abs(possession_values) >= possession_threshold,
        ),
        "raw_gt9_share": float(np.mean(np.abs(candidate_fair_raw) > 9.0)),
    }


def analyze_spread_stage2_sensitivity(
    scored_frame: pd.DataFrame,
    spread_selection: dict[str, Any],
) -> dict[str, Any]:
    base_kwargs = {
        "team_base_cap": float(spread_selection["team_base_cap"]),
        "favorite_threshold": float(spread_selection["favorite_threshold"]),
        "stage_one_threshold": float(spread_selection["stage_one_threshold"]),
        "stage_one_factor": float(spread_selection["stage_one_factor"]),
        "stage_one_cap": float(spread_selection["stage_one_cap"]),
        "stage_two_factor": float(spread_selection["stage_two_factor"]),
        "possession_threshold": float(spread_selection["possession_threshold"]),
    }
    baseline = evaluate_spread_candidate(
        scored_frame,
        possession_weights=dict(SPREAD_POSSESSION_PAINT_WEIGHTS),
        **base_kwargs,
    )
    baseline_metrics = _spread_stage2_row(
        label="baseline",
        dimension="baseline",
        value="current",
        evaluated=baseline,
        baseline_mae=float(baseline["mae"]),
        baseline_big_favorite_mae=baseline["big_favorite"]["mae"],
        team_base_cap=base_kwargs["team_base_cap"],
        favorite_threshold=base_kwargs["favorite_threshold"],
        possession_weights=dict(SPREAD_POSSESSION_PAINT_WEIGHTS),
        baseline_candidate=spread_selection,
    )

    team_base_rows: list[dict[str, Any]] = []
    for team_base_cap in SPREAD_TEAM_BASE_CAP_CANDIDATES:
        evaluated = evaluate_spread_candidate(
            scored_frame,
            team_base_cap=team_base_cap,
            favorite_threshold=base_kwargs["favorite_threshold"],
            stage_one_threshold=base_kwargs["stage_one_threshold"],
            stage_one_factor=base_kwargs["stage_one_factor"],
            stage_one_cap=base_kwargs["stage_one_cap"],
            stage_two_factor=base_kwargs["stage_two_factor"],
            possession_threshold=base_kwargs["possession_threshold"],
            possession_weights=dict(SPREAD_POSSESSION_PAINT_WEIGHTS),
        )
        team_base_rows.append(
            _spread_stage2_row(
                label=f"team_base_cap={team_base_cap:.1f}",
                dimension="team_base_cap",
                value=f"{team_base_cap:.1f}",
                evaluated=evaluated,
                baseline_mae=baseline_metrics["mae"],
                baseline_big_favorite_mae=baseline_metrics["big_favorite_mae"],
                team_base_cap=team_base_cap,
                favorite_threshold=base_kwargs["favorite_threshold"],
                possession_weights=dict(SPREAD_POSSESSION_PAINT_WEIGHTS),
                baseline_candidate=spread_selection,
            )
        )

    favorite_rows: list[dict[str, Any]] = []
    for favorite_threshold in SPREAD_FAVORITE_COOLDOWN_THRESHOLD_CANDIDATES:
        evaluated = evaluate_spread_candidate(
            scored_frame,
            team_base_cap=base_kwargs["team_base_cap"],
            favorite_threshold=favorite_threshold,
            stage_one_threshold=base_kwargs["stage_one_threshold"],
            stage_one_factor=base_kwargs["stage_one_factor"],
            stage_one_cap=base_kwargs["stage_one_cap"],
            stage_two_factor=base_kwargs["stage_two_factor"],
            possession_threshold=base_kwargs["possession_threshold"],
            possession_weights=dict(SPREAD_POSSESSION_PAINT_WEIGHTS),
        )
        favorite_rows.append(
            _spread_stage2_row(
                label=f"favorite_threshold={favorite_threshold:.1f}",
                dimension="favorite_threshold",
                value=f"{favorite_threshold:.1f}",
                evaluated=evaluated,
                baseline_mae=baseline_metrics["mae"],
                baseline_big_favorite_mae=baseline_metrics["big_favorite_mae"],
                team_base_cap=base_kwargs["team_base_cap"],
                favorite_threshold=favorite_threshold,
                possession_weights=dict(SPREAD_POSSESSION_PAINT_WEIGHTS),
                baseline_candidate=spread_selection,
            )
        )

    weight_rows: list[dict[str, Any]] = []
    for weight_name, candidates in SPREAD_POSSESSION_PAINT_WEIGHT_CANDIDATES.items():
        for value in candidates:
            weights = dict(SPREAD_POSSESSION_PAINT_WEIGHTS)
            weights[weight_name] = float(value)
            evaluated = evaluate_spread_candidate(
                scored_frame,
                team_base_cap=base_kwargs["team_base_cap"],
                favorite_threshold=base_kwargs["favorite_threshold"],
                stage_one_threshold=base_kwargs["stage_one_threshold"],
                stage_one_factor=base_kwargs["stage_one_factor"],
                stage_one_cap=base_kwargs["stage_one_cap"],
                stage_two_factor=base_kwargs["stage_two_factor"],
                possession_threshold=base_kwargs["possession_threshold"],
                possession_weights=weights,
            )
            weight_rows.append(
                _spread_stage2_row(
                    label=f"{weight_name}={value:.1f}",
                    dimension=weight_name,
                    value=f"{value:.1f}",
                    evaluated=evaluated,
                    baseline_mae=baseline_metrics["mae"],
                    baseline_big_favorite_mae=baseline_metrics["big_favorite_mae"],
                    team_base_cap=base_kwargs["team_base_cap"],
                    favorite_threshold=base_kwargs["favorite_threshold"],
                    possession_weights=weights,
                    baseline_candidate=spread_selection,
                )
            )

    viable_weights = [
        row
        for row in weight_rows
        if row["viable"] and ((abs(row["mae_delta"]) > 1e-9) or (abs(row["big_favorite_delta"] or 0.0) > 1e-9))
    ]
    recommended = None
    if viable_weights:
        recommended = min(
            viable_weights,
            key=lambda row: (
                float("inf") if row["big_favorite_mae"] is None else row["big_favorite_mae"],
                row["mae"],
                abs(row["avg_edge_spread"]),
                row["dimension"],
                row["value"],
            ),
        )

    return {
        "baseline": baseline_metrics,
        "team_base_rows": team_base_rows,
        "favorite_rows": favorite_rows,
        "weight_rows": weight_rows,
        "recommended": recommended,
    }


def _spread_stage2_row(
    *,
    label: str,
    dimension: str,
    value: str,
    evaluated: dict[str, Any],
    baseline_mae: float,
    baseline_big_favorite_mae: float | None,
    team_base_cap: float,
    favorite_threshold: float,
    possession_weights: dict[str, float],
    baseline_candidate: dict[str, Any],
) -> dict[str, Any]:
    row = {
        "label": label,
        "dimension": dimension,
        "value": value,
        "team_base_cap": team_base_cap,
        "favorite_threshold": favorite_threshold,
        "mae": float(evaluated["mae"]),
        "mae_delta": float(baseline_mae - evaluated["mae"]),
        "avg_edge_spread": float(evaluated["avg_edge_spread"]),
        "harmful_flip_count": int(evaluated["harmful_flip_count"]),
        "raw_gt9_share": float(evaluated["raw_gt9_share"]),
        "ats_1p5_count": int(evaluated["bucket_1p5"]["count"]),
        "ats_1p5_accuracy": evaluated["bucket_1p5"]["accuracy"],
        "ats_3p5_accuracy": evaluated["bucket_3p5"]["accuracy"],
        "big_favorite_mae": evaluated["big_favorite"]["mae"],
        "big_favorite_delta": None if baseline_big_favorite_mae is None or evaluated["big_favorite"]["mae"] is None else float(baseline_big_favorite_mae - evaluated["big_favorite"]["mae"]),
        "possession_mae": evaluated["possession_slice"]["mae"],
        "oreb_weight": float(possession_weights["oreb_matchup_adv"]),
        "reb_weight": float(possession_weights["rebound_control_edge"]),
        "ball_security_weight": float(possession_weights["ball_security_edge"]),
        "turnover_pressure_weight": float(possession_weights["turnover_pressure_edge"]),
        "paint_weight": float(possession_weights["paint_pressure_edge"]),
    }
    row["viable"] = _spread_candidate_is_viable(
        {
            "mae": row["mae"],
            "avg_edge_spread": row["avg_edge_spread"],
            "harmful_flip_count": row["harmful_flip_count"],
            "raw_gt9_share": row["raw_gt9_share"],
            "bucket_1p5": {"count": row["ats_1p5_count"], "accuracy": row["ats_1p5_accuracy"]},
            "bucket_3p5": {"accuracy": row["ats_3p5_accuracy"]},
            "day_mae": evaluated["day_mae"],
            "big_favorite": {"mae": row["big_favorite_mae"]},
        },
        baseline_candidate,
        baseline_candidate["big_favorite"]["mae"],
    )
    return row


def _spread_candidate_is_viable(
    candidate: dict[str, Any],
    baseline_candidate: dict[str, Any],
    baseline_big_favorite_mae: float | None,
) -> bool:
    if candidate is baseline_candidate or (
        abs(float(candidate["mae"]) - float(baseline_candidate["mae"])) < 1e-9
        and abs(float(candidate["avg_edge_spread"]) - float(baseline_candidate["avg_edge_spread"])) < 1e-9
        and int(candidate["harmful_flip_count"]) == int(baseline_candidate["harmful_flip_count"])
        and abs(float(candidate["raw_gt9_share"]) - float(baseline_candidate["raw_gt9_share"])) < 1e-9
        and (candidate["big_favorite"]["mae"] == baseline_candidate["big_favorite"]["mae"])
    ):
        return True
    mae_ok = candidate["mae"] <= baseline_candidate["mae"] + BENCHMARK_SPREAD_MAX_MAE_REGRESSION
    edge_ok = abs(candidate["avg_edge_spread"]) <= BENCHMARK_SPREAD_MAX_AVG_EDGE_ABS
    flips_ok = candidate["harmful_flip_count"] == 0
    raw_share_ok = candidate["raw_gt9_share"] <= baseline_candidate["raw_gt9_share"] + BENCHMARK_SPREAD_MAX_RAW_GT9_SHARE_DELTA
    ats_ok = (
        candidate["bucket_1p5"]["count"] >= BENCHMARK_SPREAD_MIN_COUNT_AT_1P5
        and ((candidate["bucket_1p5"]["accuracy"] or 0.0) >= BENCHMARK_SPREAD_MIN_ACCURACY_AT_1P5)
        and ((candidate["bucket_3p5"]["accuracy"] or 0.0) >= BENCHMARK_SPREAD_MIN_ACCURACY_AT_3P5)
    )
    day_ok = not candidate["day_mae"]["violations"]
    big_favorite_ok = True
    if baseline_big_favorite_mae is not None and candidate["big_favorite"]["mae"] is not None:
        improvement_abs = baseline_big_favorite_mae - candidate["big_favorite"]["mae"]
        improvement_threshold = max(
            BENCHMARK_SPREAD_BIG_FAVORITE_MIN_IMPROVEMENT,
            BENCHMARK_SPREAD_BIG_FAVORITE_MIN_IMPROVEMENT_RATE * baseline_big_favorite_mae,
        )
        big_favorite_ok = improvement_abs >= improvement_threshold
    return mae_ok and edge_ok and flips_ok and raw_share_ok and ats_ok and day_ok and big_favorite_ok


def select_total_shrinkage_candidate(scored_frame: pd.DataFrame) -> dict[str, Any]:
    fair_total_raw = _numeric_series(scored_frame, "candidate_fair_total_raw")
    market_total = _numeric_series(scored_frame, "market_total_close")
    actual_total = _numeric_series(scored_frame, "actual_total")
    baseline_bucket = None
    candidates: list[dict[str, Any]] = []
    for factor in TOTAL_MARKET_SHRINKAGE_CANDIDATES:
        final_total = fair_total_raw + factor * (market_total - fair_total_raw)
        edge = final_total - market_total
        bucket = _bucket_stats(edge, actual_total, market_total, 2.5)
        candidate = {
            "factor": factor,
            "mae": round(_mae(actual_total, final_total), 4),
            "rmse": round(_rmse(actual_total, final_total), 4),
            "avg_edge_total": round(float(np.mean(edge)), 4),
            "bucket_2p5": bucket,
            "day_mae": _day_mae(scored_frame["game_date"], actual_total, final_total, "total"),
        }
        if factor == 0.0:
            baseline_bucket = candidate
        candidates.append(candidate)

    assert baseline_bucket is not None
    viable = []
    for candidate in candidates:
        if candidate["factor"] == 0.0:
            viable.append(candidate)
            continue
        mae_improvement = (
            (baseline_bucket["mae"] - candidate["mae"]) / baseline_bucket["mae"] if baseline_bucket["mae"] else 0.0
        )
        accuracy_drop = (baseline_bucket["bucket_2p5"]["accuracy"] or 0.0) - (candidate["bucket_2p5"]["accuracy"] or 0.0)
        if (
            mae_improvement >= BENCHMARK_TOTAL_MIN_MAE_IMPROVEMENT
            and abs(candidate["avg_edge_total"]) <= BENCHMARK_TOTAL_MAX_AVG_EDGE_ABS
            and accuracy_drop <= BENCHMARK_TOTAL_MAX_OU_ACCURACY_DROP
            and not candidate["day_mae"]["violations"]
        ):
            viable.append(candidate)
    selected = min(viable, key=lambda item: item["mae"])
    selected["candidates"] = candidates
    selected["baseline_mae"] = baseline_bucket["mae"]
    return selected


def huber_irls(
    x: np.ndarray,
    y: np.ndarray,
    *,
    delta: float = TOTAL_REGRESSION_HUBER_DELTA,
    ridge: float = TOTAL_REGRESSION_RIDGE,
    max_iter: int = 250,
    tol: float = 1e-7,
) -> np.ndarray:
    if x.ndim == 1:
        x = x[:, None]
    design = np.column_stack([np.ones(len(x)), x])
    ridge_diag = np.eye(design.shape[1], dtype=float) * ridge
    ridge_diag[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + ridge_diag, design.T @ y)
    for _ in range(max_iter):
        residuals = y - design @ beta
        weights = np.ones_like(residuals)
        mask = np.abs(residuals) > delta
        weights[mask] = delta / np.maximum(np.abs(residuals[mask]), 1e-9)
        weighted_design = design * weights[:, None]
        lhs = design.T @ weighted_design + ridge_diag
        rhs = design.T @ (weights * y)
        updated = np.linalg.solve(lhs, rhs)
        if np.linalg.norm(updated - beta, ord=2) <= tol:
            beta = updated
            break
        beta = updated
    return beta


def compute_dead_zone_total_offset(
    fair_total_pre_offset: float,
    market_total_input: float | None,
    *,
    dead_zone: float = TOTAL_OFFSET_DEAD_ZONE,
    exp_rate: float = TOTAL_OFFSET_EXP_RATE,
    cap: float = TOTAL_OFFSET_CAP,
) -> float:
    if market_total_input is None:
        return 0.0
    gap_to_market = float(market_total_input) - float(fair_total_pre_offset)
    if gap_to_market <= dead_zone:
        return 0.0
    return float(cap * (1.0 - math.exp(-exp_rate * (gap_to_market - dead_zone))))


def _prepare_total_feature_design(scored_frame: pd.DataFrame) -> dict[str, Any]:
    fair_total_pre_feature = _numeric_series(scored_frame, "fair_total_pre_feature")
    baseline_matrix = np.column_stack(
        [
            np.ones(len(scored_frame)),
            _numeric_series(scored_frame, "expected_pace"),
            _numeric_series(scored_frame, "expected_combined_efficiency"),
            _numeric_series(scored_frame, "total_environment_uplift"),
        ]
    )

    processed: dict[str, np.ndarray] = {}
    residualization: dict[str, dict[str, float]] = {}
    correlation_rows: list[dict[str, Any]] = []
    residualized_features: list[str] = []
    for feature_name in TOTAL_MAIN_FEATURES:
        raw = _numeric_series(scored_frame, feature_name)
        corr = _safe_corr(raw, fair_total_pre_feature)
        correlation_rows.append({"feature": feature_name, "corr_with_pre_feature": round(corr, 4)})
        if abs(corr) > TOTAL_RESIDUALIZE_CORR_THRESHOLD:
            beta = _ols_coefficients(baseline_matrix, raw)
            residualization[feature_name] = _baseline_beta_payload(beta)
            processed[feature_name] = raw - baseline_matrix @ beta
            residualized_features.append(feature_name)
        else:
            processed[feature_name] = raw

    interaction = processed["total_opponent_defense_context"] * processed["total_recent_scoring_context"]
    interaction_corr = _safe_corr(interaction, fair_total_pre_feature)
    correlation_rows.append({"feature": TOTAL_INTERACTION_FEATURE, "corr_with_pre_feature": round(interaction_corr, 4)})
    if abs(interaction_corr) > TOTAL_RESIDUALIZE_CORR_THRESHOLD:
        beta = _ols_coefficients(baseline_matrix, interaction)
        residualization[TOTAL_INTERACTION_FEATURE] = _baseline_beta_payload(beta)
        interaction = interaction - baseline_matrix @ beta
        residualized_features.append(TOTAL_INTERACTION_FEATURE)
    processed[TOTAL_INTERACTION_FEATURE] = interaction

    return {
        "features": processed,
        "residualization": residualization,
        "correlations": correlation_rows,
        "residualized_features": residualized_features,
    }


def _fit_huber_model(
    feature_values: dict[str, np.ndarray],
    target: np.ndarray,
    accepted_features: list[str],
) -> dict[str, Any]:
    coefficients = {name: 0.0 for name in TOTAL_REGRESSION_FEATURE_ORDER}
    means = {name: 0.0 for name in TOTAL_REGRESSION_FEATURE_ORDER}
    stds = {name: 1.0 for name in TOTAL_REGRESSION_FEATURE_ORDER}
    if not accepted_features:
        return {"intercept": 0.0, "coefficients": coefficients, "means": means, "stds": stds}

    x = np.column_stack([feature_values[name] for name in accepted_features])
    mu = np.mean(x, axis=0)
    sigma = np.std(x, axis=0)
    sigma = np.where(sigma == 0.0, 1.0, sigma)
    standardized = (x - mu) / sigma
    beta = huber_irls(standardized, target)

    intercept = float(beta[0])
    for idx, feature_name in enumerate(accepted_features):
        coefficients[feature_name] = float(beta[idx + 1])
        means[feature_name] = float(mu[idx])
        stds[feature_name] = float(sigma[idx])
    return {"intercept": intercept, "coefficients": coefficients, "means": means, "stds": stds}


def _check_feature_stability(
    feature_values: dict[str, np.ndarray],
    target: np.ndarray,
    accepted_features: list[str],
    fitted: dict[str, Any],
) -> dict[str, Any]:
    if len(target) <= 4 or not accepted_features:
        return {"stable": True, "interaction_unstable": False, "unstable_features": [], "rows": []}

    full_coeffs = fitted["coefficients"]
    rows: list[dict[str, Any]] = []
    unstable_features: set[str] = set()
    interaction_unstable = False

    for first, second in itertools.combinations(range(len(target)), 2):
        mask = np.ones(len(target), dtype=bool)
        mask[[first, second]] = False
        subset_feature_values = {name: values[mask] for name, values in feature_values.items()}
        subset_target = target[mask]
        subset_fit = _fit_huber_model(subset_feature_values, subset_target, accepted_features)
        for feature_name in accepted_features:
            full = float(full_coeffs.get(feature_name, 0.0))
            sub = float(subset_fit["coefficients"].get(feature_name, 0.0))
            sign_flip = abs(full) > 1e-6 and abs(sub) > 1e-6 and np.sign(full) != np.sign(sub)
            change = abs(sub - full) / max(abs(full), 1e-6)
            unstable = sign_flip or change > TOTAL_STABILITY_MAX_CHANGE
            if unstable:
                unstable_features.add(feature_name)
                if feature_name == TOTAL_INTERACTION_FEATURE:
                    interaction_unstable = True
            rows.append(
                {
                    "held_out": f"{first},{second}",
                    "feature": feature_name,
                    "full": round(full, 6),
                    "subset": round(sub, 6),
                    "sign_flip": sign_flip,
                    "relative_change": round(change, 6),
                    "unstable": unstable,
                }
            )
    return {
        "stable": not unstable_features,
        "interaction_unstable": interaction_unstable,
        "unstable_features": sorted(unstable_features),
        "rows": rows,
    }


def _apply_regression_model_to_frame(frame: pd.DataFrame, regression_model: dict[str, Any]) -> np.ndarray:
    features = {
        name: _numeric_series(frame, name)
        for name in TOTAL_MAIN_FEATURES
    }
    processed: dict[str, np.ndarray] = {}
    baseline_context = {
        "expected_pace": _numeric_series(frame, "expected_pace"),
        "expected_combined_efficiency": _numeric_series(frame, "expected_combined_efficiency"),
        "total_environment_uplift": _numeric_series(frame, "total_environment_uplift"),
    }
    for feature_name in TOTAL_MAIN_FEATURES:
        processed[feature_name] = _apply_residualization_array(
            features[feature_name],
            regression_model.get("residualization", {}).get(feature_name),
            baseline_context,
        )

    interaction = processed["total_opponent_defense_context"] * processed["total_recent_scoring_context"]
    processed[TOTAL_INTERACTION_FEATURE] = _apply_residualization_array(
        interaction,
        regression_model.get("residualization", {}).get(TOTAL_INTERACTION_FEATURE),
        baseline_context,
    )

    values = np.full(len(frame), float(regression_model.get("intercept", 0.0)), dtype=float)
    coefficients = regression_model.get("coefficients", {})
    means = regression_model.get("means", {})
    stds = regression_model.get("stds", {})
    for feature_name in TOTAL_REGRESSION_FEATURE_ORDER:
        coef = float(coefficients.get(feature_name, 0.0))
        mean = float(means.get(feature_name, 0.0))
        std = float(stds.get(feature_name, 1.0)) or 1.0
        values += coef * ((processed.get(feature_name, np.zeros(len(frame))) - mean) / std)
    return np.clip(values, *TOTAL_REGRESSION_CLIP)


def _compute_cooldown_adjustment_array(frame: pd.DataFrame, flag_coef: float) -> np.ndarray:
    uplift = _numeric_series(frame, "total_environment_uplift")
    flag_count = _numeric_series(frame, "total_cooldown_flag_count")
    adjustment = np.zeros(len(frame), dtype=float)
    active = (uplift > 3.0) & (flag_count > 0.0)
    adjustment[active] = -np.minimum(
        TOTAL_COOLDOWN_CAP,
        TOTAL_COOLDOWN_UPLIFT_EXCESS_FACTOR * (uplift[active] - 3.0) + flag_coef * flag_count[active],
    )
    return adjustment


def _apply_residualization_array(
    raw: np.ndarray,
    config: dict[str, float] | None,
    baseline_context: dict[str, np.ndarray],
) -> np.ndarray:
    if not config:
        return raw
    predicted = (
        float(config.get("intercept", 0.0))
        + float(config.get("expected_pace", 0.0)) * baseline_context["expected_pace"]
        + float(config.get("expected_combined_efficiency", 0.0)) * baseline_context["expected_combined_efficiency"]
        + float(config.get("total_environment_uplift", 0.0)) * baseline_context["total_environment_uplift"]
    )
    return raw - predicted


def _baseline_beta_payload(beta: np.ndarray) -> dict[str, float]:
    return {
        "intercept": round(float(beta[0]), 6),
        "expected_pace": round(float(beta[1]), 6),
        "expected_combined_efficiency": round(float(beta[2]), 6),
        "total_environment_uplift": round(float(beta[3]), 6),
    }


def _ols_coefficients(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    ridge = np.eye(x.shape[1], dtype=float) * 1e-6
    ridge[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + ridge, x.T @ y)


def _render_benchmark_report(
    coverage_frame: pd.DataFrame,
    scored_frame: pd.DataFrame,
    total_selection: dict[str, Any],
    spread_selection: dict[str, Any],
) -> str:
    evaluated_frame = total_selection["evaluated_frame"]
    baseline_snapshot = _load_total_baseline_snapshot()
    spread_frame = spread_selection["evaluated_frame"]

    current_total = _error_summary(scored_frame.to_dict("records"), "abs_error_model_total")
    frozen_total_mae = _mae(_numeric_series(evaluated_frame, "actual_total"), _numeric_series(evaluated_frame, "candidate_fair_total"))
    frozen_total_rmse = _rmse(_numeric_series(evaluated_frame, "actual_total"), _numeric_series(evaluated_frame, "candidate_fair_total"))
    market_total_mae = _mae(_numeric_series(evaluated_frame, "actual_total"), _numeric_series(evaluated_frame, "market_total_close"))

    current_spread_mae = _mae(_numeric_series(scored_frame, "actual_home_margin"), _numeric_series(scored_frame, "fair_spread_home"))
    selected_spread_mae = _mae(
        _numeric_series(spread_frame, "actual_home_margin"),
        _numeric_series(spread_frame, "candidate_fair_spread_home"),
    )
    market_spread_mae = _mae(_numeric_series(scored_frame, "actual_home_margin"), _numeric_series(scored_frame, "market_implied_spread_home_close"))
    spread_bucket = _bucket_summary(
        scored_frame.to_dict("records"),
        "spread_edge_vs_close_adjusted",
        "spread_pick_result_vs_close_adjusted",
    )
    selected_spread_bucket = _bucket_summary(
        spread_frame.to_dict("records"),
        "candidate_spread_edge_vs_close",
        "candidate_spread_pick_result_vs_close",
    )

    large_adjustment = evaluated_frame[
        pd.to_numeric(evaluated_frame["candidate_total_regression_feature_adjustment"], errors="coerce").abs()
        > TOTAL_REGRESSION_LARGE_ADJUSTMENT_THRESHOLD
    ].copy()

    lines = [
        "# NBA vNext Benchmark Review",
        "",
        "## Summary",
        f"- coverage count: `{len(coverage_frame)}`",
        f"- scored count: `{len(scored_frame)}`",
        f"- spread adjusted MAE (frozen): `{current_spread_mae:.4f}`",
        f"- spread MAE (selected config): `{selected_spread_mae:.4f}`",
        f"- spread market close MAE: `{market_spread_mae:.4f}`",
        f"- total MAE (current runtime): `{current_total['mae']:.4f}`",
        f"- total MAE (selected config): `{frozen_total_mae:.4f}`",
        f"- total RMSE (selected config): `{frozen_total_rmse:.4f}`",
        f"- total market close MAE: `{market_total_mae:.4f}`",
        f"- avg_total_base_offset_applied: `{float(pd.to_numeric(evaluated_frame['candidate_total_base_offset'], errors='coerce').fillna(0.0).mean()):.4f}`",
        f"- conditional_offset_trigger_rate: `{float((pd.to_numeric(evaluated_frame['candidate_total_base_offset'], errors='coerce').fillna(0.0) > 0.0).mean()):.2%}`",
        f"- avg_total_market_shrinkage: `{float(pd.to_numeric(evaluated_frame['candidate_total_market_shrinkage'], errors='coerce').fillna(0.0).mean()):.4f}`",
        f"- >35 total error count: `{int(np.sum(pd.to_numeric(evaluated_frame['candidate_total_abs_error'], errors='coerce').fillna(0.0) > 35.0))}`",
        f"- >30 total error count: `{int(np.sum(pd.to_numeric(evaluated_frame['candidate_total_abs_error'], errors='coerce').fillna(0.0) > 30.0))}`",
        "",
        "## Spread Frozen Vs Selected",
        "",
        f"- spread adjusted MAE（frozen）：`{current_spread_mae:.4f}`",
        f"- spread adjusted MAE（selected）：`{selected_spread_mae:.4f}`",
        f"- market close spread MAE：`{market_spread_mae:.4f}`",
        f"- ATS >=1.5 样本数（frozen）：`{spread_bucket['1.5']['count']}`",
        f"- ATS >=1.5 命中率（frozen）：`{_fmt_pct(spread_bucket['1.5']['accuracy'])}`",
        f"- ATS >=1.5 样本数（selected）：`{selected_spread_bucket['1.5']['count']}`",
        f"- ATS >=1.5 命中率（selected）：`{_fmt_pct(selected_spread_bucket['1.5']['accuracy'])}`",
        f"- harmful flips（|raw|>=1.5）：`{spread_selection['harmful_flip_count']}`",
        f"- big favorite 样本数：`{spread_selection['big_favorite']['count']}`",
        f"- big favorite MAE（selected）：`{_fmt_optional(spread_selection['big_favorite']['mae'])}`",
        f"- possession slice threshold：`{spread_selection['possession_threshold']:.2f}`",
        f"- possession slice 样本数：`{spread_selection['possession_slice']['count']}`",
        f"- raw>|9| share（selected）：`{spread_selection['raw_gt9_share']:.2%}`",
        "",
        "## Spread Sweep",
        "",
        "| team_base_cap | fav_threshold | s1_threshold | s1_factor | s1_cap | s2_factor | MAE | Big Fav MAE | Harmful Flips |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(
        spread_selection["sweep_rows"],
        key=lambda item: (
            item["harmful_flip_count"],
            float("inf") if item["big_favorite_mae"] is None else item["big_favorite_mae"],
            item["mae"],
        ),
    )[:12]:
        lines.append(
            f"| {row['team_base_cap']:.2f} | {row['favorite_threshold']:.2f} | {row['stage_one_threshold']:.2f} | {row['stage_one_factor']:.2f} | "
            f"{row['stage_one_cap']:.2f} | {row['stage_two_factor']:.2f} | {row['mae']:.4f} | "
            f"{_fmt_optional(row['big_favorite_mae'])} | {row['harmful_flip_count']} |"
        )

    lines.extend(
        [
            "",
            "## Selected Spread Model",
            "",
            f"- selected team_base_cap: `{spread_selection['team_base_cap']:.2f}`",
            f"- selected favorite_threshold: `{spread_selection['favorite_threshold']:.2f}`",
            f"- selected stage_one_threshold: `{spread_selection['stage_one_threshold']:.2f}`",
            f"- selected stage_one_factor: `{spread_selection['stage_one_factor']:.2f}`",
            f"- selected stage_one_cap: `{spread_selection['stage_one_cap']:.2f}`",
            f"- selected stage_two_factor: `{spread_selection['stage_two_factor']:.2f}`",
            f"- baseline spread MAE：`{spread_selection['baseline']['mae']:.4f}`",
            f"- baseline big favorite MAE：`{_fmt_optional(spread_selection['baseline']['big_favorite']['mae'])}`",
            "",
            "## Cooldown Sweep",
            "",
            "| flag_coef | MAE | Avg Edge | >35 Count | >30 Count |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in total_selection["cooldown_sweep"]:
        lines.append(
            f"| {row['flag_coef']:.2f} | {row['mae']:.4f} | {row['avg_edge_total']:.4f} | {row['over35_count']} | {row['over30_count']} |"
        )

    lines.extend(
        [
            "",
            "## Selected Total Model",
            "",
            f"- selected flag_coef: `{total_selection['flag_coef']:.2f}`",
            f"- selected total_market_shrinkage factor: `{total_selection['market_shrink_selection']['factor']:.2f}`",
            f"- interaction accepted: `{total_selection['regression_model']['interaction_included']}`",
            "",
            "| Coefficient | Frozen Suggestion |",
            "| --- | ---: |",
        ]
    )
    lines.append(f"| intercept | {total_selection['regression_model']['intercept']:.6f} |")
    for feature_name in TOTAL_REGRESSION_FEATURE_ORDER:
        lines.append(
            f"| {feature_name} | {float(total_selection['regression_model']['coefficients'].get(feature_name, 0.0)):.6f} |"
        )

    lines.extend(
        [
            "",
            "### Correlation / Residualization",
            "",
            "| Feature | Corr With Pre Feature | Residualized |",
            "| --- | ---: | --- |",
        ]
    )
    residualized = set(total_selection["regression_model"]["residualized_features"])
    for row in total_selection["regression_model"]["correlations"]:
        lines.append(
            f"| {row['feature']} | {row['corr_with_pre_feature']:.4f} | {row['feature'] in residualized} |"
        )

    lines.extend(
        [
            "",
            "## Total Market Shrinkage Re-evaluation",
            "",
            "| Factor | MAE | RMSE | Avg Edge | >=2.5 Accuracy |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for candidate in total_selection["market_shrink_selection"]["candidates"]:
        lines.append(
            f"| {candidate['factor']:.2f} | {candidate['mae']:.4f} | {candidate['rmse']:.4f} | {candidate['avg_edge_total']:.4f} | "
            f"{_fmt_pct(candidate['bucket_2p5']['accuracy'])} |"
        )

    lines.extend(
        [
            "",
            "## Large Adjustment Review",
            "",
            "| Matchup | Regression Adj | Large Flag | Final Total | Actual Total | Abs Error |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for row in large_adjustment.itertuples(index=False):
        lines.append(
            f"| {row.away_team}@{row.home_team} | {_fmt(row.candidate_total_regression_feature_adjustment)} | "
            f"{bool(row.candidate_total_large_adjustment_flag)} | {_fmt(row.candidate_fair_total)} | "
            f"{_fmt(row.actual_total)} | {_fmt(row.candidate_total_abs_error)} |"
        )
    if large_adjustment.empty:
        lines.append("| none | null | False | null | null | null |")

    lines.extend(
        [
            "",
            "## Daily Guardrails",
            "",
            "| Game Date | Candidate Total MAE | Ceiling | Violated |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for row in total_selection["final_day_mae"]["rows"]:
        ceiling = "null" if row["ceiling"] is None else f"{row['ceiling']:.2f}"
        lines.append(f"| {row['game_date']} | {row['mae']:.4f} | {ceiling} | {row['violated']} |")

    lines.extend(
        [
            "",
            "## Direction Checks",
            "",
        ]
    )
    direction_rows = _direction_check_rows(evaluated_frame, baseline_snapshot)
    if direction_rows:
        lines.extend(
            [
                "| Matchup | Baseline Total | Candidate Total | Actual Total | Direction |",
                "| --- | ---: | ---: | ---: | --- |",
            ]
        )
        for row in direction_rows:
            lines.append(
                f"| {row['matchup']} | {_fmt(row['baseline_total'])} | {_fmt(row['candidate_total'])} | "
                f"{_fmt(row['actual_total'])} | {row['direction']} |"
            )
    else:
        lines.append("- baseline snapshot not available; direction checks skipped.")

    lines.extend(
        [
            "",
            "## Conclusions",
            f"- Total under bias 是否缓解：`{abs(total_selection['final_avg_edge_total']) <= 1.25}`",
            f"- ATS 分歧样本量是否被过度压缩：`{selected_spread_bucket['1.5']['count'] >= BENCHMARK_SPREAD_MIN_COUNT_AT_1P5}`",
            f"- ATS >=1.5 命中率是否过线：`{(selected_spread_bucket['1.5']['accuracy'] or 0.0) >= BENCHMARK_SPREAD_MIN_ACCURACY_AT_1P5}`",
            f"- ATS >=3.5 命中率是否过线：`{(selected_spread_bucket['3.5']['accuracy'] or 0.0) >= BENCHMARK_SPREAD_MIN_ACCURACY_AT_3P5}`",
            f"- harmful flip 是否清零：`{spread_selection['harmful_flip_count'] == 0}`",
            f"- big favorite MAE 是否显著改善：`{_spread_big_favorite_improved(spread_selection)}`",
            f"- >35 total error count 是否降到目标：`{int(np.sum(pd.to_numeric(evaluated_frame['candidate_total_abs_error'], errors='coerce').fillna(0.0) > 35.0)) <= 3}`",
            f"- >30 total error count 是否降到目标：`{int(np.sum(pd.to_numeric(evaluated_frame['candidate_total_abs_error'], errors='coerce').fillna(0.0) > 30.0)) <= 6}`",
            f"- total_market_shrinkage 是否保留：`{total_selection['market_shrink_selection']['factor'] != 0.0}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _render_spread_stage2_report(
    scored_frame: pd.DataFrame,
    spread_selection: dict[str, Any],
    spread_sensitivity: dict[str, Any],
) -> str:
    market_spread_mae = _mae(
        _numeric_series(scored_frame, "actual_home_margin"),
        _numeric_series(scored_frame, "market_implied_spread_home_close"),
    )
    baseline = spread_sensitivity["baseline"]
    recommended = spread_sensitivity["recommended"]
    launch_status = _spread_stage2_launch_status(spread_selection, market_spread_mae, recommended)

    lines = [
        "# NBA vNext Spread Stage2 Review",
        "",
        "## Summary",
        f"- selected spread MAE: `{baseline['mae']:.4f}`",
        f"- market close spread MAE: `{market_spread_mae:.4f}`",
        f"- selected big favorite MAE: `{_fmt_optional(baseline['big_favorite_mae'])}`",
        f"- harmful flips: `{baseline['harmful_flip_count']}`",
        f"- raw>|9| share: `{baseline['raw_gt9_share']:.2%}`",
        f"- launch status: `{launch_status}`",
    ]
    if recommended is not None:
        lines.extend(
            [
                f"- recommended challenger: `{recommended['label']}`",
                f"- challenger spread MAE: `{recommended['mae']:.4f}`",
                f"- challenger big favorite MAE: `{_fmt_optional(recommended['big_favorite_mae'])}`",
                f"- challenger delta vs selected MAE: `{recommended['mae_delta']:+.4f}`",
            ]
        )
    else:
        lines.append("- recommended challenger: `none`")

    lines.extend(
        [
            "",
            "## Team Base Cap Sweep",
            "",
            "| team_base_cap | MAE | Delta Vs Selected | Big Fav MAE | Harmful Flips | Viable |",
            "| ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in sorted(spread_sensitivity["team_base_rows"], key=lambda item: item["team_base_cap"]):
        lines.append(
            f"| {row['team_base_cap']:.2f} | {row['mae']:.4f} | {row['mae_delta']:+.4f} | "
            f"{_fmt_optional(row['big_favorite_mae'])} | {row['harmful_flip_count']} | {row['viable']} |"
        )

    lines.extend(
        [
            "",
            "## Favorite Threshold Sweep",
            "",
            "| threshold | MAE | Delta Vs Selected | Big Fav MAE | Harmful Flips | Viable |",
            "| ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in sorted(spread_sensitivity["favorite_rows"], key=lambda item: float(item["value"])):
        lines.append(
            f"| {float(row['value']):.2f} | {row['mae']:.4f} | {row['mae_delta']:+.4f} | "
            f"{_fmt_optional(row['big_favorite_mae'])} | {row['harmful_flip_count']} | {row['viable']} |"
        )

    lines.extend(
        [
            "",
            "## Possession Weight Sensitivity",
            "",
            "| Weight | Value | MAE | Delta Vs Selected | Big Fav MAE | Big Fav Delta | Viable |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in sorted(
        spread_sensitivity["weight_rows"],
        key=lambda item: (
            not item["viable"],
            float("inf") if item["big_favorite_mae"] is None else item["big_favorite_mae"],
            item["mae"],
            item["dimension"],
            item["value"],
        ),
    )[:20]:
        lines.append(
            f"| {row['dimension']} | {float(row['value']):.2f} | {row['mae']:.4f} | {row['mae_delta']:+.4f} | "
            f"{_fmt_optional(row['big_favorite_mae'])} | {_fmt_optional(row['big_favorite_delta'])} | {row['viable']} |"
        )

    lines.extend(
        [
            "",
            "## Recommendation",
            f"- 当前版本是否建议直接替换现网 spread：`{launch_status == 'READY_TO_REPLACE'}`",
            f"- 更稳妥的动作：`{'直接替换' if launch_status == 'READY_TO_REPLACE' else '先做 shadow / challenger 观察'}`",
            f"- 主要原因：`{_spread_stage2_reason(spread_selection, launch_status, baseline, market_spread_mae, recommended)}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _spread_stage2_launch_status(
    spread_selection: dict[str, Any],
    market_spread_mae: float,
    recommended: dict[str, Any] | None,
) -> str:
    ats_pass = (
        (spread_selection["bucket_1p5"]["accuracy"] or 0.0) >= BENCHMARK_SPREAD_MIN_ACCURACY_AT_1P5
        and (spread_selection["bucket_3p5"]["accuracy"] or 0.0) >= BENCHMARK_SPREAD_MIN_ACCURACY_AT_3P5
    )
    market_gap_ok = spread_selection["mae"] <= market_spread_mae + 0.25
    big_favorite_ok = _spread_big_favorite_improved(spread_selection)
    if (
        spread_selection["harmful_flip_count"] == 0
        and ats_pass
        and market_gap_ok
        and big_favorite_ok
    ):
        return "READY_TO_REPLACE"
    if recommended is not None and recommended["viable"]:
        return "SHADOW_WITH_CHALLENGER"
    return "SHADOW_ONLY"


def _spread_stage2_reason(
    spread_selection: dict[str, Any],
    launch_status: str,
    baseline: dict[str, Any],
    market_spread_mae: float,
    recommended: dict[str, Any] | None,
) -> str:
    if launch_status == "READY_TO_REPLACE":
        return "翻边风险已清零，ATS 过线，且与市场 MAE 差距已收敛到可接受区间。"
    reasons: list[str] = []
    if baseline["mae"] > market_spread_mae:
        reasons.append("spread MAE 仍然落后市场")
    if not _spread_big_favorite_improved(spread_selection):
        reasons.append("大热门改善幅度还不够")
    if recommended is not None and recommended["viable"]:
        reasons.append(f"已有更优 challenger（{recommended['label']}）值得继续 shadow")
    if not reasons:
        reasons.append("样本还太短，不适合直接放量")
    return "；".join(reasons)


def _direction_check_rows(frame: pd.DataFrame, baseline_snapshot: pd.DataFrame | None) -> list[dict[str, Any]]:
    if baseline_snapshot is None or baseline_snapshot.empty:
        return []
    merged = frame.merge(
        baseline_snapshot.rename(columns={"fair_total": "baseline_total"}),
        on=KEY_COLUMNS,
        how="left",
    )
    rows: list[dict[str, Any]] = []
    for row in merged.itertuples(index=False):
        if pd.isna(row.baseline_total):
            continue
        direction = "up" if row.candidate_fair_total > row.baseline_total else "down" if row.candidate_fair_total < row.baseline_total else "flat"
        rows.append(
            {
                "matchup": f"{row.away_team}@{row.home_team}",
                "baseline_total": float(row.baseline_total),
                "candidate_total": float(row.candidate_fair_total),
                "actual_total": float(row.actual_total),
                "direction": direction,
            }
        )
    return rows


def _select_spread_possession_threshold(scored_frame: pd.DataFrame) -> float:
    values = np.abs(_numeric_series(scored_frame, "spread_possession_paint"))
    sample_count = int(np.sum(values >= BENCHMARK_SPREAD_POSSESSION_THRESHOLD))
    if sample_count >= BENCHMARK_SPREAD_POSSESSION_MIN_SAMPLE:
        return BENCHMARK_SPREAD_POSSESSION_THRESHOLD
    return BENCHMARK_SPREAD_POSSESSION_THRESHOLD_FALLBACK


def _spread_slice_summary(
    predicted: np.ndarray,
    actual: np.ndarray,
    market: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    count = int(np.sum(mask))
    if count == 0:
        return {"count": 0, "mae": None, "bucket_1p5": {"count": 0, "wins": 0, "losses": 0, "pushes": 0, "accuracy": None}}
    edge = predicted[mask] - market[mask]
    return {
        "count": count,
        "mae": _mae(actual[mask], predicted[mask]),
        "bucket_1p5": _bucket_stats(edge, actual[mask], market[mask], 1.5),
    }


def _spread_pick_result_array(edge: np.ndarray, actual: np.ndarray, market: np.ndarray) -> np.ndarray:
    picks = np.where(edge > 0, 1, np.where(edge < 0, -1, 0))
    outcomes = np.where(actual > market, 1, np.where(actual < market, -1, 0))
    results = np.full(len(edge), "PUSH", dtype=object)
    win_mask = (picks == outcomes) & (picks != 0) & (outcomes != 0)
    loss_mask = (picks != outcomes) & (picks != 0) & (outcomes != 0)
    results[win_mask] = "WIN"
    results[loss_mask] = "LOSS"
    return results


def _spread_big_favorite_improved(spread_selection: dict[str, Any]) -> bool:
    baseline_mae = spread_selection["baseline"]["big_favorite"]["mae"]
    candidate_mae = spread_selection["big_favorite"]["mae"]
    if baseline_mae is None or candidate_mae is None:
        return False
    improvement_abs = baseline_mae - candidate_mae
    threshold = max(
        BENCHMARK_SPREAD_BIG_FAVORITE_MIN_IMPROVEMENT,
        BENCHMARK_SPREAD_BIG_FAVORITE_MIN_IMPROVEMENT_RATE * baseline_mae,
    )
    return improvement_abs >= threshold


def _load_total_baseline_snapshot() -> pd.DataFrame | None:
    if not BENCHMARK_TOTAL_BASELINE_SNAPSHOT.exists():
        return None
    payload = json.loads(BENCHMARK_TOTAL_BASELINE_SNAPSHOT.read_text(encoding="utf-8"))
    return pd.DataFrame(payload, columns=[*KEY_COLUMNS, "fair_total"])


def _bucket_summary(records: list[dict[str, Any]], edge_field: str, result_field: str) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for threshold in DISAGREEMENT_THRESHOLDS:
        filtered = [record for record in records if record.get(edge_field) is not None and abs(float(record[edge_field])) >= threshold]
        wins = sum(1 for record in filtered if record.get(result_field) == "WIN")
        losses = sum(1 for record in filtered if record.get(result_field) == "LOSS")
        pushes = sum(1 for record in filtered if record.get(result_field) == "PUSH")
        accuracy = wins / (wins + losses) if wins + losses else None
        summary[str(threshold)] = {"count": len(filtered), "wins": wins, "losses": losses, "pushes": pushes, "accuracy": accuracy}
    return summary


def _bucket_stats(edge: np.ndarray, actual: np.ndarray, market: np.ndarray, threshold: float) -> dict[str, Any]:
    mask = np.abs(edge) >= threshold
    if not np.any(mask):
        return {"count": 0, "wins": 0, "losses": 0, "pushes": 0, "accuracy": None}
    picks = np.where(edge[mask] > 0, 1, np.where(edge[mask] < 0, -1, 0))
    outcomes = np.where(actual[mask] > market[mask], 1, np.where(actual[mask] < market[mask], -1, 0))
    wins = int(np.sum((picks == outcomes) & (picks != 0) & (outcomes != 0)))
    losses = int(np.sum((picks != outcomes) & (picks != 0) & (outcomes != 0)))
    pushes = int(np.sum((picks == 0) | (outcomes == 0)))
    accuracy = wins / (wins + losses) if wins + losses else None
    return {"count": int(np.sum(mask)), "wins": wins, "losses": losses, "pushes": pushes, "accuracy": accuracy}


def _sign_array(values: np.ndarray) -> np.ndarray:
    return np.where(values > 0.0, 1.0, np.where(values < 0.0, -1.0, 0.0))


def _day_mae(game_dates: pd.Series, actual: np.ndarray, predicted: np.ndarray, metric: str) -> dict[str, Any]:
    rows = []
    violations = False
    frame = pd.DataFrame({"game_date": game_dates.astype(str), "actual": actual, "predicted": predicted})
    for day, subset in frame.groupby("game_date"):
        mae = _mae(subset["actual"].to_numpy(), subset["predicted"].to_numpy())
        ceiling = BENCHMARK_DAY_MAE_CEILINGS.get(day, {}).get(metric)
        violated = ceiling is not None and mae > ceiling
        violations = violations or violated
        rows.append({"game_date": day, "mae": round(mae, 4), "ceiling": ceiling, "violated": violated})
    return {"rows": rows, "violations": violations}


def _error_summary(records: list[dict[str, Any]], field: str) -> dict[str, float]:
    values = [float(record[field]) for record in records if record.get(field) is not None]
    if not values:
        return {"count": 0, "mae": 0.0, "rmse": 0.0}
    array = np.asarray(values, dtype=float)
    return {"count": float(len(array)), "mae": float(np.mean(array)), "rmse": float(np.sqrt(np.mean(np.square(array))))}


def _load_manifest(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(payload, columns=KEY_COLUMNS)


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(actual - predicted))))


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "null"
    return f"{value:.1%}"


def _fmt(value: float | None) -> str:
    if value is None:
        return "null"
    return f"{float(value):.4f}"


def _fmt_optional(value: float | None) -> str:
    return _fmt(value)


def _numeric_series(frame: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0).to_numpy(dtype=float)


def _clip_abs_array(values: np.ndarray, cap: float) -> np.ndarray:
    return np.clip(values, -abs(cap), abs(cap))


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])
