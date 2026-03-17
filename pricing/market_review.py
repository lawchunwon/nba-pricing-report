from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import DISAGREEMENT_THRESHOLDS
from .output import PricingResult
from .providers import MarketLine, fetch_espn_summary_result


COMPARISON_FIELD_ORDER = [
    "game_date",
    "game_id_nba",
    "event_id_espn",
    "away_team",
    "home_team",
    "pricing_status",
    "confidence",
    "actual_away_score",
    "actual_home_score",
    "actual_home_margin",
    "actual_total",
    "fair_spread_home_raw",
    "spread_extreme_gap_adjustment",
    "spread_favorite_cooldown",
    "fair_spread_home",
    "spread_market_shrinkage",
    "spread_edge_decay",
    "spread_flip_guard_applied",
    "spread_flip_guard_stage",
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
    "fair_total_raw",
    "fair_total",
    "fair_total_pre_feature",
    "fair_total_pre_offset",
    "total_base_total",
    "total_base_offset",
    "total_feature_adjustment",
    "total_uplift_cooldown_adjustment",
    "total_regression_feature_adjustment",
    "total_offset_triggered",
    "total_shot_ft",
    "total_environment_uplift",
    "total_injury_rotation",
    "total_schedule",
    "total_endgame_variance",
    "total_market_shrinkage",
    "expected_pace",
    "expected_combined_efficiency",
    "total_recent_acceleration",
    "total_weak_defense_team_count",
    "total_elite_offense_team_count",
    "total_spread_disparity",
    "total_environment_triggered",
    "total_opponent_defense_context",
    "total_b2b_context",
    "total_recent_scoring_context",
    "total_recent_points_allowed_context",
    "total_defense_scoring_interaction_context",
    "total_recent_window_weight",
    "total_large_adjustment_flag",
    "total_cooldown_flag_count",
    "market_source",
    "market_home_open_line",
    "market_home_close_line",
    "market_implied_spread_home_open",
    "market_implied_spread_home_close",
    "market_total_open",
    "market_total_close",
    "spread_edge_vs_close_raw",
    "spread_edge_vs_close_adjusted",
    "total_edge_vs_close",
    "model_spread_pick_vs_close_raw",
    "model_spread_pick_vs_close_adjusted",
    "model_total_pick_vs_close",
    "spread_pick_result_vs_close_raw",
    "spread_pick_result_vs_close_adjusted",
    "total_pick_result_vs_close",
    "abs_error_model_spread_raw",
    "abs_error_model_spread_adjusted",
    "abs_error_market_spread_close",
    "abs_error_model_total",
    "abs_error_market_total_close",
    "selected_injury_report_timestamp_et",
    "injury_report_url",
    "data_cutoff_date_et",
    "warnings",
    "source_summary_url",
]


def _markdown_link(target: Path, *, base_dir: Path) -> str:
    return Path(os.path.relpath(target, start=base_dir)).as_posix()


def generate_market_review_artifacts(
    *,
    game_date,
    results: list[PricingResult],
    market_lines: dict[tuple[str, str], MarketLine],
    output_dir: Path,
) -> tuple[tuple[Path, Path, Path] | None, list[str]]:
    if not results:
        return None, ["Skipped market comparison because the slate has no games."]

    missing: list[str] = []
    comparison_records: list[dict[str, Any]] = []
    for result in results:
        market_line = market_lines.get((result.away_team, result.home_team))
        if market_line is None:
            missing.append(f"Missing ESPN/DraftKings market line for {result.away_team} @ {result.home_team}.")
            continue
        if market_line.market_home_close_line is None or market_line.market_total_close is None:
            missing.append(f"Missing market close fields for {result.away_team} @ {result.home_team}.")
            continue

        summary = fetch_espn_summary_result(market_line.event_id, game_date)
        if summary is None or not summary.completed or summary.actual_home_margin is None or summary.actual_total is None:
            missing.append(f"Missing final ESPN summary result for {result.away_team} @ {result.home_team}.")
            continue

        comparison_records.append(_build_comparison_record(result, market_line, summary))

    if not comparison_records:
        return None, _unique(missing) or ["Skipped market comparison because no fully matched market/result records were available."]

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"nba_market_comparison_{game_date.isoformat()}.csv"
    json_path = output_dir / f"nba_market_comparison_{game_date.isoformat()}.json"
    report_path = output_dir.parent / f"nba_{game_date.strftime('%Y_%m_%d')}_slate_market_postmortem_zh.md"

    json_records = [_json_ready_record(record) for record in comparison_records]
    json_path.write_text(json.dumps(json_records, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_records = [_csv_ready_record(record) for record in comparison_records]
    pd.DataFrame(csv_records, columns=COMPARISON_FIELD_ORDER).to_csv(csv_path, index=False)

    report_path.write_text(
        _render_report(
            game_date.isoformat(),
            comparison_records,
            csv_path,
            json_path,
            report_dir=report_path.parent,
        ),
        encoding="utf-8",
    )
    return (csv_path, json_path, report_path), _unique(missing)


def _build_comparison_record(result: PricingResult, market_line: MarketLine, summary) -> dict[str, Any]:
    actual_home_margin = summary.actual_home_margin
    actual_total = summary.actual_total
    market_implied_open = market_line.market_implied_spread_home_open
    market_implied_close = market_line.market_implied_spread_home_close

    spread_edge_raw = _diff(result.fair_spread_home_raw, market_implied_close)
    spread_edge_adjusted = _diff(result.fair_spread_home, market_implied_close)
    total_edge = _diff(result.fair_total, market_line.market_total_close)

    model_spread_pick_raw = _side_from_edge(spread_edge_raw, positive="HOME", negative="AWAY")
    model_spread_pick_adjusted = _side_from_edge(spread_edge_adjusted, positive="HOME", negative="AWAY")
    model_total_pick = _side_from_edge(total_edge, positive="OVER", negative="UNDER")

    return {
        "game_date": result.game_date,
        "game_id_nba": result.game_id,
        "event_id_espn": market_line.event_id,
        "away_team": result.away_team,
        "home_team": result.home_team,
        "pricing_status": result.pricing_status,
        "confidence": result.confidence,
        "actual_away_score": summary.away_score,
        "actual_home_score": summary.home_score,
        "actual_home_margin": actual_home_margin,
        "actual_total": actual_total,
        "fair_spread_home_raw": result.fair_spread_home_raw,
        "spread_extreme_gap_adjustment": result.spread_extreme_gap_adjustment,
        "spread_favorite_cooldown": result.spread_favorite_cooldown,
        "fair_spread_home": result.fair_spread_home,
        "spread_market_shrinkage": result.spread_market_shrinkage,
        "spread_edge_decay": result.spread_edge_decay,
        "spread_flip_guard_applied": result.spread_flip_guard_applied,
        "spread_flip_guard_stage": result.spread_flip_guard_stage,
        "spread_team_base_raw": result.spread_team_base_raw,
        "spread_team_base": result.spread_team_base,
        "spread_injury_rotation": result.spread_injury_rotation,
        "spread_schedule": result.spread_schedule,
        "spread_matchup": result.spread_matchup,
        "spread_possession_paint_raw": result.spread_possession_paint_raw,
        "spread_oreb_matchup_adv": result.spread_oreb_matchup_adv,
        "spread_rebound_control_edge": result.spread_rebound_control_edge,
        "spread_ball_security_edge": result.spread_ball_security_edge,
        "spread_turnover_pressure_edge": result.spread_turnover_pressure_edge,
        "spread_paint_pressure_edge": result.spread_paint_pressure_edge,
        "spread_possession_paint": result.spread_possession_paint,
        "spread_recent_form": result.spread_recent_form,
        "fair_total_raw": result.fair_total_raw,
        "fair_total": result.fair_total,
        "fair_total_pre_feature": result.fair_total_pre_feature,
        "fair_total_pre_offset": result.fair_total_pre_offset,
        "total_base_total": result.total_base_total,
        "total_base_offset": result.total_base_offset,
        "total_feature_adjustment": result.total_feature_adjustment,
        "total_uplift_cooldown_adjustment": result.total_uplift_cooldown_adjustment,
        "total_regression_feature_adjustment": result.total_regression_feature_adjustment,
        "total_offset_triggered": result.total_offset_triggered,
        "total_shot_ft": result.total_shot_ft,
        "total_environment_uplift": result.total_environment_uplift,
        "total_injury_rotation": result.total_injury_rotation,
        "total_schedule": result.total_schedule,
        "total_endgame_variance": result.total_endgame_variance,
        "total_market_shrinkage": result.total_market_shrinkage,
        "expected_pace": result.expected_pace,
        "expected_combined_efficiency": result.expected_combined_efficiency,
        "total_recent_acceleration": result.total_recent_acceleration,
        "total_weak_defense_team_count": result.total_weak_defense_team_count,
        "total_elite_offense_team_count": result.total_elite_offense_team_count,
        "total_spread_disparity": result.total_spread_disparity,
        "total_environment_triggered": result.total_environment_triggered,
        "total_opponent_defense_context": result.total_opponent_defense_context,
        "total_b2b_context": result.total_b2b_context,
        "total_recent_scoring_context": result.total_recent_scoring_context,
        "total_recent_points_allowed_context": result.total_recent_points_allowed_context,
        "total_defense_scoring_interaction_context": result.total_defense_scoring_interaction_context,
        "total_recent_window_weight": result.total_recent_window_weight,
        "total_large_adjustment_flag": result.total_large_adjustment_flag,
        "total_cooldown_flag_count": result.total_cooldown_flag_count,
        "market_source": market_line.market_source,
        "market_home_open_line": market_line.market_home_open_line,
        "market_home_close_line": market_line.market_home_close_line,
        "market_implied_spread_home_open": market_implied_open,
        "market_implied_spread_home_close": market_implied_close,
        "market_total_open": market_line.market_total_open,
        "market_total_close": market_line.market_total_close,
        "spread_edge_vs_close_raw": spread_edge_raw,
        "spread_edge_vs_close_adjusted": spread_edge_adjusted,
        "total_edge_vs_close": total_edge,
        "model_spread_pick_vs_close_raw": model_spread_pick_raw,
        "model_spread_pick_vs_close_adjusted": model_spread_pick_adjusted,
        "model_total_pick_vs_close": model_total_pick,
        "spread_pick_result_vs_close_raw": _spread_pick_result(model_spread_pick_raw, actual_home_margin, market_implied_close),
        "spread_pick_result_vs_close_adjusted": _spread_pick_result(
            model_spread_pick_adjusted,
            actual_home_margin,
            market_implied_close,
        ),
        "total_pick_result_vs_close": _total_pick_result(model_total_pick, actual_total, market_line.market_total_close),
        "abs_error_model_spread_raw": _abs_error(result.fair_spread_home_raw, actual_home_margin),
        "abs_error_model_spread_adjusted": _abs_error(result.fair_spread_home, actual_home_margin),
        "abs_error_market_spread_close": _abs_error(market_implied_close, actual_home_margin),
        "abs_error_model_total": _abs_error(result.fair_total, actual_total),
        "abs_error_market_total_close": _abs_error(market_line.market_total_close, actual_total),
        "selected_injury_report_timestamp_et": result.selected_injury_report_timestamp_et,
        "injury_report_url": result.injury_report_url,
        "data_cutoff_date_et": result.data_cutoff_date_et,
        "warnings": list(result.warnings),
        "source_summary_url": summary.summary_url,
    }


def _json_ready_record(record: dict[str, Any]) -> dict[str, Any]:
    payload = dict(record)
    payload["warnings"] = list(record.get("warnings", []))
    return payload


def _csv_ready_record(record: dict[str, Any]) -> dict[str, Any]:
    payload = dict(record)
    payload["warnings"] = " | ".join(record.get("warnings", []))
    return payload


def _render_report(
    game_date: str,
    records: list[dict[str, Any]],
    csv_path: Path,
    json_path: Path,
    *,
    report_dir: Path,
) -> str:
    spread_line_metrics = [
        ("Model Raw", _error_summary(records, "abs_error_model_spread_raw")),
        ("Model Adjusted", _error_summary(records, "abs_error_model_spread_adjusted")),
        ("Market Close", _error_summary(records, "abs_error_market_spread_close")),
    ]
    total_line_metrics = [
        ("Model", _error_summary(records, "abs_error_model_total")),
        ("Market Close", _error_summary(records, "abs_error_market_total_close")),
    ]
    spread_bucket_raw = _bucket_summary(records, "spread_edge_vs_close_raw", "spread_pick_result_vs_close_raw")
    spread_bucket_adjusted = _bucket_summary(
        records,
        "spread_edge_vs_close_adjusted",
        "spread_pick_result_vs_close_adjusted",
    )
    total_bucket = _bucket_summary(records, "total_edge_vs_close", "total_pick_result_vs_close")

    spread_line_conclusion = _spread_line_conclusion(spread_line_metrics)
    total_line_conclusion = _total_line_conclusion(total_line_metrics)
    disagreement_conclusion = _disagreement_conclusion(spread_bucket_raw, spread_bucket_adjusted, total_bucket)

    lines = [
        f"# NBA {game_date} 全日市场复盘",
        "",
        "## 摘要",
        f"- 样本场次：`{len(records)}`",
        f"- 对照明细 CSV：[nba_market_comparison_{game_date}.csv]({_markdown_link(csv_path, base_dir=report_dir)})",
        f"- 对照明细 JSON：[nba_market_comparison_{game_date}.json]({_markdown_link(json_path, base_dir=report_dir)})",
        "",
        "## 1. Line Accuracy",
        "",
        "### Spread",
        "",
        "| 口径 | 样本数 | MAE | RMSE |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, metrics in spread_line_metrics:
        lines.append(f"| {label} | {metrics['count']} | {_fmt(metrics['mae'])} | {_fmt(metrics['rmse'])} |")

    lines.extend(
        [
            "",
            "### Total",
            "",
            "| 口径 | 样本数 | MAE | RMSE |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for label, metrics in total_line_metrics:
        lines.append(f"| {label} | {metrics['count']} | {_fmt(metrics['mae'])} | {_fmt(metrics['rmse'])} |")

    lines.extend(
        [
            "",
            "## 2. Betting Disagreement Accuracy",
            "",
            "### Spread Raw",
            "",
            _bucket_table(spread_bucket_raw),
            "",
            "### Spread Adjusted",
            "",
            _bucket_table(spread_bucket_adjusted),
            "",
            "### Total",
            "",
            _bucket_table(total_bucket),
            "",
            "## 3. Game-by-Game Comparison",
            "",
            "| Matchup | Raw Spread | Adj Spread | Close Spread | Actual Margin | Fair Total | Uplift | Close Total | Actual Total | Raw ATS | Adj ATS | O/U |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for record in records:
        lines.append(
            "| "
            f"{record['away_team']}@{record['home_team']} | "
            f"{_fmt(record['fair_spread_home_raw'])} | "
            f"{_fmt(record['fair_spread_home'])} | "
            f"{_fmt(record['market_implied_spread_home_close'])} | "
            f"{_fmt(record['actual_home_margin'])} | "
            f"{_fmt(record['fair_total'])} | "
            f"{_fmt(record['total_environment_uplift'])} | "
            f"{_fmt(record['market_total_close'])} | "
            f"{_fmt(record['actual_total'])} | "
            f"{record['spread_pick_result_vs_close_raw'] or 'null'} | "
            f"{record['spread_pick_result_vs_close_adjusted'] or 'null'} | "
            f"{record['total_pick_result_vs_close'] or 'null'} |"
        )

    lines.extend(
        [
            "",
            "## 4. Conclusions",
            f"- 数值线结论（Spread）：{spread_line_conclusion}",
            f"- 数值线结论（Total）：{total_line_conclusion}",
            f"- 分歧信号结论：{disagreement_conclusion}",
        ]
    )
    return "\n".join(lines) + "\n"


def _error_summary(records: list[dict[str, Any]], field: str) -> dict[str, float | int | None]:
    values = [float(record[field]) for record in records if record.get(field) is not None]
    if not values:
        return {"count": 0, "mae": None, "rmse": None}
    mse = sum(value * value for value in values) / len(values)
    return {
        "count": len(values),
        "mae": round(sum(values) / len(values), 4),
        "rmse": round(math.sqrt(mse), 4),
    }


def _bucket_summary(records: list[dict[str, Any]], edge_field: str, result_field: str) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for threshold in DISAGREEMENT_THRESHOLDS:
        eligible = [
            record
            for record in records
            if record.get(edge_field) is not None and abs(float(record[edge_field])) >= threshold
        ]
        wins = sum(1 for record in eligible if record.get(result_field) == "WIN")
        losses = sum(1 for record in eligible if record.get(result_field) == "LOSS")
        pushes = sum(1 for record in eligible if record.get(result_field) == "PUSH")
        accuracy = round(wins / (wins + losses), 4) if (wins + losses) else None
        summaries.append(
            {
                "threshold": threshold,
                "count": len(eligible),
                "wins": wins,
                "losses": losses,
                "pushes": pushes,
                "accuracy": accuracy,
            }
        )
    return summaries


def _bucket_table(summary_rows: list[dict[str, Any]]) -> str:
    rows = [
        "| 阈值 | 样本数 | W-L-P | 命中率 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        rows.append(
            f"| >= {row['threshold']:.1f} | {row['count']} | "
            f"{row['wins']}-{row['losses']}-{row['pushes']} | {_fmt_pct(row['accuracy'])} |"
        )
    return "\n".join(rows)


def _spread_line_conclusion(spread_line_metrics: list[tuple[str, dict[str, Any]]]) -> str:
    adjusted = spread_line_metrics[1][1]
    market = spread_line_metrics[2][1]
    if adjusted["mae"] is not None and market["mae"] is not None and adjusted["mae"] < market["mae"]:
        return "shrink 后的模型让分在绝对误差上已经优于市场 close。"
    return "市场 close 仍然比 shrink 后的模型让分更接近实际分差。"


def _total_line_conclusion(total_line_metrics: list[tuple[str, dict[str, Any]]]) -> str:
    model = total_line_metrics[0][1]
    market = total_line_metrics[1][1]
    if model["mae"] is not None and market["mae"] is not None and model["mae"] < market["mae"]:
        return "模型总分已经在数值精度上优于市场 close。"
    return "市场 close 仍然比模型总分更接近实际总分。"


def _disagreement_conclusion(
    spread_raw: list[dict[str, Any]],
    spread_adjusted: list[dict[str, Any]],
    total_rows: list[dict[str, Any]],
) -> str:
    best_spread_raw = max((row["accuracy"] or 0.0 for row in spread_raw), default=0.0)
    best_spread_adjusted = max((row["accuracy"] or 0.0 for row in spread_adjusted), default=0.0)
    best_total = max((row["accuracy"] or 0.0 for row in total_rows), default=0.0)
    if best_spread_raw > max(best_spread_adjusted, best_total):
        return "spread raw 在与市场分歧较大的样本里保留了最强的方向性信息，adjusted 更偏向改善数值线。"
    if best_spread_adjusted >= best_total:
        return "spread adjusted 在保留一部分方向性信息的同时，更接近可直接落地的市场感知盘口。"
    return "当前 total 的分歧方向性仍弱于 spread，需要继续观察 uplift 是否能稳定改善 under 偏置。"


def _side_from_edge(edge: float | None, *, positive: str, negative: str) -> str | None:
    if edge is None:
        return None
    if edge > 0:
        return positive
    if edge < 0:
        return negative
    return "PUSH"


def _spread_pick_result(pick: str | None, actual_home_margin: int | None, market_implied: float | None) -> str | None:
    if pick is None or actual_home_margin is None or market_implied is None:
        return None
    if actual_home_margin == market_implied or pick == "PUSH":
        return "PUSH"
    if pick == "HOME":
        return "WIN" if actual_home_margin > market_implied else "LOSS"
    if pick == "AWAY":
        return "WIN" if actual_home_margin < market_implied else "LOSS"
    return None


def _total_pick_result(pick: str | None, actual_total: int | None, market_total: float | None) -> str | None:
    if pick is None or actual_total is None or market_total is None:
        return None
    if actual_total == market_total or pick == "PUSH":
        return "PUSH"
    if pick == "OVER":
        return "WIN" if actual_total > market_total else "LOSS"
    if pick == "UNDER":
        return "WIN" if actual_total < market_total else "LOSS"
    return None


def _abs_error(model_value: float | None, actual_value: float | None) -> float | None:
    if model_value is None or actual_value is None:
        return None
    return round(abs(float(model_value) - float(actual_value)), 4)


def _diff(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return round(float(left) - float(right), 4)


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "null"
    return f"{float(value):.2f}"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "null"
    return f"{value * 100:.2f}%"


def _unique(values: list[str]) -> list[str]:
    return [value for value in dict.fromkeys(values) if value]
