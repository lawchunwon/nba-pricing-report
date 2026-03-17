from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import OUTPUT_FIELD_ORDER


@dataclass
class PricingResult:
    game_date: str
    game_id: str | None
    away_team: str
    home_team: str
    game_time_et: str | None
    pricing_status: str
    confidence: str
    fair_spread_home_raw: float | None = None
    spread_extreme_gap_adjustment: float | None = None
    spread_favorite_cooldown: float | None = None
    fair_spread_home: float | None = None
    spread_market_shrinkage: float | None = None
    spread_edge_decay: float | None = None
    spread_flip_guard_applied: bool | None = None
    spread_flip_guard_stage: int | None = None
    fair_total_raw: float | None = None
    fair_total: float | None = None
    fair_total_pre_feature: float | None = None
    fair_total_pre_offset: float | None = None
    expected_home_points: float | None = None
    expected_away_points: float | None = None
    spread_team_base_raw: float | None = None
    spread_team_base: float | None = None
    spread_injury_rotation: float | None = None
    spread_schedule: float | None = None
    spread_matchup: float | None = None
    spread_possession_paint_raw: float | None = None
    spread_oreb_matchup_adv: float | None = None
    spread_rebound_control_edge: float | None = None
    spread_ball_security_edge: float | None = None
    spread_turnover_pressure_edge: float | None = None
    spread_paint_pressure_edge: float | None = None
    spread_possession_paint: float | None = None
    spread_recent_form: float | None = None
    total_base_total: float | None = None
    total_base_offset: float | None = None
    total_feature_adjustment: float | None = None
    total_uplift_cooldown_adjustment: float | None = None
    total_regression_feature_adjustment: float | None = None
    total_offset_triggered: bool | None = None
    total_shot_ft: float | None = None
    total_environment_uplift: float | None = None
    total_injury_rotation: float | None = None
    total_schedule: float | None = None
    total_endgame_variance: float | None = None
    total_market_shrinkage: float | None = None
    expected_pace: float | None = None
    expected_combined_efficiency: float | None = None
    total_opponent_defense_context: float | None = None
    total_b2b_context: float | None = None
    total_recent_scoring_context: float | None = None
    total_recent_points_allowed_context: float | None = None
    total_defense_scoring_interaction_context: float | None = None
    total_recent_window_weight: float | None = None
    total_large_adjustment_flag: bool | None = None
    total_cooldown_flag_count: int | None = None
    injury_data_status: str | None = None
    selected_injury_report_timestamp_et: str | None = None
    injury_report_url: str | None = None
    data_cutoff_date_et: str | None = None
    data_freshness_score: float | None = None
    market_source: str | None = None
    market_spread_input: float | None = None
    market_total_input: float | None = None
    edge_spread: float | None = None
    edge_total: float | None = None
    total_recent_acceleration: float | None = None
    total_weak_defense_team_count: int | None = None
    total_elite_offense_team_count: int | None = None
    total_spread_disparity: float | None = None
    total_environment_triggered: bool | None = None
    warnings: list[str] = field(default_factory=list)
    key_injuries_home: list[dict] | None = None
    key_injuries_away: list[dict] | None = None

    def to_record(self, *, json_mode: bool) -> dict[str, Any]:
        record = {
            "game_date": self.game_date,
            "game_id": self.game_id,
            "away_team": self.away_team,
            "home_team": self.home_team,
            "game_time_et": self.game_time_et,
            "pricing_status": self.pricing_status,
            "confidence": self.confidence,
            "fair_spread_home_raw": self.fair_spread_home_raw,
            "spread_extreme_gap_adjustment": self.spread_extreme_gap_adjustment,
            "spread_favorite_cooldown": self.spread_favorite_cooldown,
            "fair_spread_home": self.fair_spread_home,
            "spread_market_shrinkage": self.spread_market_shrinkage,
            "spread_edge_decay": self.spread_edge_decay,
            "spread_flip_guard_applied": self.spread_flip_guard_applied,
            "spread_flip_guard_stage": self.spread_flip_guard_stage,
            "fair_total_raw": self.fair_total_raw,
            "fair_total": self.fair_total,
            "fair_total_pre_feature": self.fair_total_pre_feature,
            "fair_total_pre_offset": self.fair_total_pre_offset,
            "expected_home_points": self.expected_home_points,
            "expected_away_points": self.expected_away_points,
            "spread_team_base_raw": self.spread_team_base_raw,
            "spread_team_base": self.spread_team_base,
            "spread_injury_rotation": self.spread_injury_rotation,
            "spread_schedule": self.spread_schedule,
            "spread_matchup": self.spread_matchup,
            "spread_possession_paint_raw": self.spread_possession_paint_raw,
            "spread_oreb_matchup_adv": self.spread_oreb_matchup_adv,
            "spread_rebound_control_edge": self.spread_rebound_control_edge,
            "spread_ball_security_edge": self.spread_ball_security_edge,
            "spread_turnover_pressure_edge": self.spread_turnover_pressure_edge,
            "spread_paint_pressure_edge": self.spread_paint_pressure_edge,
            "spread_possession_paint": self.spread_possession_paint,
            "spread_recent_form": self.spread_recent_form,
            "total_base_total": self.total_base_total,
            "total_base_offset": self.total_base_offset,
            "total_feature_adjustment": self.total_feature_adjustment,
            "total_uplift_cooldown_adjustment": self.total_uplift_cooldown_adjustment,
            "total_regression_feature_adjustment": self.total_regression_feature_adjustment,
            "total_offset_triggered": self.total_offset_triggered,
            "total_shot_ft": self.total_shot_ft,
            "total_environment_uplift": self.total_environment_uplift,
            "total_injury_rotation": self.total_injury_rotation,
            "total_schedule": self.total_schedule,
            "total_endgame_variance": self.total_endgame_variance,
            "total_market_shrinkage": self.total_market_shrinkage,
            "expected_pace": self.expected_pace,
            "expected_combined_efficiency": self.expected_combined_efficiency,
            "total_recent_acceleration": self.total_recent_acceleration,
            "total_weak_defense_team_count": self.total_weak_defense_team_count,
            "total_elite_offense_team_count": self.total_elite_offense_team_count,
            "total_spread_disparity": self.total_spread_disparity,
            "total_environment_triggered": self.total_environment_triggered,
            "total_opponent_defense_context": self.total_opponent_defense_context,
            "total_b2b_context": self.total_b2b_context,
            "total_recent_scoring_context": self.total_recent_scoring_context,
            "total_recent_points_allowed_context": self.total_recent_points_allowed_context,
            "total_defense_scoring_interaction_context": self.total_defense_scoring_interaction_context,
            "total_recent_window_weight": self.total_recent_window_weight,
            "total_large_adjustment_flag": self.total_large_adjustment_flag,
            "total_cooldown_flag_count": self.total_cooldown_flag_count,
            "injury_data_status": self.injury_data_status,
            "selected_injury_report_timestamp_et": self.selected_injury_report_timestamp_et,
            "injury_report_url": self.injury_report_url,
            "data_cutoff_date_et": self.data_cutoff_date_et,
            "data_freshness_score": self.data_freshness_score,
            "market_source": self.market_source,
            "market_spread_input": self.market_spread_input,
            "market_total_input": self.market_total_input,
            "edge_spread": self.edge_spread,
            "edge_total": self.edge_total,
        }
        record["warnings"] = list(dict.fromkeys(self.warnings)) if json_mode else " | ".join(dict.fromkeys(self.warnings))
        record["key_injuries_home"] = (
            self.key_injuries_home if json_mode else _format_key_injuries(self.key_injuries_home)
        )
        record["key_injuries_away"] = (
            self.key_injuries_away if json_mode else _format_key_injuries(self.key_injuries_away)
        )
        return record


def no_price_result(
    *,
    game_date: str,
    game_id: str | None,
    away_team: str,
    home_team: str,
    game_time_et: str | None,
    warnings: list[str],
    data_freshness_score: float | None = None,
    injury_data_status: str | None = None,
    selected_injury_report_timestamp_et: str | None = None,
    injury_report_url: str | None = None,
    data_cutoff_date_et: str | None = None,
    market_source: str | None = None,
    market_spread_input: float | None = None,
    market_total_input: float | None = None,
    edge_spread: float | None = None,
    edge_total: float | None = None,
) -> PricingResult:
    return PricingResult(
        game_date=game_date,
        game_id=game_id,
        away_team=away_team,
        home_team=home_team,
        game_time_et=game_time_et,
        pricing_status="NO_PRICE",
        confidence="low",
        injury_data_status=injury_data_status,
        selected_injury_report_timestamp_et=selected_injury_report_timestamp_et,
        injury_report_url=injury_report_url,
        data_cutoff_date_et=data_cutoff_date_et,
        data_freshness_score=data_freshness_score,
        market_source=market_source,
        market_spread_input=market_spread_input,
        market_total_input=market_total_input,
        edge_spread=edge_spread,
        edge_total=edge_total,
        warnings=warnings,
    )


def print_terminal_summary(results: list[PricingResult]) -> None:
    if not results:
        print("No games found for the requested date.")
        return

    if len(results) == 1:
        _print_single_game_terminal_summary(results[0])
        return

    _print_multi_game_terminal_summary(results)


def _print_single_game_terminal_summary(result: PricingResult) -> None:
    border = "═══════════════════════════════════════════════"
    footer = "───────────────────────────────────────────────"
    spread_text = "--"
    total_text = "--"
    if _should_show_terminal_prices(result):
        spread_text = _format_team_spread(result.fair_spread_home, result.home_team, result.away_team)
        if result.fair_total is not None:
            total_text = _fmt(result.fair_total)

    print(border)
    print(f"  {result.away_team} @ {result.home_team} | {_format_terminal_game_datetime(result)}")
    print(f"  Spread: {spread_text} | Total: {total_text} | {_format_terminal_confidence(result.confidence, uppercase=True)}")
    print(border)

    injury_lines = _format_single_game_injuries(result)
    if injury_lines:
        print("  Key Injuries:")
        for line in injury_lines:
            print(f"  {line}")
    else:
        print("  Key Injuries: none")

    print()
    print("  Spread Breakdown:")
    _print_terminal_metric("Team base", result.spread_team_base, signed=True)
    _print_terminal_metric("Injury/rot", result.spread_injury_rotation, signed=True)
    _print_terminal_metric("Schedule/HCA", result.spread_schedule, signed=True)
    _print_terminal_metric("Poss/paint", result.spread_possession_paint, signed=True)
    _print_terminal_metric("Recent form", result.spread_recent_form, signed=True)
    _print_terminal_metric("Fav cooldown", result.spread_favorite_cooldown, signed=True)
    if result.spread_matchup is not None and result.spread_matchup != 0:
        _print_terminal_metric("Matchup", result.spread_matchup, signed=True)
    print("    ─────────────────────")
    _print_terminal_metric("Raw total", result.fair_spread_home_raw, signed=True)
    _print_terminal_metric("Mkt shrinkage", result.spread_market_shrinkage, signed=True)
    _print_terminal_metric("Edge decay", result.spread_edge_decay, signed=True)
    print(
        "    → "
        f"Model {_format_team_spread(result.fair_spread_home, result.home_team, result.away_team)} | "
        f"{_format_spread_market_summary(result)} | {_format_edge_summary(result.edge_spread)}"
    )

    print()
    print("  Total Breakdown:")
    _print_terminal_metric("Base total", result.total_base_total, signed=False)
    _print_terminal_metric("Shot/FT", result.total_shot_ft, signed=True)
    _print_terminal_metric("Env uplift", result.total_environment_uplift, signed=True)
    _print_terminal_metric("Injury/rot", result.total_injury_rotation, signed=True)
    _print_terminal_metric("Schedule", result.total_schedule, signed=True)
    _print_terminal_metric("Endgame var", result.total_endgame_variance, signed=True)
    _print_terminal_metric("Mkt shrinkage", result.total_market_shrinkage, signed=True)
    print("    ─────────────────────")
    print(
        "    → "
        f"Model {_fmt(result.fair_total) if result.fair_total is not None else '--'} | "
        f"{_format_total_market_summary(result)} | {_format_edge_summary(result.edge_total)}"
    )

    warning_text = " | ".join(result.warnings) if result.warnings else "none"
    print()
    print(f"  Warnings: {warning_text}")
    print(footer)


def _print_multi_game_terminal_summary(results: list[PricingResult]) -> None:
    print("Matchup          Status        Spread    Total  Conf   Injuries")
    print("─────────────────────────────────────────────────────────────────")
    for result in results:
        matchup = f"{result.away_team}@{result.home_team}"
        spread_text = _fmt(result.fair_spread_home) if _should_show_terminal_prices(result) and result.fair_spread_home is not None else "--"
        total_text = _fmt(result.fair_total) if _should_show_terminal_prices(result) and result.fair_total is not None else "--"
        print(
            f"{matchup:<15} {result.pricing_status:<12} {spread_text:>8} "
            f"{total_text:>8} {_format_terminal_confidence(result.confidence):<6} {_format_multi_game_injury(result)}"
        )


def _should_show_terminal_prices(result: PricingResult) -> bool:
    return result.pricing_status in {"PRICED", "PASS_LOW_CONFIDENCE"}


def _format_terminal_game_datetime(result: PricingResult) -> str:
    if result.game_time_et:
        return f"{result.game_date} {result.game_time_et}"
    return result.game_date


def _format_terminal_confidence(confidence: str, *, uppercase: bool = False) -> str:
    normalized = (confidence or "").lower()
    confidence_text = {"high": "high", "medium": "med", "low": "low"}.get(normalized, normalized or "--")
    return confidence_text.upper() if uppercase else confidence_text


def _format_team_spread(spread_home: float | None, home_team: str, away_team: str) -> str:
    if spread_home is None:
        return "--"
    rounded_spread = round(float(spread_home), 2)
    if rounded_spread == 0:
        return "PICK"
    if rounded_spread < 0:
        return f"{home_team} -{_fmt(abs(rounded_spread))}"
    return f"{away_team} -{_fmt(abs(rounded_spread))}"


def _print_terminal_metric(label: str, value: float | None, *, signed: bool) -> None:
    value_text = _fmt_signed(value) if signed else (_fmt(value) if value is not None else "--")
    print(f"    {label:<13} {value_text}")


def _format_single_game_injuries(result: PricingResult) -> list[str]:
    lines: list[str] = []
    for team, entries in ((result.away_team, result.key_injuries_away), (result.home_team, result.key_injuries_home)):
        for entry in entries or []:
            core_text = " (core)" if entry.get("is_core") else ""
            lines.append(
                f"[{_format_injury_status(entry.get('status'))}]  {team} - {entry.get('player', '')}{core_text} "
                f"value={_fmt(entry.get('value'))}"
            )
    return lines


def _format_spread_market_summary(result: PricingResult) -> str:
    if result.market_spread_input is None:
        return "Market --"
    return f"Market {_format_team_spread(result.market_spread_input, result.home_team, result.away_team)}"


def _format_total_market_summary(result: PricingResult) -> str:
    if result.market_total_input is None:
        return "Market --"
    return f"Market {_fmt(result.market_total_input)}"


def _format_edge_summary(edge: float | None) -> str:
    if edge is None:
        return "Edge --"
    return f"Edge {_fmt(edge)}"


def _format_injury_status(status: str | None) -> str:
    if status is None:
        return "---"
    return {
        "out": "OUT",
        "doubtful": "DTF",
        "questionable": "GTD",
    }.get(status.lower(), status.upper()[:3])


def _format_multi_game_injury(result: PricingResult) -> str:
    fallback = ""
    for entry in (result.key_injuries_away or []) + (result.key_injuries_home or []):
        if not entry.get("is_core"):
            continue
        player_name = _short_injury_name(str(entry.get("player", "")))
        status = _format_injury_status(entry.get("status"))
        injury_text = f"☆ {player_name}({status})"[:20]
        if status in {"OUT", "DTF"}:
            return injury_text
        if not fallback and status == "GTD":
            fallback = injury_text
    return fallback


def _short_injury_name(player_name: str) -> str:
    if not player_name:
        return ""
    parts = player_name.replace(",", "").split()
    if len(parts) == 1:
        return parts[0]
    if parts[-1].lower().rstrip(".") in {"jr", "sr", "ii", "iii", "iv", "v"}:
        return parts[-2]
    return parts[-1]


def write_batch_outputs(results: list[PricingResult], output_dir: Path, game_date: str) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"nba_pricing_{game_date}.csv"
    json_path = output_dir / f"nba_pricing_{game_date}.json"

    json_records = [result.to_record(json_mode=True) for result in results]
    json_path.write_text(json.dumps(json_records, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_records = [result.to_record(json_mode=False) for result in results]
    pd.DataFrame(csv_records, columns=OUTPUT_FIELD_ORDER).to_csv(csv_path, index=False)
    return csv_path, json_path


def _fmt(value: float | None) -> str:
    if value is None:
        return "null"
    return f"{value:.2f}"


def _fmt_signed(value: float | None) -> str:
    if value is None:
        return "  --"
    rounded_value = round(float(value), 2)
    if rounded_value == 0:
        return " 0.00"
    return f"{rounded_value:+.2f}"


def _format_key_injuries(entries: list[dict] | None) -> str:
    if not entries:
        return ""
    formatted = []
    for entry in entries:
        status = entry.get("status", "")
        if entry.get("is_core"):
            status = f"{status}/core"
        formatted.append(f'{entry.get("player", "")}({status})')
    return ", ".join(formatted)
