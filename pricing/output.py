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
    spread_team_base_netrtg_diff: float | None = None
    spread_team_base_offrtg_diff: float | None = None
    spread_team_base_defrtg_diff: float | None = None
    spread_team_base_last10_netrtg_diff: float | None = None
    spread_team_base_home_away_split_adj: float | None = None
    spread_team_base_efg_edge: float | None = None
    spread_team_base_ft_edge: float | None = None
    spread_injury_rotation: float | None = None
    home_spread_injury_cost: float | None = None
    away_spread_injury_cost: float | None = None
    home_total_injury_shift: float | None = None
    away_total_injury_shift: float | None = None
    home_pace_injury_drag: float | None = None
    away_pace_injury_drag: float | None = None
    home_injury_impact_players: list[dict[str, Any]] | None = None
    away_injury_impact_players: list[dict[str, Any]] | None = None
    spread_schedule: float | None = None
    home_days_rest: int | None = None
    away_days_rest: int | None = None
    home_recent_games_in_4_nights: int | None = None
    away_recent_games_in_4_nights: int | None = None
    home_is_b2b_second_leg: bool | None = None
    away_is_b2b_second_leg: bool | None = None
    home_travel_penalty: float | None = None
    away_travel_penalty: float | None = None
    spread_schedule_home_court: float | None = None
    spread_schedule_rest_edge: float | None = None
    spread_schedule_home_b2b_penalty: float | None = None
    spread_schedule_away_b2b_bonus: float | None = None
    spread_schedule_home_travel_penalty: float | None = None
    spread_schedule_away_travel_bonus: float | None = None
    spread_schedule_altitude: float | None = None
    spread_matchup: float | None = None
    home_fg3a_rate: float | None = None
    away_fg3a_rate: float | None = None
    spread_matchup_fg3a_rate_diff: float | None = None
    spread_possession_paint_raw: float | None = None
    spread_oreb_matchup_adv: float | None = None
    spread_rebound_control_edge: float | None = None
    spread_ball_security_edge: float | None = None
    spread_turnover_pressure_edge: float | None = None
    spread_paint_pressure_edge: float | None = None
    spread_possession_paint: float | None = None
    spread_recent_form: float | None = None
    home_player_form_shift: float | None = None
    away_player_form_shift: float | None = None
    spread_recent_team_adj: float | None = None
    spread_recent_player_adj: float | None = None
    spread_recent_form_pre_cap: float | None = None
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
            "spread_team_base_netrtg_diff": self.spread_team_base_netrtg_diff,
            "spread_team_base_offrtg_diff": self.spread_team_base_offrtg_diff,
            "spread_team_base_defrtg_diff": self.spread_team_base_defrtg_diff,
            "spread_team_base_last10_netrtg_diff": self.spread_team_base_last10_netrtg_diff,
            "spread_team_base_home_away_split_adj": self.spread_team_base_home_away_split_adj,
            "spread_team_base_efg_edge": self.spread_team_base_efg_edge,
            "spread_team_base_ft_edge": self.spread_team_base_ft_edge,
            "spread_injury_rotation": self.spread_injury_rotation,
            "home_spread_injury_cost": self.home_spread_injury_cost,
            "away_spread_injury_cost": self.away_spread_injury_cost,
            "home_total_injury_shift": self.home_total_injury_shift,
            "away_total_injury_shift": self.away_total_injury_shift,
            "home_pace_injury_drag": self.home_pace_injury_drag,
            "away_pace_injury_drag": self.away_pace_injury_drag,
            "home_injury_impact_players": (
                self.home_injury_impact_players
                if json_mode
                else _serialize_injury_impact_players(self.home_injury_impact_players)
            ),
            "away_injury_impact_players": (
                self.away_injury_impact_players
                if json_mode
                else _serialize_injury_impact_players(self.away_injury_impact_players)
            ),
            "spread_schedule": self.spread_schedule,
            "home_days_rest": self.home_days_rest,
            "away_days_rest": self.away_days_rest,
            "home_recent_games_in_4_nights": self.home_recent_games_in_4_nights,
            "away_recent_games_in_4_nights": self.away_recent_games_in_4_nights,
            "home_is_b2b_second_leg": self.home_is_b2b_second_leg,
            "away_is_b2b_second_leg": self.away_is_b2b_second_leg,
            "home_travel_penalty": self.home_travel_penalty,
            "away_travel_penalty": self.away_travel_penalty,
            "spread_schedule_home_court": self.spread_schedule_home_court,
            "spread_schedule_rest_edge": self.spread_schedule_rest_edge,
            "spread_schedule_home_b2b_penalty": self.spread_schedule_home_b2b_penalty,
            "spread_schedule_away_b2b_bonus": self.spread_schedule_away_b2b_bonus,
            "spread_schedule_home_travel_penalty": self.spread_schedule_home_travel_penalty,
            "spread_schedule_away_travel_bonus": self.spread_schedule_away_travel_bonus,
            "spread_schedule_altitude": self.spread_schedule_altitude,
            "spread_matchup": self.spread_matchup,
            "home_fg3a_rate": self.home_fg3a_rate,
            "away_fg3a_rate": self.away_fg3a_rate,
            "spread_matchup_fg3a_rate_diff": self.spread_matchup_fg3a_rate_diff,
            "spread_possession_paint_raw": self.spread_possession_paint_raw,
            "spread_oreb_matchup_adv": self.spread_oreb_matchup_adv,
            "spread_rebound_control_edge": self.spread_rebound_control_edge,
            "spread_ball_security_edge": self.spread_ball_security_edge,
            "spread_turnover_pressure_edge": self.spread_turnover_pressure_edge,
            "spread_paint_pressure_edge": self.spread_paint_pressure_edge,
            "spread_possession_paint": self.spread_possession_paint,
            "spread_recent_form": self.spread_recent_form,
            "home_player_form_shift": self.home_player_form_shift,
            "away_player_form_shift": self.away_player_form_shift,
            "spread_recent_team_adj": self.spread_recent_team_adj,
            "spread_recent_player_adj": self.spread_recent_player_adj,
            "spread_recent_form_pre_cap": self.spread_recent_form_pre_cap,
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
        return record


def _serialize_injury_impact_players(players: list[dict[str, Any]] | None) -> str:
    if not players:
        return ""
    bits = []
    for player in players:
        name = str(player.get("player_name", "Unknown"))
        status = str(player.get("status", "Unknown"))
        role = str(player.get("role", "unknown"))
        core_flag = "core" if bool(player.get("is_core")) else "depth"
        net_cost = player.get("net_cost")
        total_shift = player.get("total_shift")
        spread_text = f"spread {float(net_cost):.4f}" if net_cost is not None else "spread n/a"
        total_text = f"total {float(total_shift):+.4f}" if total_shift is not None else "total n/a"
        bits.append(f"{name} ({status}, {core_flag}, {role}, {spread_text}, {total_text})")
    return " | ".join(bits)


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
        result = results[0]
        matchup = f"{result.away_team} @ {result.home_team}"
        spread = _fmt(result.fair_spread_home)
        total = _fmt(result.fair_total)
        print(f"{matchup} | {result.pricing_status} | spread {spread} | total {total} | confidence {result.confidence}")
        if result.expected_home_points is not None and result.expected_away_points is not None:
            print(f"Expected score: {result.home_team} {result.expected_home_points:.2f} - {result.away_team} {result.expected_away_points:.2f}")
        warning_text = " | ".join(result.warnings) if result.warnings else "None"
        print(f"Warnings: {warning_text}")
        return

    header = f"{'Matchup':<15} {'Status':<20} {'Spread':>8} {'Total':>8} {'Conf':<6}"
    print(header)
    print("-" * len(header))
    for result in results:
        matchup = f"{result.away_team}@{result.home_team}"
        print(
            f"{matchup:<15} {result.pricing_status:<20} {_fmt(result.fair_spread_home):>8} "
            f"{_fmt(result.fair_total):>8} {result.confidence:<6}"
        )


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
