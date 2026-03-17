#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import generate_pricing_reports as report_renderer

from price_nba_games import (
    _data_cutoff_text,
    _injury_timestamp_text,
    align_injury_report_to_rosters,
    apply_market_metadata,
    compute_data_freshness_score,
    determine_confidence,
    sanity_warnings,
    unique_warnings,
)
from pricing.constants import (
    ALTITUDE_POINTS,
    BASE_DIR,
    B2B_SECOND_LEG_POINTS,
    ET,
    HOME_COURT_BASE,
    REST_EDGE_POINTS,
    SPREAD_EDGE_DECAY_CAP,
    SPREAD_EDGE_DECAY_FACTOR,
    SPREAD_EDGE_DECAY_THRESHOLD,
    SPREAD_INJURY_SCALE,
)
from pricing.output import PricingResult, no_price_result, write_batch_outputs
from pricing.player_model import build_team_player_metrics, load_player_context
from pricing.providers import (
    InjuryReport,
    build_schedule_contexts,
    fetch_espn_market_lines_for_games,
    fetch_games_for_date,
    fetch_injury_reports_for_games,
    fetch_player_stats_bundle,
    fetch_team_stats_bundle,
)
from pricing.spread_model import TeamSnapshot, build_team_snapshot
from pricing.total_model import price_total


LEGACY_OUTPUT_DIR = BASE_DIR / "pricing_outputs_legacy"
LEGACY_NOTE = (
    "> 本报告按仓库里保留的旧版 spread 产物复刻生成。由于本地没有旧版 git 快照，"
    "本次只复刻旧版 spread 逻辑；total、伤病时效选择和置信度规则沿用当前流程。"
)

LEGACY_TEAM_BASE_CAP = 8.0
LEGACY_MATCHUP_CAP = 2.0
LEGACY_RECENT_FORM_CAP = 2.5
LEGACY_STAGE_ONE_THRESHOLD = 2.5
LEGACY_STAGE_ONE_FACTOR = 0.5
LEGACY_STAGE_ONE_CAP = 5.0
LEGACY_STAGE_TWO_THRESHOLD = 4.5
LEGACY_STAGE_TWO_FACTOR = 0.25
LEGACY_STAGE_TWO_CAP = 2.0
LEGACY_EXTREME_GAP_THRESHOLD = 10.0
LEGACY_EXTREME_GAP_FACTOR = 0.15
LEGACY_MATCHUP_WEIGHTS = {
    "three_rate_edge": 1.00257084,
    "oreb_matchup_adv": 4.32783925,
    "ball_security_edge": 5.94543085,
    "turnover_pressure_edge": -7.44769643,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a reconstructed legacy pricing report.")
    parser.add_argument("--game-date", required=True, help="Slate date in YYYY-MM-DD.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=LEGACY_OUTPUT_DIR,
        help="Directory for legacy CSV/JSON outputs.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=BASE_DIR,
        help="Directory for generated Markdown reports. Defaults to the repository root.",
    )
    return parser.parse_args()


def _clip_abs(value: float, cap: float) -> float:
    return max(min(float(value), abs(cap)), -abs(cap))


def compute_legacy_extreme_gap_adjustment(raw_sum: float) -> float:
    excess = max(abs(raw_sum) - LEGACY_EXTREME_GAP_THRESHOLD, 0.0)
    if excess <= 0.0:
        return 0.0
    sign = 1.0 if raw_sum > 0.0 else -1.0 if raw_sum < 0.0 else 0.0
    return sign * LEGACY_EXTREME_GAP_FACTOR * excess


def apply_market_spread_shrinkage_legacy(
    fair_spread_home_raw: float,
    market_implied_spread_home: float | None,
) -> dict[str, float]:
    if market_implied_spread_home is None:
        return {
            "fair_spread_home": round(float(fair_spread_home_raw), 4),
            "spread_market_shrinkage": 0.0,
            "spread_edge_decay": 0.0,
        }

    gap = fair_spread_home_raw - market_implied_spread_home
    excess = max(abs(gap) - LEGACY_STAGE_ONE_THRESHOLD, 0.0)
    shrink = min(LEGACY_STAGE_ONE_FACTOR * excess, LEGACY_STAGE_ONE_CAP)
    spread_market_shrinkage = -float((gap > 0) - (gap < 0)) * shrink if gap else 0.0
    spread_after_shrink = fair_spread_home_raw + spread_market_shrinkage

    edge_gap = spread_after_shrink - market_implied_spread_home
    edge_excess = max(abs(edge_gap) - LEGACY_STAGE_TWO_THRESHOLD, 0.0)
    decay = min(LEGACY_STAGE_TWO_FACTOR * edge_excess, LEGACY_STAGE_TWO_CAP)
    spread_edge_decay = -float((edge_gap > 0) - (edge_gap < 0)) * decay if edge_gap else 0.0
    fair_spread_home = spread_after_shrink + spread_edge_decay
    return {
        "fair_spread_home": round(float(fair_spread_home), 4),
        "spread_market_shrinkage": round(float(spread_market_shrinkage), 4),
        "spread_edge_decay": round(float(spread_edge_decay), 4),
    }


def price_spread_legacy(home: TeamSnapshot, away: TeamSnapshot) -> dict[str, float]:
    netrtg_diff = home.netrtg_season - away.netrtg_season
    offrtg_diff = home.offrtg_season - away.offrtg_season
    defrtg_diff = home.defrtg_season - away.defrtg_season
    netrtg_last10_diff = home.netrtg_last10 - away.netrtg_last10

    home_away_split_adj = 0.15 * (home.side_netrtg_split - away.side_netrtg_split)
    efg_edge = (home.efg_pct - away.efg_pct) * 10.0
    tov_edge = (away.tov_rate - home.tov_rate) * 10.0
    oreb_edge = (home.oreb_rate - away.oreb_rate) * 10.0
    ft_edge = (home.ft_rate - away.ft_rate) * 10.0
    spread_team_base_raw = (
        0.5 * netrtg_diff
        + 0.3 * ((offrtg_diff - defrtg_diff) / 2.0)
        + 0.2 * netrtg_last10_diff
        + home_away_split_adj
        + 0.1 * (efg_edge + tov_edge + oreb_edge + ft_edge)
    )
    spread_team_base = _clip_abs(spread_team_base_raw, LEGACY_TEAM_BASE_CAP)

    spread_injury_rotation = _clip_abs(
        SPREAD_INJURY_SCALE * (away.spread_injury_cost - home.spread_injury_cost),
        5.0,
    )

    spread_schedule_raw = HOME_COURT_BASE + REST_EDGE_POINTS * (home.days_rest - away.days_rest)
    if home.is_b2b_second_leg:
        spread_schedule_raw -= B2B_SECOND_LEG_POINTS
    if away.is_b2b_second_leg:
        spread_schedule_raw += B2B_SECOND_LEG_POINTS
    spread_schedule_raw -= 0.3 * home.travel_penalty
    spread_schedule_raw += 0.3 * away.travel_penalty
    if home.high_altitude:
        spread_schedule_raw += ALTITUDE_POINTS
    spread_schedule = max(min(spread_schedule_raw, 5.0), -3.0)

    three_rate_edge = (home.fg3a_rate - away.fg3a_rate) * 4.0
    oreb_matchup_adv = (home.oreb_rate - (1.0 - away.dreb_rate)) - (away.oreb_rate - (1.0 - home.dreb_rate))
    ball_security_edge = away.tov_rate - home.tov_rate
    turnover_pressure_edge = home.steal_rate - away.steal_rate
    spread_matchup_raw = (
        LEGACY_MATCHUP_WEIGHTS["three_rate_edge"] * three_rate_edge
        + LEGACY_MATCHUP_WEIGHTS["oreb_matchup_adv"] * oreb_matchup_adv
        + LEGACY_MATCHUP_WEIGHTS["ball_security_edge"] * ball_security_edge
        + LEGACY_MATCHUP_WEIGHTS["turnover_pressure_edge"] * turnover_pressure_edge
    )
    spread_matchup = _clip_abs(spread_matchup_raw, LEGACY_MATCHUP_CAP)

    recent_team_adj = 0.6 * (netrtg_last10_diff - netrtg_diff)
    recent_player_adj = 0.4 * (home.player_form_shift - away.player_form_shift)
    spread_recent_form = _clip_abs(recent_team_adj + recent_player_adj, LEGACY_RECENT_FORM_CAP)

    raw_sum = (
        spread_team_base
        + spread_injury_rotation
        + spread_schedule
        + spread_matchup
        + spread_recent_form
    )
    spread_extreme_gap_adjustment = compute_legacy_extreme_gap_adjustment(raw_sum)
    fair_spread_home_raw = raw_sum + spread_extreme_gap_adjustment
    return {
        "fair_spread_home_raw": round(float(fair_spread_home_raw), 4),
        "spread_extreme_gap_adjustment": round(float(spread_extreme_gap_adjustment), 4),
        "spread_team_base": round(float(spread_team_base), 4),
        "spread_injury_rotation": round(float(spread_injury_rotation), 4),
        "spread_schedule": round(float(spread_schedule), 4),
        "spread_matchup": round(float(spread_matchup), 4),
        "spread_recent_form": round(float(spread_recent_form), 4),
    }


def price_single_game_legacy(
    game,
    player_context,
    team_stats,
    injury_report: InjuryReport,
    schedule_contexts,
    data_freshness_score: float,
    market_line,
) -> PricingResult:
    warnings: list[str] = list(injury_report.warnings)
    try:
        home_schedule = schedule_contexts[(game.game_id, game.home_team)]
        away_schedule = schedule_contexts[(game.game_id, game.away_team)]
        home_player_metrics = build_team_player_metrics(
            player_context,
            game.home_team,
            injury_report.entries_for_team(game.home_team),
        )
        away_player_metrics = build_team_player_metrics(
            player_context,
            game.away_team,
            injury_report.entries_for_team(game.away_team),
        )
        warnings.extend(home_player_metrics.warnings)
        warnings.extend(away_player_metrics.warnings)

        home_snapshot = build_team_snapshot(game.home_team, team_stats, home_schedule, home_player_metrics)
        away_snapshot = build_team_snapshot(game.away_team, team_stats, away_schedule, away_player_metrics)

        spread_result = price_spread_legacy(home_snapshot, away_snapshot)
        fair_spread_home_raw = spread_result["fair_spread_home_raw"]
        market_implied_spread_home = (
            market_line.market_implied_spread_home_close if market_line is not None else None
        )
        spread_adjustment = apply_market_spread_shrinkage_legacy(
            fair_spread_home_raw,
            market_implied_spread_home,
        )
        fair_spread_home = spread_adjustment["fair_spread_home"]
        total_result = price_total(
            home_snapshot,
            away_snapshot,
            team_stats.league_avg_defrtg(),
            fair_spread_home_raw,
            game.game_date,
            market_total_input=market_line.market_total_close if market_line is not None else None,
        )
        fair_total = total_result["fair_total"]
        expected_home_points = (fair_total + fair_spread_home) / 2.0
        expected_away_points = fair_total - expected_home_points

        warnings.extend(sanity_warnings(fair_spread_home, fair_total, expected_home_points, expected_away_points))
        if any("outside sanity range" in warning for warning in warnings):
            return apply_market_metadata(
                no_price_result(
                    game_date=game.game_date.isoformat(),
                    game_id=game.game_id,
                    away_team=game.away_team,
                    home_team=game.home_team,
                    game_time_et=game.game_time_et,
                    warnings=unique_warnings(warnings),
                    data_freshness_score=data_freshness_score,
                    injury_data_status=injury_report.status_label,
                    selected_injury_report_timestamp_et=_injury_timestamp_text(injury_report),
                    injury_report_url=injury_report.source_url,
                    data_cutoff_date_et=team_stats.cutoff_date_et.isoformat(),
                ),
                market_line,
            )

        confidence, confidence_warnings = determine_confidence(
            home_snapshot,
            away_snapshot,
            player_context,
            injury_report,
            data_freshness_score,
        )
        warnings.extend(confidence_warnings)
        pricing_status = "PASS_LOW_CONFIDENCE" if confidence == "low" else "PRICED"

        result = PricingResult(
            game_date=game.game_date.isoformat(),
            game_id=game.game_id,
            away_team=game.away_team,
            home_team=game.home_team,
            game_time_et=game.game_time_et,
            pricing_status=pricing_status,
            confidence=confidence,
            fair_spread_home_raw=fair_spread_home_raw,
            spread_extreme_gap_adjustment=spread_result["spread_extreme_gap_adjustment"],
            fair_spread_home=fair_spread_home,
            spread_market_shrinkage=spread_adjustment["spread_market_shrinkage"],
            spread_edge_decay=spread_adjustment["spread_edge_decay"],
            fair_total_raw=total_result["fair_total_raw"],
            fair_total=fair_total,
            fair_total_pre_feature=total_result["fair_total_pre_feature"],
            fair_total_pre_offset=total_result["fair_total_pre_offset"],
            expected_home_points=round(expected_home_points, 4),
            expected_away_points=round(expected_away_points, 4),
            spread_team_base=spread_result["spread_team_base"],
            spread_injury_rotation=spread_result["spread_injury_rotation"],
            spread_schedule=spread_result["spread_schedule"],
            spread_matchup=spread_result["spread_matchup"],
            spread_recent_form=spread_result["spread_recent_form"],
            total_base_total=total_result["total_base_total"],
            total_base_offset=total_result["total_base_offset"],
            total_feature_adjustment=total_result["total_feature_adjustment"],
            total_uplift_cooldown_adjustment=total_result["total_uplift_cooldown_adjustment"],
            total_regression_feature_adjustment=total_result["total_regression_feature_adjustment"],
            total_offset_triggered=total_result["total_offset_triggered"],
            total_shot_ft=total_result["total_shot_ft"],
            total_environment_uplift=total_result["total_environment_uplift"],
            total_injury_rotation=total_result["total_injury_rotation"],
            total_schedule=total_result["total_schedule"],
            total_endgame_variance=total_result["total_endgame_variance"],
            total_market_shrinkage=total_result["total_market_shrinkage"],
            expected_pace=total_result["expected_pace"],
            expected_combined_efficiency=total_result["expected_combined_efficiency"],
            total_recent_acceleration=total_result["total_recent_acceleration"],
            total_weak_defense_team_count=total_result["total_weak_defense_team_count"],
            total_elite_offense_team_count=total_result["total_elite_offense_team_count"],
            total_spread_disparity=total_result["total_spread_disparity"],
            total_environment_triggered=total_result["total_environment_triggered"],
            total_opponent_defense_context=total_result["total_opponent_defense_context"],
            total_b2b_context=total_result["total_b2b_context"],
            total_recent_scoring_context=total_result["total_recent_scoring_context"],
            total_recent_points_allowed_context=total_result["total_recent_points_allowed_context"],
            total_defense_scoring_interaction_context=total_result["total_defense_scoring_interaction_context"],
            total_recent_window_weight=total_result["total_recent_window_weight"],
            total_large_adjustment_flag=total_result["total_large_adjustment_flag"],
            total_cooldown_flag_count=total_result["total_cooldown_flag_count"],
            injury_data_status=injury_report.status_label,
            selected_injury_report_timestamp_et=_injury_timestamp_text(injury_report),
            injury_report_url=injury_report.source_url,
            data_cutoff_date_et=team_stats.cutoff_date_et.isoformat(),
            data_freshness_score=data_freshness_score,
            warnings=unique_warnings(warnings),
        )
        return apply_market_metadata(result, market_line)
    except Exception as exc:
        return apply_market_metadata(
            no_price_result(
                game_date=game.game_date.isoformat(),
                game_id=game.game_id,
                away_team=game.away_team,
                home_team=game.home_team,
                game_time_et=game.game_time_et,
                warnings=unique_warnings(warnings + [f"Legacy pricing failed: {exc}"]),
                data_freshness_score=data_freshness_score,
                injury_data_status=injury_report.status_label,
                selected_injury_report_timestamp_et=_injury_timestamp_text(injury_report),
                injury_report_url=injury_report.source_url,
                data_cutoff_date_et=team_stats.cutoff_date_et.isoformat(),
            ),
            market_line,
        )


def inject_report_note(content: str, title: str) -> str:
    if content.startswith(title):
        return content.replace(title, f"{title}\n\n{LEGACY_NOTE}", 1)
    return f"{LEGACY_NOTE}\n\n{content}"


def main() -> int:
    args = parse_args()
    game_date = datetime.strptime(args.game_date, "%Y-%m-%d").date()
    output_dir = args.output_dir.expanduser().resolve()

    games = fetch_games_for_date(game_date)
    if not games:
        raise SystemExit(f"No games found for {args.game_date}.")

    market_lines = fetch_espn_market_lines_for_games(games)
    player_stats = fetch_player_stats_bundle(game_date)
    player_context = load_player_context(player_stats)
    team_stats = fetch_team_stats_bundle(game_date)
    schedule_contexts = build_schedule_contexts(game_date, games)
    raw_injury_reports = fetch_injury_reports_for_games(games, force_refresh=True)

    aligned_injury_reports: dict[str, InjuryReport] = {}
    for game in games:
        key = game.game_id or f"{game.game_date.isoformat()}:{game.away_team}@{game.home_team}"
        report = raw_injury_reports.get(key)
        if report is None:
            report = InjuryReport(
                reliable=False,
                report_date=None,
                warnings=[f"No injury report selection found for {game.away_team} @ {game.home_team}."],
            )
        aligned_injury_reports[key] = align_injury_report_to_rosters(report, player_context)

    results: list[PricingResult] = []
    data_cutoff_date_et = _data_cutoff_text(team_stats, player_stats)
    for game in games:
        key = game.game_id or f"{game.game_date.isoformat()}:{game.away_team}@{game.home_team}"
        injury_report = aligned_injury_reports[key]
        data_freshness_score = compute_data_freshness_score(player_context, team_stats, injury_report)
        market_line = market_lines.get((game.away_team, game.home_team))

        if not injury_report.reliable:
            warnings = unique_warnings(injury_report.warnings)
            result = no_price_result(
                game_date=game.game_date.isoformat(),
                game_id=game.game_id,
                away_team=game.away_team,
                home_team=game.home_team,
                game_time_et=game.game_time_et,
                warnings=warnings,
                data_freshness_score=data_freshness_score,
                injury_data_status=injury_report.status_label,
                selected_injury_report_timestamp_et=_injury_timestamp_text(injury_report),
                injury_report_url=injury_report.source_url,
                data_cutoff_date_et=data_cutoff_date_et,
            )
            results.append(apply_market_metadata(result, market_line))
            continue

        results.append(
            price_single_game_legacy(
                game,
                player_context,
                team_stats,
                injury_report,
                schedule_contexts,
                data_freshness_score,
                market_line,
            )
        )

    csv_path, json_path = write_batch_outputs(results, output_dir, game_date.isoformat())
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    date_label = args.game_date.replace("-", "_")
    detailed_path = report_dir / f"nba_{date_label}_pricing_report_detailed_old_model_zh.md"
    user_path = report_dir / f"nba_{date_label}_pricing_report_user_friendly_old_model_zh.md"
    detailed_title = f"# NBA {args.game_date} 定价报告（详细版）"
    user_title = f"# NBA {args.game_date} 定价报告（用户版）"
    detailed_path.write_text(
        inject_report_note(
            report_renderer.build_detailed_report(rows, output_dir=output_dir, report_dir=report_dir),
            detailed_title,
        ),
        encoding="utf-8",
    )
    user_path.write_text(
        inject_report_note(
            report_renderer.build_user_report(rows, output_dir=output_dir, report_dir=report_dir),
            user_title,
        ),
        encoding="utf-8",
    )

    priced = sum(1 for row in rows if row.get("pricing_status") == "PRICED")
    low = sum(1 for row in rows if row.get("pricing_status") == "PASS_LOW_CONFIDENCE")
    print(f"total_games={len(rows)}")
    print(f"priced={priced}")
    print(f"pass_low_confidence={low}")
    print(csv_path)
    print(json_path)
    print(detailed_path)
    print(user_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
