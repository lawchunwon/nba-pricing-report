#!/usr/bin/env python3

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from pricing.benchmark import generate_benchmark_review_artifacts
from pricing.constants import BENCHMARK_DATES, DEFAULT_OUTPUT_DIR, ET, SANITY_LIMITS, TEAM_ABBR_TO_FULL_NAME
from pricing.market_review import generate_market_review_artifacts
from pricing.output import PricingResult, no_price_result, print_terminal_summary, write_batch_outputs
from pricing.player_model import (
    PlayerContext,
    build_team_player_metrics,
    load_player_context,
    normalize_player_name,
)
from pricing.providers import (
    MarketLine,
    GameInfo,
    InjuryEntry,
    InjuryReport,
    PlayerStatsBundle,
    TeamStatsBundle,
    build_schedule_contexts,
    fetch_espn_market_lines_for_games,
    fetch_games_for_date,
    fetch_injury_reports_for_games,
    fetch_player_stats_bundle,
    fetch_team_stats_bundle,
    normalize_team_key,
    team_full_name,
)
from pricing.spread_model import TeamSnapshot, apply_market_spread_shrinkage, build_team_snapshot, price_spread
from pricing.total_model import price_total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Price NBA spread and total lines for a single game or a slate.")
    parser.add_argument("--game-date", required=True, type=parse_game_date, help="NBA official schedule date in ET.")
    parser.add_argument("--home-team", help="Home team abbreviation or full name.")
    parser.add_argument("--away-team", help="Away team abbreviation or full name.")
    parser.add_argument("--all-games", action="store_true", help="Price every scheduled game on --game-date.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if args.all_games:
        if args.home_team or args.away_team:
            parser.error("Use either --all-games or --home-team/--away-team, not both.")
    else:
        if not args.home_team or not args.away_team:
            parser.error("Single-game mode requires both --home-team and --away-team.")
    return args


def parse_game_date(value: str):
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("game-date must be YYYY-MM-DD.") from exc


def resolve_team(team: str) -> str:
    team_abbr = normalize_team_key(team)
    if team_abbr not in TEAM_ABBR_TO_FULL_NAME:
        raise argparse.ArgumentTypeError(f"Unknown team value: {team}")
    return team_abbr


def build_synthetic_game(game_date, home_team: str, away_team: str) -> GameInfo:
    return GameInfo(
        game_id="",
        game_date=game_date,
        home_team=home_team,
        away_team=away_team,
        home_team_name=team_full_name(home_team),
        away_team_name=team_full_name(away_team),
        game_time_et="",
        tipoff_et=None,
        is_neutral=False,
    )


def compute_data_freshness_score(
    player_context: PlayerContext | None,
    team_stats: TeamStatsBundle | None,
    injury_report: InjuryReport | None,
) -> float:
    player_score = player_context.freshness_score if player_context else 0.0
    team_score = 1.0 if team_stats is not None else 0.0
    injury_score = 0.0
    if injury_report and injury_report.reliable:
        if injury_report.hours_before_tipoff is None:
            injury_score = 0.9
        elif injury_report.hours_before_tipoff <= 3.0:
            injury_score = 1.0
        elif injury_report.hours_before_tipoff <= 6.0:
            injury_score = 0.85
        else:
            injury_score = 0.7
    return round(0.5 * player_score + 0.3 * team_score + 0.2 * injury_score, 3)


def align_injury_report_to_rosters(injury_report: InjuryReport, player_context: PlayerContext) -> InjuryReport:
    roster_lookup: dict[str, set[str]] = {}
    for row in player_context.players[["TEAM_ABBREVIATION", "PLAYER_NAME"]].drop_duplicates().itertuples(index=False):
        roster_lookup.setdefault(normalize_player_name(row.PLAYER_NAME), set()).add(str(row.TEAM_ABBREVIATION))

    warnings = [warning for warning in injury_report.warnings if not warning.startswith("Unknown injury report team name")]
    aligned_entries: dict[str, list[InjuryEntry]] = {team: [] for team in injury_report.entries_by_team}

    for parsed_team, entries in injury_report.entries_by_team.items():
        for entry in entries:
            player_key = normalize_player_name(entry.player_name)
            matched_teams = roster_lookup.get(player_key, set())
            if parsed_team in matched_teams:
                target_team = parsed_team
            elif len(matched_teams) == 1:
                target_team = next(iter(matched_teams))
                warnings.append(f"Reassigned injury entry {entry.player_name} from {parsed_team} to {target_team}.")
            elif not matched_teams:
                warnings.append(f"Injury entry not found in official roster stats: {entry.player_name} ({parsed_team})")
                continue
            else:
                warnings.append(f"Ambiguous injury entry across rosters: {entry.player_name}")
                continue

            aligned_entries.setdefault(target_team, []).append(
                InjuryEntry(
                    team_abbr=target_team,
                    player_name=entry.player_name,
                    status=entry.status,
                    reason=entry.reason,
                    matchup=entry.matchup,
                )
            )

    deduped_entries: dict[str, list[InjuryEntry]] = {}
    for team, entries in aligned_entries.items():
        seen = set()
        deduped_entries[team] = []
        for entry in entries:
            key = (entry.player_name, entry.status, entry.reason, entry.matchup)
            if key in seen:
                continue
            seen.add(key)
            deduped_entries[team].append(entry)

    blockers = [
        warning
        for warning in warnings
        if warning.startswith("No official injury PDF found")
        or warning.startswith("No official injury PDF found on or before tipoff")
        or warning.startswith("Unable to parse any rows")
        or warning.startswith("Injury report date mismatch")
        or warning.startswith("Invalid injury status")
        or warning.startswith("Selected injury report missing team section")
        or warning.startswith("Too many non-available players on injury report")
    ]
    reliable = injury_report.report_date is not None and not blockers and injury_report.reliable
    return InjuryReport(
        reliable=reliable,
        report_date=injury_report.report_date,
        entries_by_team=deduped_entries,
        warnings=unique_warnings(warnings),
        source_url=injury_report.source_url,
        selected_timestamp_et=injury_report.selected_timestamp_et,
        selection_reason=injury_report.selection_reason,
        hours_before_tipoff=injury_report.hours_before_tipoff,
    )


def determine_confidence(
    home_snapshot: TeamSnapshot,
    away_snapshot: TeamSnapshot,
    player_context: PlayerContext,
    injury_report: InjuryReport,
    data_freshness_score: float,
) -> tuple[str, list[str]]:
    warnings: list[str] = []
    questionable_core_count = (
        home_snapshot.core_questionable_or_doubtful + away_snapshot.core_questionable_or_doubtful
    )
    if questionable_core_count >= 2:
        warnings.append("Two or more core players are questionable/doubtful.")
    if min(home_snapshot.games_played, away_snapshot.games_played) < 8:
        warnings.append("One or both teams have played fewer than 8 games.")
    if not player_context.freshness_ok:
        warnings.append("Official player stats freshness check failed.")
    if injury_report.hours_before_tipoff is not None and injury_report.hours_before_tipoff > 6.0:
        warnings.append("Selected injury report is more than 6 hours before tipoff.")

    if warnings:
        return "low", warnings
    if (
        data_freshness_score >= 0.9
        and min(home_snapshot.games_played, away_snapshot.games_played) >= 20
        and questionable_core_count == 0
    ):
        return "high", warnings
    return "medium", warnings


def sanity_warnings(fair_spread_home: float, fair_total: float, expected_home_points: float, expected_away_points: float) -> list[str]:
    warnings: list[str] = []
    if not (SANITY_LIMITS["fair_total"][0] <= fair_total <= SANITY_LIMITS["fair_total"][1]):
        warnings.append(f"fair_total {fair_total:.2f} outside sanity range.")
    if not (SANITY_LIMITS["fair_spread"][0] <= fair_spread_home <= SANITY_LIMITS["fair_spread"][1]):
        warnings.append(f"fair_spread_home {fair_spread_home:.2f} outside sanity range.")
    if not (SANITY_LIMITS["team_points"][0] <= expected_home_points <= SANITY_LIMITS["team_points"][1]):
        warnings.append(f"expected_home_points {expected_home_points:.2f} outside sanity range.")
    if not (SANITY_LIMITS["team_points"][0] <= expected_away_points <= SANITY_LIMITS["team_points"][1]):
        warnings.append(f"expected_away_points {expected_away_points:.2f} outside sanity range.")
    return warnings


def unique_warnings(warnings: list[str]) -> list[str]:
    return [warning for warning in dict.fromkeys(warnings) if warning]


def apply_market_metadata(result: PricingResult, market_line: MarketLine | None) -> PricingResult:
    if market_line is None:
        return result

    result.market_source = market_line.market_source
    result.market_spread_input = market_line.market_home_close_line
    result.market_total_input = market_line.market_total_close
    if result.fair_spread_home is not None and market_line.market_implied_spread_home_close is not None:
        result.edge_spread = round(result.fair_spread_home - market_line.market_implied_spread_home_close, 4)
    if result.fair_total is not None and market_line.market_total_close is not None:
        result.edge_total = round(result.fair_total - market_line.market_total_close, 4)
    return result


def price_single_game(
    game: GameInfo,
    player_context: PlayerContext,
    team_stats: TeamStatsBundle,
    injury_report: InjuryReport,
    schedule_contexts,
    data_freshness_score: float,
    market_line: MarketLine | None,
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

        spread_result = price_spread(home_snapshot, away_snapshot)
        fair_spread_home_raw = spread_result["fair_spread_home_raw"]
        market_implied_spread_home = (
            market_line.market_implied_spread_home_close if market_line is not None else None
        )
        spread_adjustment = apply_market_spread_shrinkage(
            fair_spread_home_raw,
            market_implied_spread_home,
            spread_team_base=spread_result["spread_team_base"],
        )
        fair_spread_home = spread_adjustment["fair_spread_home"]
        spread_market_shrinkage = spread_adjustment["spread_market_shrinkage"]
        spread_edge_decay = spread_adjustment["spread_edge_decay"]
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

        return PricingResult(
            game_date=game.game_date.isoformat(),
            game_id=game.game_id,
            away_team=game.away_team,
            home_team=game.home_team,
            game_time_et=game.game_time_et,
            pricing_status=pricing_status,
            confidence=confidence,
            fair_spread_home_raw=fair_spread_home_raw,
            spread_extreme_gap_adjustment=spread_result["spread_extreme_gap_adjustment"],
            spread_favorite_cooldown=spread_result["spread_favorite_cooldown"],
            fair_spread_home=fair_spread_home,
            spread_market_shrinkage=spread_market_shrinkage,
            spread_edge_decay=spread_edge_decay,
            spread_flip_guard_applied=bool(spread_adjustment["spread_flip_guard_applied"]),
            spread_flip_guard_stage=int(spread_adjustment["spread_flip_guard_stage"]),
            fair_total_raw=total_result["fair_total_raw"],
            fair_total=fair_total,
            fair_total_pre_feature=total_result["fair_total_pre_feature"],
            fair_total_pre_offset=total_result["fair_total_pre_offset"],
            expected_home_points=round(expected_home_points, 4),
            expected_away_points=round(expected_away_points, 4),
            spread_team_base_raw=spread_result["spread_team_base_raw"],
            spread_team_base=spread_result["spread_team_base"],
            spread_team_base_netrtg_diff=spread_result["spread_team_base_netrtg_diff"],
            spread_team_base_offrtg_diff=spread_result["spread_team_base_offrtg_diff"],
            spread_team_base_defrtg_diff=spread_result["spread_team_base_defrtg_diff"],
            spread_team_base_last10_netrtg_diff=spread_result["spread_team_base_last10_netrtg_diff"],
            spread_team_base_home_away_split_adj=spread_result["spread_team_base_home_away_split_adj"],
            spread_team_base_efg_edge=spread_result["spread_team_base_efg_edge"],
            spread_team_base_ft_edge=spread_result["spread_team_base_ft_edge"],
            spread_injury_rotation=spread_result["spread_injury_rotation"],
            home_spread_injury_cost=spread_result["home_spread_injury_cost"],
            away_spread_injury_cost=spread_result["away_spread_injury_cost"],
            home_total_injury_shift=spread_result["home_total_injury_shift"],
            away_total_injury_shift=spread_result["away_total_injury_shift"],
            home_pace_injury_drag=spread_result["home_pace_injury_drag"],
            away_pace_injury_drag=spread_result["away_pace_injury_drag"],
            home_injury_impact_players=home_player_metrics.injury_impact_players,
            away_injury_impact_players=away_player_metrics.injury_impact_players,
            spread_schedule=spread_result["spread_schedule"],
            home_days_rest=home_snapshot.days_rest,
            away_days_rest=away_snapshot.days_rest,
            home_recent_games_in_4_nights=home_snapshot.recent_games_in_4_nights,
            away_recent_games_in_4_nights=away_snapshot.recent_games_in_4_nights,
            home_is_b2b_second_leg=home_snapshot.is_b2b_second_leg,
            away_is_b2b_second_leg=away_snapshot.is_b2b_second_leg,
            home_travel_penalty=round(home_snapshot.travel_penalty, 4),
            away_travel_penalty=round(away_snapshot.travel_penalty, 4),
            spread_schedule_home_court=spread_result["spread_schedule_home_court"],
            spread_schedule_rest_edge=spread_result["spread_schedule_rest_edge"],
            spread_schedule_home_b2b_penalty=spread_result["spread_schedule_home_b2b_penalty"],
            spread_schedule_away_b2b_bonus=spread_result["spread_schedule_away_b2b_bonus"],
            spread_schedule_home_travel_penalty=spread_result["spread_schedule_home_travel_penalty"],
            spread_schedule_away_travel_bonus=spread_result["spread_schedule_away_travel_bonus"],
            spread_schedule_altitude=spread_result["spread_schedule_altitude"],
            spread_matchup=spread_result["spread_matchup"],
            home_fg3a_rate=spread_result["home_fg3a_rate"],
            away_fg3a_rate=spread_result["away_fg3a_rate"],
            spread_matchup_fg3a_rate_diff=spread_result["spread_matchup_fg3a_rate_diff"],
            spread_possession_paint_raw=spread_result["spread_possession_paint_raw"],
            spread_oreb_matchup_adv=spread_result["spread_oreb_matchup_adv"],
            spread_rebound_control_edge=spread_result["spread_rebound_control_edge"],
            spread_ball_security_edge=spread_result["spread_ball_security_edge"],
            spread_turnover_pressure_edge=spread_result["spread_turnover_pressure_edge"],
            spread_paint_pressure_edge=spread_result["spread_paint_pressure_edge"],
            spread_possession_paint=spread_result["spread_possession_paint"],
            spread_recent_form=spread_result["spread_recent_form"],
            home_player_form_shift=spread_result["home_player_form_shift"],
            away_player_form_shift=spread_result["away_player_form_shift"],
            spread_recent_team_adj=spread_result["spread_recent_team_adj"],
            spread_recent_player_adj=spread_result["spread_recent_player_adj"],
            spread_recent_form_pre_cap=spread_result["spread_recent_form_pre_cap"],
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
            market_source=market_line.market_source if market_line is not None else None,
            market_spread_input=market_line.market_home_close_line if market_line is not None else None,
            market_total_input=market_line.market_total_close if market_line is not None else None,
            edge_spread=(
                round(fair_spread_home - market_implied_spread_home, 4)
                if market_implied_spread_home is not None
                else None
            ),
            edge_total=(
                round(fair_total - market_line.market_total_close, 4)
                if market_line is not None and market_line.market_total_close is not None
                else None
            ),
            warnings=unique_warnings(warnings),
        )
    except Exception as exc:
        warnings.append(f"Pricing pipeline failed: {exc}")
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


def _injury_timestamp_text(injury_report: InjuryReport | None) -> str | None:
    if injury_report is None or injury_report.selected_timestamp_et is None:
        return None
    return injury_report.selected_timestamp_et.isoformat()


def _data_cutoff_text(
    team_stats: TeamStatsBundle | None,
    player_stats: PlayerStatsBundle | None,
) -> str | None:
    if team_stats is not None:
        return team_stats.cutoff_date_et.isoformat()
    if player_stats is not None:
        return player_stats.cutoff_date_et.isoformat()
    return None


def _is_historical_game_date(game_date) -> bool:
    return game_date < datetime.now(ET).date()


def main() -> int:
    args = parse_args()
    game_date = args.game_date

    if args.all_games:
        requested_home = requested_away = None
    else:
        requested_home = resolve_team(args.home_team)
        requested_away = resolve_team(args.away_team)

    try:
        schedule_games = fetch_games_for_date(game_date)
    except Exception as exc:
        if args.all_games:
            raise SystemExit(f"Failed to fetch official schedule for {game_date.isoformat()}: {exc}") from exc
        synthetic = build_synthetic_game(game_date, requested_home, requested_away)
        result = no_price_result(
            game_date=game_date.isoformat(),
            game_id=synthetic.game_id,
            away_team=synthetic.away_team,
            home_team=synthetic.home_team,
            game_time_et=synthetic.game_time_et,
            warnings=[f"Official schedule fetch failed: {exc}"],
            data_freshness_score=0.0,
            injury_data_status="unreliable",
        )
        print_terminal_summary([result])
        return 0

    if args.all_games:
        target_games = schedule_games
    else:
        matching_game = next(
            (
                game
                for game in schedule_games
                if game.home_team == requested_home and game.away_team == requested_away
            ),
            None,
        )
        if matching_game is None:
            result = no_price_result(
                game_date=game_date.isoformat(),
                game_id="",
                away_team=requested_away,
                home_team=requested_home,
                game_time_et="",
                warnings=[
                    f"Matchup {requested_away} @ {requested_home} was not found on the official schedule for {game_date.isoformat()}."
                ],
                data_freshness_score=0.0,
                injury_data_status="unreliable",
            )
            print_terminal_summary([result])
            return 0
        target_games = [matching_game]

    if args.all_games and not target_games:
        print_terminal_summary([])
        csv_path, json_path = write_batch_outputs([], args.output_dir, game_date.isoformat())
        print(f"Wrote {csv_path}")
        print(f"Wrote {json_path}")
        return 0

    player_stats = None
    player_context = None
    team_stats = None
    schedule_contexts = None
    market_lines: dict[tuple[str, str], MarketLine] = {}
    global_warnings: list[str] = []

    try:
        market_lines = fetch_espn_market_lines_for_games(target_games)
    except Exception as exc:
        global_warnings.append(f"ESPN/DraftKings market line fetch failed: {exc}")

    try:
        player_stats = fetch_player_stats_bundle(game_date)
        player_context = load_player_context(player_stats)
    except Exception as exc:
        global_warnings.append(f"Official player stats fetch failed: {exc}")

    try:
        team_stats = fetch_team_stats_bundle(game_date)
    except Exception as exc:
        global_warnings.append(f"Official team stats fetch failed: {exc}")

    if team_stats is not None:
        try:
            schedule_contexts = build_schedule_contexts(game_date, target_games)
        except Exception as exc:
            global_warnings.append(f"Schedule context build failed: {exc}")

    try:
        raw_injury_reports = fetch_injury_reports_for_games(target_games, force_refresh=True)
    except Exception as exc:
        global_warnings.append(f"Official injury report fetch failed: {exc}")
        raw_injury_reports = {
            (game.game_id or f"{game.game_date.isoformat()}:{game.away_team}@{game.home_team}"): InjuryReport(
                reliable=False,
                report_date=None,
                warnings=[f"Official injury report fetch failed: {exc}"],
                source_url="https://official.nba.com/nba-injury-report-2025-26-season/",
            )
            for game in target_games
        }

    aligned_injury_reports: dict[str, InjuryReport] = {}
    for game in target_games:
        key = game.game_id or f"{game.game_date.isoformat()}:{game.away_team}@{game.home_team}"
        report = raw_injury_reports.get(key)
        if report is None:
            report = InjuryReport(
                reliable=False,
                report_date=None,
                warnings=[f"No injury report selection found for {game.away_team} @ {game.home_team}."],
                source_url="https://official.nba.com/nba-injury-report-2025-26-season/",
            )
        if player_context is not None:
            report = align_injury_report_to_rosters(report, player_context)
        aligned_injury_reports[key] = report

    results: list[PricingResult] = []
    data_cutoff_date_et = _data_cutoff_text(team_stats, player_stats)
    for game in target_games:
        key = game.game_id or f"{game.game_date.isoformat()}:{game.away_team}@{game.home_team}"
        injury_report = aligned_injury_reports[key]
        data_freshness_score = compute_data_freshness_score(player_context, team_stats, injury_report)
        market_line = market_lines.get((game.away_team, game.home_team))

        if player_context is None or team_stats is None or schedule_contexts is None:
            warnings = unique_warnings(global_warnings + injury_report.warnings)
            results.append(
                apply_market_metadata(
                no_price_result(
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
                ),
                market_line,
                )
            )
            continue

        if not injury_report.reliable:
            warnings = unique_warnings(global_warnings + injury_report.warnings)
            results.append(
                apply_market_metadata(
                no_price_result(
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
                ),
                market_line,
                )
            )
            continue

        results.append(
            price_single_game(
                game,
                player_context,
                team_stats,
                injury_report,
                schedule_contexts,
                data_freshness_score,
                market_line,
            )
        )

    print_terminal_summary(results)
    if args.all_games:
        csv_path, json_path = write_batch_outputs(results, args.output_dir, game_date.isoformat())
        print(f"Wrote {csv_path}")
        print(f"Wrote {json_path}")
        if _is_historical_game_date(game_date):
            artifacts, review_warnings = generate_market_review_artifacts(
                game_date=game_date,
                results=results,
                market_lines=market_lines,
                output_dir=args.output_dir,
            )
            for warning in review_warnings:
                print(f"Warning: {warning}")
            if artifacts is not None:
                comparison_csv, comparison_json, report_path = artifacts
                print(f"Wrote {comparison_csv}")
                print(f"Wrote {comparison_json}")
                print(f"Wrote {report_path}")
        if game_date.isoformat() in BENCHMARK_DATES:
            benchmark_artifacts, benchmark_warnings = generate_benchmark_review_artifacts(args.output_dir)
            for warning in benchmark_warnings:
                print(f"Warning: {warning}")
            if benchmark_artifacts is not None:
                benchmark_csv, benchmark_json, benchmark_report = benchmark_artifacts
                print(f"Wrote {benchmark_csv}")
                print(f"Wrote {benchmark_json}")
                print(f"Wrote {benchmark_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
