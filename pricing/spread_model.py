from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import (
    ALTITUDE_POINTS,
    B2B_SECOND_LEG_POINTS,
    HOME_COURT_BASE,
    REST_EDGE_POINTS,
    SPREAD_CAPS,
    SPREAD_EDGE_DECAY_CAP,
    SPREAD_EDGE_DECAY_FACTOR,
    SPREAD_EDGE_DECAY_THRESHOLD,
    SPREAD_FAVORITE_COOLDOWN_CAP,
    SPREAD_FAVORITE_COOLDOWN_QUADRATIC_FACTOR,
    SPREAD_FAVORITE_COOLDOWN_THRESHOLD,
    SPREAD_FAVORITE_SUPPORT_DISCOUNT_FLOOR,
    SPREAD_FAVORITE_SUPPORT_INJURY_DIVISOR,
    SPREAD_FAVORITE_SUPPORT_POSSESSION_DIVISOR,
    SPREAD_FLIP_GUARD_MIN_ABS,
    SPREAD_FLIP_GUARD_RAW_SHARE,
    SPREAD_FLIP_GUARD_THRESHOLD,
    SPREAD_HIGH_CONFIDENCE_NO_FLIP_THRESHOLD,
    SPREAD_HIGH_CONFIDENCE_TEAM_BASE_THRESHOLD,
    SPREAD_STAGE_ONE_CAP,
    SPREAD_STAGE_ONE_FACTOR,
    SPREAD_STAGE_ONE_RAW_SHARE_CAP,
    SPREAD_STAGE_ONE_THRESHOLD,
    SPREAD_INJURY_SCALE,
    SPREAD_POSSESSION_PAINT_WEIGHTS,
    SPREAD_STAGE_TWO_RAW_SHARE_CAP,
    SPREAD_PAINT_FALLBACK_DISCOUNT,
    SPREAD_PAINT_FALLBACK_FT_WEIGHT,
    SPREAD_PAINT_FALLBACK_OREB_WEIGHT,
    SPREAD_PAINT_FALLBACK_TWO_POINT_WEIGHT,
)
from .player_model import TeamPlayerMetrics
from .providers import ScheduleContext, TeamStatsBundle


@dataclass
class TeamSnapshot:
    team_abbr: str
    games_played: int
    offrtg_season: float
    defrtg_season: float
    netrtg_season: float
    pace_season: float
    offrtg_last5: float
    defrtg_last5: float
    pace_last5: float
    offrtg_last10: float
    defrtg_last10: float
    netrtg_last10: float
    pace_last10: float
    points_for_season: float
    points_for_last5: float
    points_for_last10: float
    points_allowed_proxy_season: float
    points_allowed_proxy_last5: float
    points_allowed_proxy_last10: float
    defense_rank: int
    weak_defense_pct: float
    side_netrtg_split: float
    efg_pct: float
    ft_rate: float
    oreb_rate: float
    dreb_rate: float
    reb_rate: float
    tov_rate: float
    steal_rate: float
    fg3a_rate: float
    two_point_rate: float
    paint_share: float
    paint_share_reliable: bool
    days_rest: int
    is_b2b_second_leg: bool
    recent_games_in_4_nights: int
    travel_penalty: float
    high_altitude: bool
    player_form_shift: float
    spread_injury_cost: float
    total_injury_shift: float
    pace_injury_drag: float
    core_questionable_or_doubtful: int


def build_team_snapshot(
    team_abbr: str,
    bundle: TeamStatsBundle,
    schedule_context: ScheduleContext,
    player_metrics: TeamPlayerMetrics,
) -> TeamSnapshot:
    season_base = _lookup_team_row(bundle.season_base, team_abbr)
    season_adv = _lookup_team_row(bundle.season_advanced, team_abbr)
    season_scoring = _safe_lookup_team_row(bundle.season_scoring, team_abbr)
    last5_base = _lookup_team_row(bundle.last5_base, team_abbr)
    last5_adv = _lookup_team_row(bundle.last5_advanced, team_abbr)
    last10_base = _lookup_team_row(bundle.last10_base, team_abbr)
    last10_adv = _lookup_team_row(bundle.last10_advanced, team_abbr)
    last10_scoring = _safe_lookup_team_row(bundle.last10_scoring, team_abbr)
    home_adv = _lookup_team_row(bundle.home_advanced, team_abbr)
    away_adv = _lookup_team_row(bundle.away_advanced, team_abbr)

    side_adv = home_adv if schedule_context.is_home else away_adv
    games_played = int(_row_value(season_base, "GP", default=0))
    fga = _row_value(season_base, "FGA", default=0.0)
    fg3a = _row_value(season_base, "FG3A", default=0.0)
    fta = _row_value(season_base, "FTA", default=0.0)
    oreb = _row_value(season_base, "OREB", default=0.0)
    dreb = _row_value(season_base, "DREB", default=0.0)
    reb = _row_value(season_base, "REB", default=oreb + dreb)
    tov = _row_value(season_base, "TOV", default=0.0)
    stl = _row_value(season_base, "STL", default=0.0)
    fgm = _row_value(season_base, "FGM", default=0.0)
    fg3m = _row_value(season_base, "FG3M", default=0.0)
    possessions = fga + 0.44 * fta + tov
    points_for_season = _row_value(season_base, "PTS", default=0.0)
    last10_fga = _row_value(last10_base, "FGA", default=fga)
    last10_fta = _row_value(last10_base, "FTA", default=fta)
    last10_tov = _row_value(last10_base, "TOV", default=tov)
    last10_oreb = _row_value(last10_base, "OREB", default=oreb)
    last10_dreb = _row_value(last10_base, "DREB", default=dreb)
    last10_reb = _row_value(last10_base, "REB", default=reb)
    last10_stl = _row_value(last10_base, "STL", default=stl)
    last10_fg3a = _row_value(last10_base, "FG3A", default=fg3a)
    last10_possessions = last10_fga + 0.44 * last10_fta + last10_tov
    points_for_last10 = _row_value(last10_base, "PTS", default=points_for_season)

    efg_pct = _row_value(season_adv, "EFG_PCT", default=((fgm + 0.5 * fg3m) / fga if fga else 0.0))
    ft_rate = _row_value(season_adv, "FTA_RATE", default=(fta / fga if fga else 0.0))
    oreb_rate = _blended_rate(
        season=_row_value(season_adv, "OREB_PCT", default=(oreb / reb if reb else 0.0)),
        recent=_row_value(last10_adv, "OREB_PCT", default=(last10_oreb / last10_reb if last10_reb else 0.0)),
    )
    dreb_rate = _blended_rate(
        season=_row_value(season_adv, "DREB_PCT", default=(dreb / reb if reb else 0.0)),
        recent=_row_value(last10_adv, "DREB_PCT", default=(last10_dreb / last10_reb if last10_reb else 0.0)),
    )
    reb_rate = _blended_rate(
        season=_row_value(season_adv, "REB_PCT", default=(reb / (2.0 * reb) if reb else 0.5)),
        recent=_row_value(last10_adv, "REB_PCT", default=(last10_reb / (2.0 * last10_reb) if last10_reb else 0.5)),
    )
    tov_rate = _blended_rate(
        season=_row_value(season_adv, "TM_TOV_PCT", default=(tov / possessions if possessions else 0.0)),
        recent=_row_value(last10_adv, "TM_TOV_PCT", default=(last10_tov / last10_possessions if last10_possessions else 0.0)),
    )
    steal_rate = _blended_rate(
        season=(stl / possessions if possessions else 0.0),
        recent=(last10_stl / last10_possessions if last10_possessions else 0.0),
    )
    fg3a_rate = fg3a / fga if fga else 0.0
    two_point_rate = ((fga - fg3a) / fga) if fga else 0.0
    paint_share_season, paint_share_season_reliable = _compute_paint_share(
        scoring_row=season_scoring,
        points=points_for_season,
        two_point_rate=two_point_rate,
        ft_rate=ft_rate,
        oreb_rate=oreb_rate,
    )
    paint_share_last10, paint_share_last10_reliable = _compute_paint_share(
        scoring_row=last10_scoring,
        points=points_for_last10,
        two_point_rate=((last10_fga - last10_fg3a) / last10_fga) if last10_fga else two_point_rate,
        ft_rate=_row_value(last10_adv, "FTA_RATE", default=ft_rate),
        oreb_rate=_row_value(last10_adv, "OREB_PCT", default=oreb_rate),
    )
    paint_share = _blended_rate(season=paint_share_season, recent=paint_share_last10)
    paint_share_reliable = paint_share_season_reliable and paint_share_last10_reliable
    defense_rank, weak_defense_pct = _defense_rank_context(bundle.season_advanced, team_abbr)

    pace_season = _row_value(season_adv, "PACE", default=0.0)
    pace_last5 = _row_value(last5_adv, "PACE", default=pace_season)
    pace_last10 = _row_value(last10_adv, "PACE", default=pace_season)
    defrtg_season = _row_value(season_adv, "DEF_RATING", default=0.0)
    defrtg_last5 = _row_value(last5_adv, "DEF_RATING", default=defrtg_season)
    defrtg_last10 = _row_value(last10_adv, "DEF_RATING", default=defrtg_season)

    points_for_last5 = _row_value(last5_base, "PTS", default=points_for_season)

    points_allowed_proxy_season = defrtg_season * pace_season / 100.0
    points_allowed_proxy_last5 = defrtg_last5 * pace_last5 / 100.0
    points_allowed_proxy_last10 = defrtg_last10 * pace_last10 / 100.0

    return TeamSnapshot(
        team_abbr=team_abbr,
        games_played=games_played,
        offrtg_season=_row_value(season_adv, "OFF_RATING", default=0.0),
        defrtg_season=defrtg_season,
        netrtg_season=_row_value(season_adv, "NET_RATING", default=0.0),
        pace_season=pace_season,
        offrtg_last5=_row_value(last5_adv, "OFF_RATING", default=_row_value(season_adv, "OFF_RATING", default=0.0)),
        defrtg_last5=defrtg_last5,
        pace_last5=pace_last5,
        offrtg_last10=_row_value(last10_adv, "OFF_RATING", default=_row_value(season_adv, "OFF_RATING", default=0.0)),
        defrtg_last10=defrtg_last10,
        netrtg_last10=_row_value(last10_adv, "NET_RATING", default=_row_value(season_adv, "NET_RATING", default=0.0)),
        pace_last10=pace_last10,
        points_for_season=points_for_season,
        points_for_last5=points_for_last5,
        points_for_last10=points_for_last10,
        points_allowed_proxy_season=points_allowed_proxy_season,
        points_allowed_proxy_last5=points_allowed_proxy_last5,
        points_allowed_proxy_last10=points_allowed_proxy_last10,
        defense_rank=defense_rank,
        weak_defense_pct=weak_defense_pct,
        side_netrtg_split=_row_value(side_adv, "NET_RATING", default=_row_value(season_adv, "NET_RATING", default=0.0)),
        efg_pct=efg_pct,
        ft_rate=ft_rate,
        oreb_rate=oreb_rate,
        dreb_rate=dreb_rate,
        reb_rate=reb_rate,
        tov_rate=tov_rate,
        steal_rate=steal_rate,
        fg3a_rate=fg3a_rate,
        two_point_rate=two_point_rate,
        paint_share=paint_share,
        paint_share_reliable=paint_share_reliable,
        days_rest=schedule_context.days_rest,
        is_b2b_second_leg=schedule_context.is_b2b_second_leg,
        recent_games_in_4_nights=schedule_context.recent_games_in_4_nights,
        travel_penalty=schedule_context.travel_penalty,
        high_altitude=schedule_context.high_altitude,
        player_form_shift=player_metrics.player_form_shift,
        spread_injury_cost=player_metrics.spread_injury_cost,
        total_injury_shift=player_metrics.total_injury_shift,
        pace_injury_drag=player_metrics.pace_injury_drag,
        core_questionable_or_doubtful=player_metrics.core_questionable_or_doubtful,
    )


def price_spread(home: TeamSnapshot, away: TeamSnapshot) -> dict[str, float]:
    netrtg_diff = home.netrtg_season - away.netrtg_season
    offrtg_diff = home.offrtg_season - away.offrtg_season
    defrtg_diff = home.defrtg_season - away.defrtg_season
    netrtg_last10_diff = home.netrtg_last10 - away.netrtg_last10

    home_away_split_adj = 0.15 * (home.side_netrtg_split - away.side_netrtg_split)
    efg_edge = (home.efg_pct - away.efg_pct) * 10.0
    ft_edge = (home.ft_rate - away.ft_rate) * 10.0

    spread_team_base_raw = (
        0.5 * netrtg_diff
        + 0.3 * ((offrtg_diff - defrtg_diff) / 2.0)
        + 0.2 * netrtg_last10_diff
        + home_away_split_adj
        + 0.1 * (efg_edge + ft_edge)
    )
    spread_team_base = _clip_abs(spread_team_base_raw, SPREAD_CAPS["team_base"])

    spread_injury_rotation = _clip_abs(
        SPREAD_INJURY_SCALE * (away.spread_injury_cost - home.spread_injury_cost),
        SPREAD_CAPS["injury_rotation"],
    )

    spread_schedule_home_court = float(HOME_COURT_BASE)
    spread_schedule_rest_edge = float(REST_EDGE_POINTS * (home.days_rest - away.days_rest))
    spread_schedule_home_b2b_penalty = float(-B2B_SECOND_LEG_POINTS if home.is_b2b_second_leg else 0.0)
    spread_schedule_away_b2b_bonus = float(B2B_SECOND_LEG_POINTS if away.is_b2b_second_leg else 0.0)
    spread_schedule_home_travel_penalty = float(-0.3 * home.travel_penalty)
    spread_schedule_away_travel_bonus = float(0.3 * away.travel_penalty)
    spread_schedule_altitude = float(ALTITUDE_POINTS if home.high_altitude else 0.0)
    spread_schedule_raw = (
        spread_schedule_home_court
        + spread_schedule_rest_edge
        + spread_schedule_home_b2b_penalty
        + spread_schedule_away_b2b_bonus
        + spread_schedule_home_travel_penalty
        + spread_schedule_away_travel_bonus
        + spread_schedule_altitude
    )
    spread_schedule = float(np.clip(spread_schedule_raw, *SPREAD_CAPS["schedule"]))

    spread_matchup_fg3a_rate_diff = home.fg3a_rate - away.fg3a_rate
    spread_matchup = spread_matchup_fg3a_rate_diff * 6.0

    oreb_matchup_adv = (home.oreb_rate - (1.0 - away.dreb_rate)) - (away.oreb_rate - (1.0 - home.dreb_rate))
    rebound_control_edge = home.reb_rate - away.reb_rate
    ball_security_edge = away.tov_rate - home.tov_rate
    turnover_pressure_edge = home.steal_rate - away.steal_rate
    paint_pressure_edge = home.paint_share - away.paint_share
    if not (home.paint_share_reliable and away.paint_share_reliable):
        paint_pressure_edge *= SPREAD_PAINT_FALLBACK_DISCOUNT
    spread_possession_paint_raw = (
        SPREAD_POSSESSION_PAINT_WEIGHTS["oreb_matchup_adv"] * oreb_matchup_adv
        + SPREAD_POSSESSION_PAINT_WEIGHTS["rebound_control_edge"] * rebound_control_edge
        + SPREAD_POSSESSION_PAINT_WEIGHTS["ball_security_edge"] * ball_security_edge
        + SPREAD_POSSESSION_PAINT_WEIGHTS["turnover_pressure_edge"] * turnover_pressure_edge
        + SPREAD_POSSESSION_PAINT_WEIGHTS["paint_pressure_edge"] * paint_pressure_edge
    )
    spread_possession_paint = _clip_abs(
        spread_possession_paint_raw,
        SPREAD_CAPS["possession_paint"],
    )

    recent_team_adj = 0.6 * (netrtg_last10_diff - netrtg_diff)
    recent_player_adj = 0.4 * (home.player_form_shift - away.player_form_shift)
    spread_recent_form_pre_cap = recent_team_adj + recent_player_adj
    spread_recent_form = _clip_abs(spread_recent_form_pre_cap, SPREAD_CAPS["recent_form"])

    raw_sum = (
        spread_team_base
        + spread_injury_rotation
        + spread_schedule
        + spread_matchup
        + spread_possession_paint
        + spread_recent_form
    )
    spread_extreme_gap_adjustment = compute_extreme_gap_adjustment(raw_sum)
    spread_favorite_cooldown = compute_favorite_cooldown_adjustment(
        raw_sum,
        spread_possession_paint=spread_possession_paint,
        spread_injury_rotation=spread_injury_rotation,
    )
    fair_spread_home_raw = raw_sum + spread_favorite_cooldown
    return {
        "spread_team_base_raw": round(float(spread_team_base_raw), 4),
        "spread_team_base": round(float(spread_team_base), 4),
        "spread_team_base_netrtg_diff": round(float(netrtg_diff), 4),
        "spread_team_base_offrtg_diff": round(float(offrtg_diff), 4),
        "spread_team_base_defrtg_diff": round(float(defrtg_diff), 4),
        "spread_team_base_last10_netrtg_diff": round(float(netrtg_last10_diff), 4),
        "spread_team_base_home_away_split_adj": round(float(home_away_split_adj), 4),
        "spread_team_base_efg_edge": round(float(efg_edge), 4),
        "spread_team_base_ft_edge": round(float(ft_edge), 4),
        "spread_injury_rotation": round(float(spread_injury_rotation), 4),
        "home_spread_injury_cost": round(float(home.spread_injury_cost), 4),
        "away_spread_injury_cost": round(float(away.spread_injury_cost), 4),
        "home_total_injury_shift": round(float(home.total_injury_shift), 4),
        "away_total_injury_shift": round(float(away.total_injury_shift), 4),
        "home_pace_injury_drag": round(float(home.pace_injury_drag), 4),
        "away_pace_injury_drag": round(float(away.pace_injury_drag), 4),
        "spread_schedule": round(float(spread_schedule), 4),
        "spread_schedule_home_court": round(float(spread_schedule_home_court), 4),
        "spread_schedule_rest_edge": round(float(spread_schedule_rest_edge), 4),
        "spread_schedule_home_b2b_penalty": round(float(spread_schedule_home_b2b_penalty), 4),
        "spread_schedule_away_b2b_bonus": round(float(spread_schedule_away_b2b_bonus), 4),
        "spread_schedule_home_travel_penalty": round(float(spread_schedule_home_travel_penalty), 4),
        "spread_schedule_away_travel_bonus": round(float(spread_schedule_away_travel_bonus), 4),
        "spread_schedule_altitude": round(float(spread_schedule_altitude), 4),
        "spread_matchup": round(float(spread_matchup), 4),
        "home_fg3a_rate": round(float(home.fg3a_rate), 4),
        "away_fg3a_rate": round(float(away.fg3a_rate), 4),
        "spread_matchup_fg3a_rate_diff": round(float(spread_matchup_fg3a_rate_diff), 4),
        "spread_possession_paint_raw": round(float(spread_possession_paint_raw), 4),
        "spread_oreb_matchup_adv": round(float(oreb_matchup_adv), 4),
        "spread_rebound_control_edge": round(float(rebound_control_edge), 4),
        "spread_ball_security_edge": round(float(ball_security_edge), 4),
        "spread_turnover_pressure_edge": round(float(turnover_pressure_edge), 4),
        "spread_paint_pressure_edge": round(float(paint_pressure_edge), 4),
        "spread_possession_paint": round(float(spread_possession_paint), 4),
        "spread_recent_form": round(float(spread_recent_form), 4),
        "home_player_form_shift": round(float(home.player_form_shift), 4),
        "away_player_form_shift": round(float(away.player_form_shift), 4),
        "spread_recent_team_adj": round(float(recent_team_adj), 4),
        "spread_recent_player_adj": round(float(recent_player_adj), 4),
        "spread_recent_form_pre_cap": round(float(spread_recent_form_pre_cap), 4),
        "spread_extreme_gap_adjustment": round(float(spread_extreme_gap_adjustment), 4),
        "spread_favorite_cooldown": round(float(spread_favorite_cooldown), 4),
        "fair_spread_home_raw": round(float(fair_spread_home_raw), 4),
    }


def compute_extreme_gap_adjustment(
    raw_sum: float,
) -> float:
    del raw_sum
    return 0.0


def compute_favorite_cooldown_adjustment(
    raw_sum: float,
    *,
    spread_possession_paint: float,
    spread_injury_rotation: float,
    threshold: float = SPREAD_FAVORITE_COOLDOWN_THRESHOLD,
    factor: float = SPREAD_FAVORITE_COOLDOWN_QUADRATIC_FACTOR,
    cap: float = SPREAD_FAVORITE_COOLDOWN_CAP,
) -> float:
    excess = max(abs(raw_sum) - threshold, 0.0)
    if excess <= 0.0:
        return 0.0
    base_cooldown = min(factor * excess * excess, cap)
    support_ratio = max(
        abs(spread_possession_paint) / SPREAD_FAVORITE_SUPPORT_POSSESSION_DIVISOR,
        abs(spread_injury_rotation) / SPREAD_FAVORITE_SUPPORT_INJURY_DIVISOR,
    )
    support_discount = max(
        SPREAD_FAVORITE_SUPPORT_DISCOUNT_FLOOR,
        1.0 - 0.5 * min(support_ratio, 1.0),
    )
    return float(-np.sign(raw_sum) * base_cooldown * support_discount)


def apply_market_spread_shrinkage(
    fair_spread_home_raw: float,
    market_implied_spread_home: float | None,
    *,
    spread_team_base: float = 0.0,
    threshold: float = SPREAD_STAGE_ONE_THRESHOLD,
    factor: float = SPREAD_STAGE_ONE_FACTOR,
    cap: float = SPREAD_STAGE_ONE_CAP,
    decay_threshold: float = SPREAD_EDGE_DECAY_THRESHOLD,
    decay_factor: float = SPREAD_EDGE_DECAY_FACTOR,
    decay_cap: float = SPREAD_EDGE_DECAY_CAP,
) -> dict[str, float | bool | int]:
    if market_implied_spread_home is None:
        return {
            "fair_spread_home": round(float(fair_spread_home_raw), 4),
            "spread_market_shrinkage": 0.0,
            "spread_edge_decay": 0.0,
            "spread_flip_guard_applied": False,
            "spread_flip_guard_stage": 0,
        }

    gap = fair_spread_home_raw - market_implied_spread_home
    excess = max(abs(gap) - threshold, 0.0)
    stage_one_cap = min(cap, SPREAD_STAGE_ONE_RAW_SHARE_CAP * abs(fair_spread_home_raw))
    shrink = min(factor * excess, stage_one_cap)
    spread_market_shrinkage = -np.sign(gap) * shrink if gap else 0.0
    spread_after_shrink = fair_spread_home_raw + spread_market_shrinkage
    spread_after_shrink, guard_stage_one = _apply_flip_guard(fair_spread_home_raw, spread_after_shrink)
    spread_market_shrinkage = spread_after_shrink - fair_spread_home_raw

    high_confidence_market_conflict = (
        abs(fair_spread_home_raw) >= SPREAD_HIGH_CONFIDENCE_NO_FLIP_THRESHOLD
        and abs(spread_team_base) >= SPREAD_HIGH_CONFIDENCE_TEAM_BASE_THRESHOLD
        and fair_spread_home_raw * market_implied_spread_home < 0.0
    )
    if high_confidence_market_conflict:
        return {
            "fair_spread_home": round(float(spread_after_shrink), 4),
            "spread_market_shrinkage": round(float(spread_market_shrinkage), 4),
            "spread_edge_decay": 0.0,
            "spread_flip_guard_applied": guard_stage_one,
            "spread_flip_guard_stage": 1 if guard_stage_one else 0,
        }

    residual_gap = spread_after_shrink - market_implied_spread_home
    decay_excess = max(abs(residual_gap) - decay_threshold, 0.0)
    stage_two_cap = min(decay_cap, SPREAD_STAGE_TWO_RAW_SHARE_CAP * abs(fair_spread_home_raw))
    spread_edge_decay = -np.sign(residual_gap) * min(decay_factor * decay_excess, stage_two_cap) if residual_gap else 0.0
    fair_spread_home = spread_after_shrink + spread_edge_decay
    fair_spread_home, guard_stage_two = _apply_flip_guard(fair_spread_home_raw, fair_spread_home)
    spread_edge_decay = fair_spread_home - spread_after_shrink
    return {
        "fair_spread_home": round(float(fair_spread_home), 4),
        "spread_market_shrinkage": round(float(spread_market_shrinkage), 4),
        "spread_edge_decay": round(float(spread_edge_decay), 4),
        "spread_flip_guard_applied": guard_stage_one or guard_stage_two,
        "spread_flip_guard_stage": 2 if guard_stage_two else (1 if guard_stage_one else 0),
    }


def _lookup_team_row(frame: pd.DataFrame, team_abbr: str) -> pd.Series:
    if frame.empty:
        raise RuntimeError("Team stats frame is empty.")
    subset = frame[frame["TEAM_ABBREVIATION"] == team_abbr]
    if subset.empty:
        raise RuntimeError(f"Missing team stats for {team_abbr}.")
    return subset.iloc[0]


def _safe_lookup_team_row(frame: pd.DataFrame, team_abbr: str) -> pd.Series:
    if frame.empty or "TEAM_ABBREVIATION" not in frame.columns:
        return pd.Series(dtype=float)
    subset = frame[frame["TEAM_ABBREVIATION"] == team_abbr]
    if subset.empty:
        return pd.Series(dtype=float)
    return subset.iloc[0]


def _row_value(row: pd.Series, *columns: str, default: float) -> float:
    for column in columns:
        if column in row.index and pd.notna(row[column]):
            return float(row[column])
    return float(default)


def _clip_abs(value: float, cap: float) -> float:
    return float(np.clip(value, -cap, cap))


def _blended_rate(*, season: float, recent: float, season_weight: float = 0.7) -> float:
    return float(season_weight * season + (1.0 - season_weight) * recent)


def _compute_paint_share(
    *,
    scoring_row: pd.Series,
    points: float,
    two_point_rate: float,
    ft_rate: float,
    oreb_rate: float,
) -> tuple[float, bool]:
    if points > 0 and "PTS_PAINT" in scoring_row.index and pd.notna(scoring_row["PTS_PAINT"]):
        return float(scoring_row["PTS_PAINT"] / points), True

    paint_share = (
        SPREAD_PAINT_FALLBACK_TWO_POINT_WEIGHT * two_point_rate
        + SPREAD_PAINT_FALLBACK_FT_WEIGHT * min(ft_rate * 2.2, 1.0)
        + SPREAD_PAINT_FALLBACK_OREB_WEIGHT * oreb_rate
    )
    return float(paint_share), False


def _apply_flip_guard(raw_spread: float, candidate_spread: float) -> tuple[float, bool]:
    if abs(raw_spread) < SPREAD_FLIP_GUARD_THRESHOLD:
        return candidate_spread, False
    if _sign(raw_spread) == _sign(candidate_spread) and candidate_spread != 0.0:
        return candidate_spread, False

    clamp_min = max(
        SPREAD_FLIP_GUARD_MIN_ABS,
        SPREAD_FLIP_GUARD_RAW_SHARE * abs(raw_spread),
    )
    return _sign(raw_spread) * clamp_min, True


def _sign(value: float) -> float:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


def _defense_rank_context(frame: pd.DataFrame, team_abbr: str) -> tuple[int, float]:
    ranked = (
        frame[["TEAM_ABBREVIATION", "DEF_RATING"]]
        .dropna()
        .drop_duplicates(subset=["TEAM_ABBREVIATION"])
        .sort_values("DEF_RATING", ascending=True)
        .reset_index(drop=True)
    )
    if ranked.empty:
        return 15, 0.5
    ranked["DEF_RANK"] = np.arange(1, len(ranked) + 1)
    subset = ranked[ranked["TEAM_ABBREVIATION"] == team_abbr]
    if subset.empty:
        return 15, 0.5
    defense_rank = int(subset.iloc[0]["DEF_RANK"])
    weak_defense_pct = 0.5 if len(ranked) == 1 else float((defense_rank - 1) / (len(ranked) - 1))
    return defense_rank, weak_defense_pct
