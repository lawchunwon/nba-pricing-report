from __future__ import annotations

from datetime import date
import math

import numpy as np

from .constants import (
    ENDGAME_BLOWOUT_PENALTY,
    ENDGAME_CLOSE_GAME_SPREAD,
    ENDGAME_FT_WEIGHT,
    PACE_B2B_PENALTY,
    PACE_CONTENDER_MATCHUP_DRAG,
    PACE_DRAG_CAP,
    PACE_ELITE_DEFENSE_DRAG,
    PACE_ENDGAME_BASELINE,
    PACE_ENDGAME_DIVISOR,
    PACE_EXPECTED_FACTOR_RANGE,
    PACE_LATE_SEASON_DRAG,
    PACE_OREB_WEIGHT,
    PACE_RANGE,
    PACE_REST_BONUS,
    PACE_TOV_WEIGHT,
    PACE_TRANSITION_WEIGHT,
    SHOT_CONTEXT_CONTENDER_DISCOUNT,
    SHOT_CONTEXT_DEFENSE_DISCOUNT,
    SHOT_CONTEXT_DISCOUNT_CAP,
    SHOT_CONTEXT_INJURY_DISCOUNT,
    SHOT_CONTEXT_INJURY_TRIGGER,
    SHOT_FACTOR_BASELINES,
    SHOT_FACTOR_WEIGHTS,
    TOTAL_CALIBRATION_COEFFICIENTS,
    TOTAL_CAPS,
    TOTAL_COOLDOWN_CAP,
    TOTAL_COOLDOWN_FLAG_FACTOR,
    TOTAL_COOLDOWN_UPLIFT_EXCESS_FACTOR,
    TOTAL_ENVIRONMENT_EFFICIENCY_THRESHOLD,
    TOTAL_ENVIRONMENT_ELITE_OFFENSE_DELTA,
    TOTAL_ENVIRONMENT_RECENT_ACCELERATION_THRESHOLD,
    TOTAL_ENVIRONMENT_SPREAD_DISPARITY_THRESHOLD,
    TOTAL_ENVIRONMENT_TEMPO_THRESHOLD,
    TOTAL_ENVIRONMENT_UPLIFT_CAP,
    TOTAL_ENVIRONMENT_WEAK_DEFENSE_DELTA,
    TOTAL_INJURY_SCALE,
    TOTAL_MARKET_SHRINKAGE_FACTOR,
    TOTAL_OFFSET_CAP,
    TOTAL_OFFSET_DEAD_ZONE,
    TOTAL_OFFSET_EXP_RATE,
    TOTAL_REGRESSION_CLIP,
    TOTAL_REGRESSION_FEATURE_ORDER,
    TOTAL_REGRESSION_LARGE_ADJUSTMENT_THRESHOLD,
    TOTAL_REGRESSION_MODEL,
    TOTAL_SCHEDULE_B2B_PENALTY,
    TOTAL_SCHEDULE_DENSE_SLATE_PENALTY,
    TOTAL_SCHEDULE_REST_BONUS,
    TOTAL_SCHEDULE_TRAVEL_PENALTY,
)
from .spread_model import TeamSnapshot


def price_total(
    home: TeamSnapshot,
    away: TeamSnapshot,
    league_avg_defrtg: float,
    fair_spread_home: float,
    game_date: date,
    market_total_input: float | None = None,
) -> dict[str, float | int | bool]:
    context = _build_total_context(home, away, league_avg_defrtg, fair_spread_home, game_date)
    total_environment_uplift = _compute_environment_uplift(context)

    fair_total_pre_feature = (
        context["base_total"]
        + context["total_shot_ft"]
        + total_environment_uplift
        + context["total_injury_rotation"]
        + context["total_schedule"]
        + context["total_endgame_variance"]
    )

    total_uplift_cooldown_adjustment, cooldown_flag_count = compute_total_uplift_cooldown_adjustment(
        total_environment_uplift=total_environment_uplift,
        strong_defense_pair=bool(context["strong_defense_pair"]),
        total_b2b_context=float(context["total_b2b_context"]),
        total_recent_scoring_context=float(context["total_recent_scoring_context"]),
    )
    total_regression_feature_adjustment = _apply_frozen_total_regression_adjustment(
        total_environment_uplift=total_environment_uplift,
        expected_pace=float(context["expected_pace"]),
        expected_combined_efficiency=float(context["expected_combined_efficiency"]),
        feature_values={
            "total_opponent_defense_context": float(context["total_opponent_defense_context"]),
            "total_b2b_context": float(context["total_b2b_context"]),
            "total_recent_scoring_context": float(context["total_recent_scoring_context"]),
            "total_recent_points_allowed_context": float(context["total_recent_points_allowed_context"]),
        },
    )
    total_large_adjustment_flag = abs(total_regression_feature_adjustment) > TOTAL_REGRESSION_LARGE_ADJUSTMENT_THRESHOLD
    total_feature_adjustment = total_uplift_cooldown_adjustment + total_regression_feature_adjustment
    fair_total_pre_offset = fair_total_pre_feature + total_feature_adjustment
    total_base_offset = compute_dead_zone_total_offset(fair_total_pre_offset, market_total_input)
    total_offset_triggered = total_base_offset > 0.0

    fair_total_raw = fair_total_pre_offset + total_base_offset
    total_market_shrinkage = 0.0
    if market_total_input is not None and TOTAL_MARKET_SHRINKAGE_FACTOR > 0.0:
        total_market_shrinkage = TOTAL_MARKET_SHRINKAGE_FACTOR * (market_total_input - fair_total_raw)
    fair_total = fair_total_raw + total_market_shrinkage

    return {
        "total_base_total": round(float(context["base_total"]), 4),
        "fair_total_pre_feature": round(float(fair_total_pre_feature), 4),
        "fair_total_pre_offset": round(float(fair_total_pre_offset), 4),
        "total_feature_adjustment": round(float(total_feature_adjustment), 4),
        "total_uplift_cooldown_adjustment": round(float(total_uplift_cooldown_adjustment), 4),
        "total_regression_feature_adjustment": round(float(total_regression_feature_adjustment), 4),
        "total_large_adjustment_flag": bool(total_large_adjustment_flag),
        "total_offset_triggered": bool(total_offset_triggered),
        "total_base_offset": round(float(total_base_offset), 4),
        "total_shot_ft": round(float(context["total_shot_ft"]), 4),
        "total_environment_uplift": round(float(total_environment_uplift), 4),
        "total_injury_rotation": round(float(context["total_injury_rotation"]), 4),
        "total_schedule": round(float(context["total_schedule"]), 4),
        "total_endgame_variance": round(float(context["total_endgame_variance"]), 4),
        "fair_total_raw": round(float(fair_total_raw), 4),
        "total_market_shrinkage": round(float(total_market_shrinkage), 4),
        "expected_pace": round(float(context["expected_pace"]), 4),
        "expected_combined_efficiency": round(float(context["expected_combined_efficiency"]), 4),
        "total_recent_acceleration": round(float(context["recent_acceleration"]), 4),
        "total_weak_defense_team_count": int(context["weak_defense_team_count"]),
        "total_elite_offense_team_count": int(context["elite_offense_team_count"]),
        "total_spread_disparity": round(float(context["spread_disparity"]), 4),
        "total_environment_triggered": bool(context["total_environment_triggered"]),
        "total_opponent_defense_context": round(float(context["total_opponent_defense_context"]), 4),
        "total_b2b_context": round(float(context["total_b2b_context"]), 4),
        "total_recent_scoring_context": round(float(context["total_recent_scoring_context"]), 4),
        "total_recent_points_allowed_context": round(float(context["total_recent_points_allowed_context"]), 4),
        "total_defense_scoring_interaction_context": round(float(context["total_defense_scoring_interaction_context"]), 4),
        "total_recent_window_weight": round(float(context["recent_window_weight"]), 4),
        "total_cooldown_flag_count": int(cooldown_flag_count),
        "fair_total": round(float(fair_total), 4),
    }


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
    gap_to_market = market_total_input - fair_total_pre_offset
    if gap_to_market <= dead_zone:
        return 0.0
    return float(cap * (1.0 - math.exp(-exp_rate * (gap_to_market - dead_zone))))


def compute_total_uplift_cooldown_adjustment(
    *,
    total_environment_uplift: float,
    strong_defense_pair: bool,
    total_b2b_context: float,
    total_recent_scoring_context: float,
    uplift_excess_factor: float = TOTAL_COOLDOWN_UPLIFT_EXCESS_FACTOR,
    flag_coef: float = TOTAL_COOLDOWN_FLAG_FACTOR,
    cap: float = TOTAL_COOLDOWN_CAP,
) -> tuple[float, int]:
    b2b_drag_flag = int(total_b2b_context <= -1.0)
    recent_scoring_cool_flag = int(total_recent_scoring_context <= -4.0)
    cooldown_flags = int(strong_defense_pair) + b2b_drag_flag + recent_scoring_cool_flag
    if total_environment_uplift <= 3.0 or cooldown_flags == 0:
        return 0.0, cooldown_flags
    adjustment = -min(cap, uplift_excess_factor * (total_environment_uplift - 3.0) + flag_coef * cooldown_flags)
    return float(adjustment), cooldown_flags


def _apply_frozen_total_regression_adjustment(
    *,
    total_environment_uplift: float,
    expected_pace: float,
    expected_combined_efficiency: float,
    feature_values: dict[str, float],
) -> float:
    baseline_context = {
        "expected_pace": expected_pace,
        "expected_combined_efficiency": expected_combined_efficiency,
        "total_environment_uplift": total_environment_uplift,
    }
    processed: dict[str, float] = {}
    for feature_name in TOTAL_REGRESSION_FEATURE_ORDER:
        if feature_name == "total_defense_scoring_interaction_context":
            continue
        processed[feature_name] = _apply_residualization(feature_name, feature_values[feature_name], baseline_context)

    interaction_value = (
        processed["total_opponent_defense_context"] * processed["total_recent_scoring_context"]
    )
    processed["total_defense_scoring_interaction_context"] = _apply_residualization(
        "total_defense_scoring_interaction_context",
        interaction_value,
        baseline_context,
    )

    intercept = float(TOTAL_REGRESSION_MODEL.get("intercept", 0.0))
    coefficients = TOTAL_REGRESSION_MODEL.get("coefficients", {})
    means = TOTAL_REGRESSION_MODEL.get("means", {})
    stds = TOTAL_REGRESSION_MODEL.get("stds", {})

    value = intercept
    for feature_name in TOTAL_REGRESSION_FEATURE_ORDER:
        coefficient = float(coefficients.get(feature_name, 0.0))
        mean = float(means.get(feature_name, 0.0))
        std = float(stds.get(feature_name, 1.0)) or 1.0
        standardized = (processed.get(feature_name, 0.0) - mean) / std
        value += coefficient * standardized

    return float(np.clip(value, *TOTAL_REGRESSION_CLIP))


def _apply_residualization(feature_name: str, raw_value: float, baseline_context: dict[str, float]) -> float:
    residualization = TOTAL_REGRESSION_MODEL.get("residualization", {}).get(feature_name)
    if not residualization:
        return raw_value
    predicted = float(residualization.get("intercept", 0.0))
    for key in ("expected_pace", "expected_combined_efficiency", "total_environment_uplift"):
        predicted += float(residualization.get(key, 0.0)) * float(baseline_context[key])
    return raw_value - predicted


def _build_total_context(
    home: TeamSnapshot,
    away: TeamSnapshot,
    league_avg_defrtg: float,
    fair_spread_home: float,
    game_date: date,
) -> dict[str, float | int | bool]:
    season_pace_avg = (home.pace_season + away.pace_season) / 2.0
    last10_pace_avg = (home.pace_last10 + away.pace_last10) / 2.0
    expected_pace = 0.6 * season_pace_avg + 0.4 * last10_pace_avg
    expected_pace += PACE_REST_BONUS * (max(home.days_rest - 1, 0) + max(away.days_rest - 1, 0))
    expected_pace -= PACE_B2B_PENALTY * float(home.is_b2b_second_leg)
    expected_pace -= PACE_B2B_PENALTY * float(away.is_b2b_second_leg)
    expected_pace += PACE_TRANSITION_WEIGHT * (
        (home.pace_last10 - home.pace_season) + (away.pace_last10 - away.pace_season)
    )
    expected_pace += PACE_OREB_WEIGHT * (
        ((home.oreb_rate + away.oreb_rate) / 2.0) - SHOT_FACTOR_BASELINES["oreb_rate"]
    )
    expected_pace += PACE_TOV_WEIGHT * (
        ((home.tov_rate + away.tov_rate) / 2.0) - SHOT_FACTOR_BASELINES["tov_rate"]
    )

    contender_matchup_drag = PACE_CONTENDER_MATCHUP_DRAG if _is_contender_matchup(home, away) else 0.0
    elite_defense_drag = PACE_ELITE_DEFENSE_DRAG if _is_elite_defense_matchup(home, away, league_avg_defrtg) else 0.0
    late_season_drag = PACE_LATE_SEASON_DRAG if _is_late_season_drag(game_date, home, away) else 0.0
    injury_pace_drag = home.pace_injury_drag + away.pace_injury_drag
    pace_drag_adjustment = float(
        np.clip(
            contender_matchup_drag + elite_defense_drag + late_season_drag + injury_pace_drag,
            0.0,
            PACE_DRAG_CAP,
        )
    )
    expected_pace = float(np.clip(expected_pace - pace_drag_adjustment, *PACE_RANGE))

    home_expected_offrtg = (
        (0.60 * home.offrtg_season + 0.40 * home.offrtg_last10)
        * (away.defrtg_season / league_avg_defrtg)
    )
    away_expected_offrtg = (
        (0.60 * away.offrtg_season + 0.40 * away.offrtg_last10)
        * (home.defrtg_season / league_avg_defrtg)
    )
    expected_combined_efficiency = home_expected_offrtg + away_expected_offrtg
    base_total = expected_pace * expected_combined_efficiency / 100.0

    avg_three_rate = (home.fg3a_rate + away.fg3a_rate) / 2.0
    avg_ft_rate = (home.ft_rate + away.ft_rate) / 2.0
    avg_oreb_rate = (home.oreb_rate + away.oreb_rate) / 2.0
    avg_tov_rate = (home.tov_rate + away.tov_rate) / 2.0
    total_shot_ft = (
        SHOT_FACTOR_WEIGHTS["three_rate"] * (avg_three_rate - SHOT_FACTOR_BASELINES["three_rate"])
        + SHOT_FACTOR_WEIGHTS["ft_rate"] * (avg_ft_rate - SHOT_FACTOR_BASELINES["ft_rate"])
        + SHOT_FACTOR_WEIGHTS["oreb_rate"] * (avg_oreb_rate - SHOT_FACTOR_BASELINES["oreb_rate"])
        + SHOT_FACTOR_WEIGHTS["tov_rate"] * (avg_tov_rate - SHOT_FACTOR_BASELINES["tov_rate"])
    )
    context_discount = 1.0
    if contender_matchup_drag:
        context_discount -= SHOT_CONTEXT_CONTENDER_DISCOUNT
    if elite_defense_drag:
        context_discount -= SHOT_CONTEXT_DEFENSE_DISCOUNT
    if injury_pace_drag >= SHOT_CONTEXT_INJURY_TRIGGER:
        context_discount -= SHOT_CONTEXT_INJURY_DISCOUNT
    context_discount = float(np.clip(context_discount, *SHOT_CONTEXT_DISCOUNT_CAP))
    total_shot_ft = float(np.clip(total_shot_ft * context_discount, -TOTAL_CAPS["shot_ft"], TOTAL_CAPS["shot_ft"]))

    total_injury_rotation = TOTAL_INJURY_SCALE * (home.total_injury_shift + away.total_injury_shift)
    total_injury_rotation = float(
        np.clip(total_injury_rotation, -TOTAL_CAPS["injury_rotation"], TOTAL_CAPS["injury_rotation"])
    )

    total_schedule = 0.0
    total_schedule += TOTAL_SCHEDULE_REST_BONUS * (max(home.days_rest - 1, 0) + max(away.days_rest - 1, 0))
    total_schedule -= TOTAL_SCHEDULE_B2B_PENALTY * float(home.is_b2b_second_leg)
    total_schedule -= TOTAL_SCHEDULE_B2B_PENALTY * float(away.is_b2b_second_leg)
    total_schedule -= TOTAL_SCHEDULE_TRAVEL_PENALTY * (home.travel_penalty + away.travel_penalty)
    total_schedule -= TOTAL_SCHEDULE_DENSE_SLATE_PENALTY * max(home.recent_games_in_4_nights - 1, 0)
    total_schedule -= TOTAL_SCHEDULE_DENSE_SLATE_PENALTY * max(away.recent_games_in_4_nights - 1, 0)
    total_schedule = float(np.clip(total_schedule, *TOTAL_CAPS["schedule"]))

    closeness = max(0.0, 1.0 - min(abs(fair_spread_home), ENDGAME_CLOSE_GAME_SPREAD) / ENDGAME_CLOSE_GAME_SPREAD)
    total_endgame_variance = 0.75 * closeness + ENDGAME_FT_WEIGHT * (avg_ft_rate - SHOT_FACTOR_BASELINES["ft_rate"])
    if abs(fair_spread_home) >= ENDGAME_CLOSE_GAME_SPREAD:
        total_endgame_variance -= ENDGAME_BLOWOUT_PENALTY
    pace_factor = float(
        np.clip(
            (expected_pace - PACE_ENDGAME_BASELINE) / PACE_ENDGAME_DIVISOR,
            *PACE_EXPECTED_FACTOR_RANGE,
        )
    )
    total_endgame_variance = float(
        np.clip(total_endgame_variance * pace_factor, -TOTAL_CAPS["endgame_variance"], TOTAL_CAPS["endgame_variance"])
    )

    recent_acceleration = (home.pace_last10 - home.pace_season) + (away.pace_last10 - away.pace_season)
    weak_defense_team_count = int(home.defrtg_season >= league_avg_defrtg + TOTAL_ENVIRONMENT_WEAK_DEFENSE_DELTA)
    weak_defense_team_count += int(away.defrtg_season >= league_avg_defrtg + TOTAL_ENVIRONMENT_WEAK_DEFENSE_DELTA)
    elite_offense_team_count = int(home.offrtg_season >= league_avg_defrtg + TOTAL_ENVIRONMENT_ELITE_OFFENSE_DELTA)
    elite_offense_team_count += int(away.offrtg_season >= league_avg_defrtg + TOTAL_ENVIRONMENT_ELITE_OFFENSE_DELTA)
    spread_disparity = abs(fair_spread_home)
    total_environment_triggered = (
        expected_pace >= TOTAL_ENVIRONMENT_TEMPO_THRESHOLD
        or expected_combined_efficiency >= TOTAL_ENVIRONMENT_EFFICIENCY_THRESHOLD
        or recent_acceleration >= TOTAL_ENVIRONMENT_RECENT_ACCELERATION_THRESHOLD
        or weak_defense_team_count >= 1
        or elite_offense_team_count >= 1
        or spread_disparity >= TOTAL_ENVIRONMENT_SPREAD_DISPARITY_THRESHOLD
    )

    recent_window_weight = _recent_window_weight(home, away)
    home_scoring_delta = _recent_weighted_delta(
        season_value=home.points_for_season,
        last5_value=home.points_for_last5,
        last10_value=home.points_for_last10,
        weight=recent_window_weight,
    )
    away_scoring_delta = _recent_weighted_delta(
        season_value=away.points_for_season,
        last5_value=away.points_for_last5,
        last10_value=away.points_for_last10,
        weight=recent_window_weight,
    )
    home_allowed_delta = _recent_weighted_delta(
        season_value=home.points_allowed_proxy_season,
        last5_value=home.points_allowed_proxy_last5,
        last10_value=home.points_allowed_proxy_last10,
        weight=recent_window_weight,
    )
    away_allowed_delta = _recent_weighted_delta(
        season_value=away.points_allowed_proxy_season,
        last5_value=away.points_allowed_proxy_last5,
        last10_value=away.points_allowed_proxy_last10,
        weight=recent_window_weight,
    )
    total_opponent_defense_context = away.weak_defense_pct + home.weak_defense_pct - 1.0
    total_b2b_context = (
        -1.0 * float(home.is_b2b_second_leg)
        - 1.0 * float(away.is_b2b_second_leg)
        - 0.25 * max(home.recent_games_in_4_nights - 1, 0)
        - 0.25 * max(away.recent_games_in_4_nights - 1, 0)
    )
    total_recent_scoring_context = home_scoring_delta + away_scoring_delta
    total_recent_points_allowed_context = home_allowed_delta + away_allowed_delta

    return {
        "expected_pace": expected_pace,
        "expected_combined_efficiency": expected_combined_efficiency,
        "base_total": base_total,
        "total_shot_ft": total_shot_ft,
        "total_injury_rotation": total_injury_rotation,
        "total_schedule": total_schedule,
        "total_endgame_variance": total_endgame_variance,
        "recent_acceleration": recent_acceleration,
        "weak_defense_team_count": weak_defense_team_count,
        "elite_offense_team_count": elite_offense_team_count,
        "spread_disparity": spread_disparity,
        "tempo_excess": max(0.0, expected_pace - TOTAL_ENVIRONMENT_TEMPO_THRESHOLD),
        "efficiency_excess": max(0.0, expected_combined_efficiency - TOTAL_ENVIRONMENT_EFFICIENCY_THRESHOLD),
        "recent_acceleration_excess": max(0.0, recent_acceleration - TOTAL_ENVIRONMENT_RECENT_ACCELERATION_THRESHOLD),
        "spread_disparity_excess": max(0.0, spread_disparity - TOTAL_ENVIRONMENT_SPREAD_DISPARITY_THRESHOLD),
        "total_environment_triggered": total_environment_triggered,
        "total_opponent_defense_context": total_opponent_defense_context,
        "total_b2b_context": total_b2b_context,
        "total_recent_scoring_context": total_recent_scoring_context,
        "total_recent_points_allowed_context": total_recent_points_allowed_context,
        "total_defense_scoring_interaction_context": total_opponent_defense_context * total_recent_scoring_context,
        "recent_window_weight": recent_window_weight,
        "strong_defense_pair": home.defense_rank <= 15 and away.defense_rank <= 15,
    }


def _compute_environment_uplift(context: dict[str, float | int | bool]) -> float:
    if not context["total_environment_triggered"]:
        return 0.0
    uplift = (
        TOTAL_CALIBRATION_COEFFICIENTS["tempo"] * float(context["tempo_excess"])
        + TOTAL_CALIBRATION_COEFFICIENTS["efficiency"] * float(context["efficiency_excess"])
        + TOTAL_CALIBRATION_COEFFICIENTS["recent_acceleration"] * float(context["recent_acceleration_excess"])
        + TOTAL_CALIBRATION_COEFFICIENTS["weak_defense"] * float(context["weak_defense_team_count"])
        + TOTAL_CALIBRATION_COEFFICIENTS["elite_offense"] * float(context["elite_offense_team_count"])
        + TOTAL_CALIBRATION_COEFFICIENTS["spread_disparity"] * float(context["spread_disparity_excess"])
    )
    return float(np.clip(uplift, 0.0, TOTAL_ENVIRONMENT_UPLIFT_CAP))


def _recent_weighted_delta(*, season_value: float, last5_value: float, last10_value: float, weight: float) -> float:
    last5_delta = last5_value - season_value
    last10_delta = last10_value - season_value
    return weight * last5_delta + (1.0 - weight) * last10_delta


def _recent_window_weight(home: TeamSnapshot, away: TeamSnapshot) -> float:
    weight = 1.0
    if min(home.games_played, away.games_played) < 15:
        weight = min(weight, 0.35)
    if max(home.days_rest, away.days_rest) >= 5:
        weight = min(weight, 0.50)
    if home.days_rest >= 7 and away.days_rest >= 7:
        weight = min(weight, 0.25)
    return float(weight)


def _is_contender_matchup(home: TeamSnapshot, away: TeamSnapshot) -> bool:
    return home.netrtg_season >= 4.0 and away.netrtg_season >= 4.0


def _is_elite_defense_matchup(home: TeamSnapshot, away: TeamSnapshot, league_avg_defrtg: float) -> bool:
    return home.defrtg_season <= league_avg_defrtg - 1.5 and away.defrtg_season <= league_avg_defrtg - 1.5


def _is_late_season_drag(game_date: date, home: TeamSnapshot, away: TeamSnapshot) -> bool:
    return game_date.month >= 3 and home.games_played >= 60 and away.games_played >= 60
