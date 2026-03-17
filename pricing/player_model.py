from __future__ import annotations

import re
import unicodedata
from typing import Any
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from .constants import (
    AVAILABILITY_PENALTIES,
    PACE_INJURY_DRAG_CAP,
    PACE_INJURY_PRIMARY_CREATOR_WEIGHT,
    PACE_INJURY_RIM_PROTECTOR_WEIGHT,
    PACE_INJURY_WING_WEIGHT,
)
from .providers import InjuryEntry, PlayerStatsBundle


@dataclass
class PlayerContext:
    players: pd.DataFrame
    freshness_score: float
    freshness_ok: bool
    latest_extract_et: date | None
    warnings: list[str] = field(default_factory=list)

    def team_players(self, team_abbr: str) -> pd.DataFrame:
        return self.players[self.players["TEAM_ABBREVIATION"] == team_abbr].copy()


@dataclass
class TeamPlayerMetrics:
    team_abbr: str
    player_form_shift: float
    spread_injury_cost: float
    total_injury_shift: float
    pace_injury_drag: float
    core_questionable_or_doubtful: int
    injury_impact_players: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def normalize_player_name(name: str) -> str:
    value = unicodedata.normalize("NFKD", str(name))
    value = value.encode("ascii", "ignore").decode("ascii")
    value = value.lower().strip()
    value = value.replace(",", " ")
    value = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", value)
    value = re.sub(r"[^a-z0-9]+", "", value)
    return value


def load_player_context(player_stats: PlayerStatsBundle) -> PlayerContext:
    warnings: list[str] = []
    for label, frame in (
        ("per_game", player_stats.per_game),
        ("per36", player_stats.per36),
        ("last5", player_stats.last5),
    ):
        if frame.empty:
            raise RuntimeError(f"Official player stats query returned no rows for {label}.")

    merged = _build_player_frame(player_stats.per_game, player_stats.per36, player_stats.last5)
    return PlayerContext(
        players=merged,
        freshness_score=1.0,
        freshness_ok=True,
        latest_extract_et=player_stats.cutoff_date_et,
        warnings=warnings,
    )


def _safe_divide(numerator: pd.Series, denominator: pd.Series | float) -> pd.Series:
    if isinstance(denominator, pd.Series):
        denominator = denominator.replace(0, np.nan)
    elif denominator == 0:
        denominator = np.nan
    return numerator.divide(denominator).fillna(0.0)


def _build_player_frame(per_game: pd.DataFrame, per36: pd.DataFrame, last5: pd.DataFrame) -> pd.DataFrame:
    keep_cols = [
        "PLAYER_ID",
        "PLAYER_NAME",
        "TEAM_ABBREVIATION",
        "MIN",
        "FGA",
        "FTA",
        "AST",
        "PTS",
        "PLUS_MINUS",
        "BLK",
        "REB",
        "FG3A",
        "FG3_PCT",
        "GP",
    ]
    base = per_game[keep_cols].copy()
    base["TEAM_ABBREVIATION"] = base["TEAM_ABBREVIATION"].astype(str).str.upper()
    team_specific_ids = set(base.loc[base["TEAM_ABBREVIATION"] != "TOT", "PLAYER_ID"].tolist())
    base = base[~((base["TEAM_ABBREVIATION"] == "TOT") & base["PLAYER_ID"].isin(team_specific_ids))].copy()
    base["PLAYER_KEY"] = base["PLAYER_NAME"].map(normalize_player_name)

    per36_keep = per36[["PLAYER_ID", "PTS", "AST", "REB", "BLK", "FG3A"]].copy()
    per36_keep = per36_keep.rename(
        columns={
            "PTS": "PTS_PER36",
            "AST": "AST_PER36",
            "REB": "REB_PER36",
            "BLK": "BLK_PER36",
            "FG3A": "FG3A_PER36",
        }
    )
    last5_keep = last5[["PLAYER_ID", "PTS", "AST", "PLUS_MINUS", "FG3_PCT"]].copy()
    last5_keep = last5_keep.rename(
        columns={
            "PTS": "PTS_LAST5",
            "AST": "AST_LAST5",
            "PLUS_MINUS": "PLUS_MINUS_LAST5",
            "FG3_PCT": "FG3_PCT_LAST5",
        }
    )

    merged = base.merge(per36_keep, on="PLAYER_ID", how="left").merge(last5_keep, on="PLAYER_ID", how="left")
    merged = merged.drop_duplicates(subset=["PLAYER_ID", "TEAM_ABBREVIATION"], keep="first").copy()

    usage_base = merged["FGA"] + 0.44 * merged["FTA"] + 0.33 * merged["AST"]
    creation_base = merged["PTS"] + 0.7 * merged["AST"]

    merged["MIN_SHARE"] = _safe_divide(merged["MIN"], merged.groupby("TEAM_ABBREVIATION")["MIN"].transform("max"))
    merged["USAGE_PROXY"] = _safe_divide(usage_base, usage_base.groupby(merged["TEAM_ABBREVIATION"]).transform("sum"))
    merged["CREATION_PROXY"] = _safe_divide(
        creation_base,
        creation_base.groupby(merged["TEAM_ABBREVIATION"]).transform("sum"),
    )
    merged["PLUS_MINUS_PROXY"] = np.clip((merged["PLUS_MINUS"].fillna(0.0) + 10.0) / 20.0, 0.0, 1.0)
    merged["PLAYER_VALUE"] = (
        0.333 * merged["MIN_SHARE"]
        + 0.278 * merged["USAGE_PROXY"]
        + 0.222 * merged["CREATION_PROXY"]
        + 0.167 * merged["PLUS_MINUS_PROXY"]
    ).clip(0.0, 1.0)
    merged["BROAD_ROLE"] = merged.apply(_classify_broad_role, axis=1)
    merged["IS_CORE"] = (
        (merged["PLAYER_VALUE"] >= 0.45)
        | (merged["MIN_SHARE"] >= 0.60)
        | (merged["USAGE_PROXY"] >= 0.16)
    )
    merged["FORM_DELTA"] = merged.apply(_compute_form_delta, axis=1)
    return merged


def _classify_broad_role(row: pd.Series) -> str:
    ast_rate = float(row.get("AST_PER36", row.get("AST", 0.0)))
    blk_rate = float(row.get("BLK_PER36", row.get("BLK", 0.0)))
    reb_rate = float(row.get("REB_PER36", row.get("REB", 0.0)))
    fg3a_rate = float(row.get("FG3A_PER36", row.get("FG3A", 0.0)))

    if ast_rate >= 5.5 or float(row.get("USAGE_PROXY", 0.0)) >= 0.16:
        return "primary_creator"
    if blk_rate >= 1.4 or (reb_rate >= 9.0 and fg3a_rate <= 1.8):
        return "rim_protector"
    if fg3a_rate >= 5.5:
        return "shooter"
    return "wing"


def _compute_form_delta(row: pd.Series) -> float:
    pts_delta = (_row_number(row, "PTS_LAST5", fallback_key="PTS") - _row_number(row, "PTS")) / 10.0
    ast_delta = (_row_number(row, "AST_LAST5", fallback_key="AST") - _row_number(row, "AST")) / 4.0
    pm_delta = (_row_number(row, "PLUS_MINUS_LAST5", fallback_key="PLUS_MINUS") - _row_number(row, "PLUS_MINUS")) / 6.0
    fg3_delta = (_row_number(row, "FG3_PCT_LAST5", fallback_key="FG3_PCT") - _row_number(row, "FG3_PCT")) / 0.1
    return float(np.clip(0.45 * pts_delta + 0.25 * ast_delta + 0.15 * pm_delta + 0.15 * fg3_delta, -1.5, 1.5))


def build_team_player_metrics(
    player_context: PlayerContext,
    team_abbr: str,
    injury_entries: list[InjuryEntry],
) -> TeamPlayerMetrics:
    warnings = list(player_context.warnings)
    team_players = player_context.team_players(team_abbr)
    if team_players.empty:
        return TeamPlayerMetrics(
            team_abbr=team_abbr,
            player_form_shift=0.0,
            spread_injury_cost=0.0,
            total_injury_shift=0.0,
            pace_injury_drag=0.0,
            core_questionable_or_doubtful=0,
            injury_impact_players=[],
            warnings=warnings + [f"No player rows found for team {team_abbr}."],
        )

    form_weights = team_players["PLAYER_VALUE"].clip(lower=0.05)
    player_form_shift = float(np.average(team_players["FORM_DELTA"], weights=form_weights))
    player_form_shift = float(np.clip(player_form_shift, -2.5, 2.5))

    injury_lookup = {
        normalize_player_name(row.PLAYER_NAME): row
        for row in team_players.itertuples(index=False)
    }
    role_spread_costs: dict[str, float] = {}
    role_total_shifts: dict[str, float] = {}
    role_pace_drags: dict[str, float] = {}
    role_absence_counts: dict[str, int] = {}
    core_questionable_or_doubtful = 0
    injury_impact_players: list[dict[str, Any]] = []

    for entry in injury_entries:
        player_key = normalize_player_name(entry.player_name)
        player_row = injury_lookup.get(player_key)
        if player_row is None:
            warnings.append(f"Player not found in official player stats for injury entry: {entry.player_name} ({team_abbr})")
            continue

        player_value = float(player_row.PLAYER_VALUE)
        penalty = AVAILABILITY_PENALTIES[entry.status]
        replacement_rate = _replacement_rate(player_value)
        role = str(player_row.BROAD_ROLE)
        role_weight = 1.15 if role in {"primary_creator", "rim_protector"} else 1.0
        net_cost = player_value * penalty * (1.0 - replacement_rate) * role_weight

        role_spread_costs[role] = role_spread_costs.get(role, 0.0) + net_cost
        role_absence_counts[role] = role_absence_counts.get(role, 0) + 1
        pace_drag = _pace_role_weight(role) * net_cost
        role_pace_drags[role] = role_pace_drags.get(role, 0.0) + pace_drag

        if role == "primary_creator":
            total_shift = -1.0 * net_cost
        elif role == "rim_protector":
            total_shift = 1.0 * net_cost
        elif role == "shooter":
            total_shift = -0.5 * net_cost
        else:
            total_shift = -0.2 * net_cost
        role_total_shifts[role] = role_total_shifts.get(role, 0.0) + total_shift

        injury_impact_players.append(
            {
                "player_name": str(entry.player_name),
                "status": str(entry.status),
                "reason": str(entry.reason),
                "role": role,
                "is_core": bool(player_row.IS_CORE),
                "player_value": round(player_value, 4),
                "availability_penalty": round(float(penalty), 4),
                "replacement_rate": round(float(replacement_rate), 4),
                "role_weight": round(float(role_weight), 4),
                "net_cost": round(float(net_cost), 4),
                "total_shift": round(float(total_shift), 4),
                "pace_drag": round(float(pace_drag), 4),
            }
        )

        if entry.status in {"Questionable", "Doubtful"} and bool(player_row.IS_CORE):
            core_questionable_or_doubtful += 1

    spread_injury_cost = 0.0
    total_injury_shift = 0.0
    pace_injury_drag = 0.0
    for role, count in role_absence_counts.items():
        multiplier = 1.3 if count >= 2 else 1.0
        spread_injury_cost += role_spread_costs.get(role, 0.0) * multiplier
        total_injury_shift += role_total_shifts.get(role, 0.0) * multiplier
        pace_injury_drag += role_pace_drags.get(role, 0.0) * multiplier

    pace_injury_drag = float(np.clip(pace_injury_drag, 0.0, PACE_INJURY_DRAG_CAP))
    injury_impact_players.sort(key=lambda item: (bool(item["is_core"]), float(item["net_cost"])), reverse=True)

    return TeamPlayerMetrics(
        team_abbr=team_abbr,
        player_form_shift=player_form_shift,
        spread_injury_cost=float(spread_injury_cost),
        total_injury_shift=float(total_injury_shift),
        pace_injury_drag=pace_injury_drag,
        core_questionable_or_doubtful=core_questionable_or_doubtful,
        injury_impact_players=injury_impact_players,
        warnings=warnings,
    )


def _replacement_rate(player_value: float) -> float:
    if player_value > 0.7:
        return 0.25
    if player_value > 0.4:
        return 0.40
    return 0.55


def _row_number(row: pd.Series, key: str, fallback_key: str | None = None) -> float:
    value = row.get(key, np.nan)
    if pd.notna(value):
        return float(value)
    if fallback_key is not None:
        fallback = row.get(fallback_key, 0.0)
        if pd.notna(fallback):
            return float(fallback)
    return 0.0


def _pace_role_weight(role: str) -> float:
    if role == "primary_creator":
        return PACE_INJURY_PRIMARY_CREATOR_WEIGHT
    if role == "rim_protector":
        return PACE_INJURY_RIM_PROTECTOR_WEIGHT
    return PACE_INJURY_WING_WEIGHT
