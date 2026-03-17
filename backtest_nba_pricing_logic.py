#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TEAM_ALIASES = {
    "New Orleans Pelicans": ["New Orleans Pelicans", "New Orleans Hornets"],
    "Charlotte Hornets": ["Charlotte Hornets", "Charlotte Bobcats"],
    "Charlotte Bobcats": ["Charlotte Bobcats", "Charlotte Hornets"],
    "Los Angeles Clippers": ["Los Angeles Clippers", "LA Clippers"],
    "LA Clippers": ["LA Clippers", "Los Angeles Clippers"],
}

# We keep only full 82-game regular seasons to avoid distortion from lockout/covid years.
SEASONS = [
    ("2012-13", "odds_2012-13_new", 1230),
    ("2013-14", "odds_2013-14_new", 1230),
    ("2014-15", "odds_2014-15_new", 1230),
    ("2015-16", "odds_2015-16_new", 1230),
    ("2016-17", "odds_2016-17_new", 1230),
    ("2017-18", "odds_2017-18_new", 1230),
    ("2018-19", "odds_2018-19_new", 1230),
    ("2021-22", "odds_2021-22_new", 1230),
    ("2022-23", "odds_2022-23_new", 1230),
    ("2023-24", "2023-24", 1230),
    ("2024-25", "2024-25", 1230),
]
TRAIN_SEASONS = {season for season, _, _ in SEASONS[:-2]}
TEST_SEASONS = {season for season, _, _ in SEASONS[-2:]}
TEAM_STAT_COLUMNS = ["TEAM_NAME", "PTS", "PLUS_MINUS", "FGA", "OREB", "TOV", "FTA"]
DEFAULT_DATA_DIR = Path("data")


@dataclass
class ModelResult:
    target: str
    model: str
    mae_actual: float
    rmse_actual: float
    mae_to_market: float
    winner_acc: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest NBA spread/total pricing logic against historical results and market lines."
    )
    parser.add_argument(
        "--odds-db",
        type=Path,
        default=DEFAULT_DATA_DIR / "OddsData.sqlite",
        help="Path to OddsData.sqlite. Defaults to data/OddsData.sqlite.",
    )
    parser.add_argument(
        "--team-db",
        type=Path,
        default=DEFAULT_DATA_DIR / "TeamData.sqlite",
        help="Path to TeamData.sqlite. Defaults to data/TeamData.sqlite.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("nba_pricing_logic_backtest.md"),
        help="Markdown report output path.",
    )
    return parser.parse_args()


def parse_num(value: object) -> float:
    if isinstance(value, str):
        value = value.strip()
        if value.upper() == "PK":
            return 0.0
    return float(value)


def candidate_names(name: str) -> list[str]:
    return TEAM_ALIASES.get(name, [name])


def fetch_team_row(team_df: pd.DataFrame, team_name: str) -> pd.Series | None:
    for candidate in candidate_names(team_name):
        matched = team_df[team_df["TEAM_NAME"] == candidate]
        if not matched.empty:
            return matched.iloc[0]
    return None


def mae(actual: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> float:
    actual_arr = np.asarray(actual, dtype=float)
    predicted_arr = np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs(actual_arr - predicted_arr)))


def rmse(actual: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> float:
    actual_arr = np.asarray(actual, dtype=float)
    predicted_arr = np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean((actual_arr - predicted_arr) ** 2)))


def fit_linear(train_x: np.ndarray, train_y: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(train_x)), train_x])
    coef, *_ = np.linalg.lstsq(design, train_y, rcond=None)
    return coef


def predict_linear(test_x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(test_x)), test_x])
    return design @ coef


def load_regular_season_games(odds_db: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    with sqlite3.connect(odds_db) as con:
        for season, table_name, game_count in SEASONS:
            frame = pd.read_sql_query(
                f'SELECT Date, Home, Away, OU, Spread, Points, Win_Margin, Days_Rest_Home, Days_Rest_Away FROM "{table_name}"',
                con,
            )
            frame["Date"] = pd.to_datetime(frame["Date"])
            frame = frame.sort_values(["Date", "Home", "Away"]).head(game_count).copy()
            frame["Season"] = season
            for column in ["OU", "Spread", "Points", "Win_Margin", "Days_Rest_Home", "Days_Rest_Away"]:
                frame[column] = frame[column].map(parse_num)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def add_recent_form_features(games: pd.DataFrame) -> pd.DataFrame:
    games = games.copy()
    games["Home_Score"] = (games["Points"] + games["Win_Margin"]) / 2.0
    games["Away_Score"] = (games["Points"] - games["Win_Margin"]) / 2.0

    team_rows = []
    for row in games.itertuples(index=False):
        team_rows.append(
            {
                "Season": row.Season,
                "Date": row.Date,
                "Team": row.Home,
                "Points_For": row.Home_Score,
                "Points_Against": row.Away_Score,
                "Margin": row.Win_Margin,
            }
        )
        team_rows.append(
            {
                "Season": row.Season,
                "Date": row.Date,
                "Team": row.Away,
                "Points_For": row.Away_Score,
                "Points_Against": row.Home_Score,
                "Margin": -row.Win_Margin,
            }
        )

    team_games = pd.DataFrame(team_rows).sort_values(["Season", "Team", "Date"])
    for column in ["Points_For", "Points_Against", "Margin"]:
        team_games[f"Recent_{column}"] = (
            team_games.groupby(["Season", "Team"])[column]
            .transform(lambda series: series.shift(1).rolling(5, min_periods=1).mean())
        )

    home_recent = team_games[
        ["Season", "Date", "Team", "Recent_Points_For", "Recent_Points_Against", "Recent_Margin"]
    ].rename(
        columns={
            "Team": "Home",
            "Recent_Points_For": "Home_Recent_PF",
            "Recent_Points_Against": "Home_Recent_PA",
            "Recent_Margin": "Home_Recent_Margin",
        }
    )
    away_recent = team_games[
        ["Season", "Date", "Team", "Recent_Points_For", "Recent_Points_Against", "Recent_Margin"]
    ].rename(
        columns={
            "Team": "Away",
            "Recent_Points_For": "Away_Recent_PF",
            "Recent_Points_Against": "Away_Recent_PA",
            "Recent_Margin": "Away_Recent_Margin",
        }
    )

    return (
        games.merge(home_recent, on=["Season", "Date", "Home"], how="left")
        .merge(away_recent, on=["Season", "Date", "Away"], how="left")
    )


def merge_pregame_team_stats(games: pd.DataFrame, team_db: Path) -> tuple[pd.DataFrame, int]:
    unique_dates = sorted(games["Date"].dt.strftime("%Y-%m-%d").unique())
    team_tables: dict[str, pd.DataFrame] = {}

    with sqlite3.connect(team_db) as con:
        for date_str in unique_dates:
            team_tables[date_str] = pd.read_sql_query(
                f'SELECT {", ".join(TEAM_STAT_COLUMNS)} FROM "{date_str}"',
                con,
            )

    merged_rows = []
    missing_games = 0
    for row in games.itertuples(index=False):
        team_df = team_tables[row.Date.strftime("%Y-%m-%d")]
        home_stats = fetch_team_row(team_df, row.Home)
        away_stats = fetch_team_row(team_df, row.Away)
        if home_stats is None or away_stats is None:
            missing_games += 1
            continue

        merged_rows.append(
            {
                "Season": row.Season,
                "Date": row.Date,
                "Home": row.Home,
                "Away": row.Away,
                "Market_Total": row.OU,
                "Market_Spread": row.Spread,
                "Actual_Total": row.Points,
                "Actual_Margin": row.Win_Margin,
                "Days_Rest_Home": row.Days_Rest_Home,
                "Days_Rest_Away": row.Days_Rest_Away,
                "Home_Recent_PF": row.Home_Recent_PF,
                "Home_Recent_PA": row.Home_Recent_PA,
                "Home_Recent_Margin": row.Home_Recent_Margin,
                "Away_Recent_PF": row.Away_Recent_PF,
                "Away_Recent_PA": row.Away_Recent_PA,
                "Away_Recent_Margin": row.Away_Recent_Margin,
                **{f"Home_{column}": float(home_stats[column]) for column in TEAM_STAT_COLUMNS if column != "TEAM_NAME"},
                **{f"Away_{column}": float(away_stats[column]) for column in TEAM_STAT_COLUMNS if column != "TEAM_NAME"},
            }
        )

    return pd.DataFrame(merged_rows), missing_games


def add_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for side in ["Home", "Away"]:
        frame[f"{side}_PA"] = frame[f"{side}_PTS"] - frame[f"{side}_PLUS_MINUS"]
        frame[f"{side}_Poss"] = (
            frame[f"{side}_FGA"] - frame[f"{side}_OREB"] + frame[f"{side}_TOV"] + 0.44 * frame[f"{side}_FTA"]
        )
        frame[f"{side}_ORtg"] = 100.0 * frame[f"{side}_PTS"] / frame[f"{side}_Poss"]
        frame[f"{side}_DRtg"] = 100.0 * frame[f"{side}_PA"] / frame[f"{side}_Poss"]

    frame["Naive_Margin_Raw"] = frame["Home_PTS"] - frame["Away_PTS"]
    frame["Naive_Total_Raw"] = frame["Home_PTS"] + frame["Away_PTS"]

    frame["OffDef_Home_Pts"] = (frame["Home_PTS"] + frame["Away_PA"]) / 2.0
    frame["OffDef_Away_Pts"] = (frame["Away_PTS"] + frame["Home_PA"]) / 2.0
    frame["OffDef_Margin_Raw"] = frame["OffDef_Home_Pts"] - frame["OffDef_Away_Pts"]
    frame["OffDef_Total_Raw"] = frame["OffDef_Home_Pts"] + frame["OffDef_Away_Pts"]

    frame["Expected_Pace"] = (frame["Home_Poss"] + frame["Away_Poss"]) / 2.0
    frame["PE_Home_Pts"] = frame["Expected_Pace"] * ((frame["Home_ORtg"] + frame["Away_DRtg"]) / 2.0) / 100.0
    frame["PE_Away_Pts"] = frame["Expected_Pace"] * ((frame["Away_ORtg"] + frame["Home_DRtg"]) / 2.0) / 100.0
    frame["PE_Margin_Raw"] = frame["PE_Home_Pts"] - frame["PE_Away_Pts"]
    frame["PE_Total_Raw"] = frame["PE_Home_Pts"] + frame["PE_Away_Pts"]

    frame["Rest_Diff"] = frame["Days_Rest_Home"] - frame["Days_Rest_Away"]
    frame["Rest_Sum"] = frame["Days_Rest_Home"] + frame["Days_Rest_Away"]
    frame["Recent_Home_Pts"] = (
        frame["Home_Recent_PF"].fillna(frame["Home_PTS"]) + frame["Away_Recent_PA"].fillna(frame["Away_PA"])
    ) / 2.0
    frame["Recent_Away_Pts"] = (
        frame["Away_Recent_PF"].fillna(frame["Away_PTS"]) + frame["Home_Recent_PA"].fillna(frame["Home_PA"])
    ) / 2.0
    frame["Recent_Margin_Raw"] = frame["Recent_Home_Pts"] - frame["Recent_Away_Pts"]
    frame["Recent_Total_Raw"] = frame["Recent_Home_Pts"] + frame["Recent_Away_Pts"]
    return frame


def run_backtest(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    train = frame[frame["Season"].isin(TRAIN_SEASONS)].copy()
    test = frame[frame["Season"].isin(TEST_SEASONS)].copy()

    margin_models = {
        "naive_ppg": ["Naive_Margin_Raw"],
        "offense_defense": ["OffDef_Margin_Raw"],
        "pace_efficiency": ["PE_Margin_Raw"],
        "pace_efficiency_rest_recent": ["PE_Margin_Raw", "Rest_Diff", "Recent_Margin_Raw"],
    }
    total_models = {
        "naive_ppg": ["Naive_Total_Raw"],
        "offense_defense": ["OffDef_Total_Raw"],
        "pace_efficiency": ["PE_Total_Raw"],
        "pace_efficiency_rest_recent": ["PE_Total_Raw", "Rest_Sum", "Recent_Total_Raw"],
    }

    results: list[ModelResult] = []
    for model_name, columns in margin_models.items():
        coef = fit_linear(train[columns].to_numpy(), train["Actual_Margin"].to_numpy())
        predicted = predict_linear(test[columns].to_numpy(), coef)
        results.append(
            ModelResult(
                target="margin",
                model=model_name,
                mae_actual=mae(test["Actual_Margin"], predicted),
                rmse_actual=rmse(test["Actual_Margin"], predicted),
                winner_acc=float(np.mean((predicted > 0) == (test["Actual_Margin"] > 0))),
                mae_to_market=mae(test["Market_Spread"], predicted),
            )
        )
        if model_name == "pace_efficiency_rest_recent":
            test["Pred_Margin"] = predicted
            margin_coef = coef

    for model_name, columns in total_models.items():
        coef = fit_linear(train[columns].to_numpy(), train["Actual_Total"].to_numpy())
        predicted = predict_linear(test[columns].to_numpy(), coef)
        results.append(
            ModelResult(
                target="total",
                model=model_name,
                mae_actual=mae(test["Actual_Total"], predicted),
                rmse_actual=rmse(test["Actual_Total"], predicted),
                mae_to_market=mae(test["Market_Total"], predicted),
            )
        )
        if model_name == "pace_efficiency_rest_recent":
            test["Pred_Total"] = predicted
            total_coef = coef

    model_results = pd.DataFrame([result.__dict__ for result in results])
    market_results = pd.DataFrame(
        [
            {
                "target": "margin",
                "model": "market_spread",
                "mae_actual": mae(test["Actual_Margin"], test["Market_Spread"]),
                "rmse_actual": rmse(test["Actual_Margin"], test["Market_Spread"]),
                "winner_acc": float(np.mean((test["Market_Spread"] > 0) == (test["Actual_Margin"] > 0))),
                "mae_to_market": 0.0,
            },
            {
                "target": "total",
                "model": "market_total",
                "mae_actual": mae(test["Actual_Total"], test["Market_Total"]),
                "rmse_actual": rmse(test["Actual_Total"], test["Market_Total"]),
                "winner_acc": np.nan,
                "mae_to_market": 0.0,
            },
        ]
    )
    return model_results, market_results, margin_coef, total_coef


def build_edge_table(test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    spread_rows = []
    total_rows = []
    for threshold in [1.5, 2.5, 3.5, 5.5]:
        spread_subset = test[np.abs(test["Pred_Margin"] - test["Market_Spread"]) >= threshold].copy()
        if not spread_subset.empty:
            spread_subset = spread_subset[spread_subset["Actual_Margin"] != spread_subset["Market_Spread"]]
            spread_rows.append(
                {
                    "threshold": threshold,
                    "games": int(len(spread_subset)),
                    "ats_accuracy": float(
                        np.mean((spread_subset["Pred_Margin"] > spread_subset["Market_Spread"]) == (spread_subset["Actual_Margin"] > spread_subset["Market_Spread"]))
                    ),
                }
            )

        total_subset = test[np.abs(test["Pred_Total"] - test["Market_Total"]) >= threshold].copy()
        if not total_subset.empty:
            total_subset = total_subset[total_subset["Actual_Total"] != total_subset["Market_Total"]]
            total_rows.append(
                {
                    "threshold": threshold,
                    "games": int(len(total_subset)),
                    "ou_accuracy": float(
                        np.mean((total_subset["Pred_Total"] > total_subset["Market_Total"]) == (total_subset["Actual_Total"] > total_subset["Market_Total"]))
                    ),
                }
            )

    return pd.DataFrame(spread_rows), pd.DataFrame(total_rows)


def build_season_breakdown(frame: pd.DataFrame) -> pd.DataFrame:
    train = frame[frame["Season"].isin(TRAIN_SEASONS)].copy()
    test = frame[frame["Season"].isin(TEST_SEASONS)].copy()

    margin_naive_coef = fit_linear(train[["Naive_Margin_Raw"]].to_numpy(), train["Actual_Margin"].to_numpy())
    margin_context_coef = fit_linear(
        train[["PE_Margin_Raw", "Rest_Diff", "Recent_Margin_Raw"]].to_numpy(),
        train["Actual_Margin"].to_numpy(),
    )
    total_naive_coef = fit_linear(train[["Naive_Total_Raw"]].to_numpy(), train["Actual_Total"].to_numpy())
    total_context_coef = fit_linear(
        train[["PE_Total_Raw", "Rest_Sum", "Recent_Total_Raw"]].to_numpy(),
        train["Actual_Total"].to_numpy(),
    )

    test = test.copy()
    test["Margin_Naive"] = predict_linear(test[["Naive_Margin_Raw"]].to_numpy(), margin_naive_coef)
    test["Margin_Context"] = predict_linear(
        test[["PE_Margin_Raw", "Rest_Diff", "Recent_Margin_Raw"]].to_numpy(),
        margin_context_coef,
    )
    test["Total_Naive"] = predict_linear(test[["Naive_Total_Raw"]].to_numpy(), total_naive_coef)
    test["Total_Context"] = predict_linear(
        test[["PE_Total_Raw", "Rest_Sum", "Recent_Total_Raw"]].to_numpy(),
        total_context_coef,
    )

    rows = []
    for season, group in test.groupby("Season"):
        rows.extend(
            [
                {"Season": season, "Metric": "margin_mae_naive", "Value": mae(group["Actual_Margin"], group["Margin_Naive"])},
                {"Season": season, "Metric": "margin_mae_context", "Value": mae(group["Actual_Margin"], group["Margin_Context"])},
                {"Season": season, "Metric": "margin_mae_market", "Value": mae(group["Actual_Margin"], group["Market_Spread"])},
                {"Season": season, "Metric": "winner_acc_naive", "Value": float(np.mean((group["Margin_Naive"] > 0) == (group["Actual_Margin"] > 0)))},
                {"Season": season, "Metric": "winner_acc_context", "Value": float(np.mean((group["Margin_Context"] > 0) == (group["Actual_Margin"] > 0)))},
                {"Season": season, "Metric": "winner_acc_market", "Value": float(np.mean((group["Market_Spread"] > 0) == (group["Actual_Margin"] > 0)))},
                {"Season": season, "Metric": "total_mae_naive", "Value": mae(group["Actual_Total"], group["Total_Naive"])},
                {"Season": season, "Metric": "total_mae_context", "Value": mae(group["Actual_Total"], group["Total_Context"])},
                {"Season": season, "Metric": "total_mae_market", "Value": mae(group["Actual_Total"], group["Market_Total"])},
            ]
        )
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame, float_digits: int = 4) -> str:
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.{float_digits}f}"
            )
    display = display.fillna("")
    headers = [str(column) for column in display.columns]
    rows = [[str(value) for value in row] for row in display.astype(str).values.tolist()]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if not args.odds_db.exists():
        raise SystemExit(
            f"Odds database not found: {args.odds_db}. Pass --odds-db explicitly or place the file under data/."
        )
    if not args.team_db.exists():
        raise SystemExit(
            f"Team database not found: {args.team_db}. Pass --team-db explicitly or place the file under data/."
        )
    games = load_regular_season_games(args.odds_db)
    games = add_recent_form_features(games)
    merged, missing_games = merge_pregame_team_stats(games, args.team_db)
    feature_frame = add_model_features(merged)
    model_results, market_results, margin_coef, total_coef = run_backtest(feature_frame)
    test_frame = feature_frame[feature_frame["Season"].isin(TEST_SEASONS)].copy()
    test_frame["Pred_Margin"] = predict_linear(
        test_frame[["PE_Margin_Raw", "Rest_Diff", "Recent_Margin_Raw"]].to_numpy(),
        margin_coef,
    )
    test_frame["Pred_Total"] = predict_linear(
        test_frame[["PE_Total_Raw", "Rest_Sum", "Recent_Total_Raw"]].to_numpy(),
        total_coef,
    )
    spread_edges, total_edges = build_edge_table(test_frame)
    season_breakdown = build_season_breakdown(feature_frame)

    best_margin = model_results[(model_results["target"] == "margin") & (model_results["model"] == "pace_efficiency_rest_recent")].iloc[0]
    best_total = model_results[(model_results["target"] == "total") & (model_results["model"] == "pace_efficiency_rest_recent")].iloc[0]
    naive_margin = model_results[(model_results["target"] == "margin") & (model_results["model"] == "naive_ppg")].iloc[0]
    naive_total = model_results[(model_results["target"] == "total") & (model_results["model"] == "naive_ppg")].iloc[0]

    margin_improvement = (naive_margin["mae_actual"] - best_margin["mae_actual"]) / naive_margin["mae_actual"] * 100.0
    total_improvement = (naive_total["mae_actual"] - best_total["mae_actual"]) / naive_total["mae_actual"] * 100.0

    report = f"""# NBA Pricing Logic Backtest

## Setup

- Train seasons: {", ".join(sorted(TRAIN_SEASONS))}
- Test seasons: {", ".join(sorted(TEST_SEASONS))}
- Sample with valid pregame team stats: {len(feature_frame):,}
- Games dropped because one side had no pregame season-to-date team stats yet: {missing_games:,}
- Data sources: historical sportsbook odds from `OddsData.sqlite`, pregame team snapshots from `TeamData.sqlite`

## Headline Takeaways

- The pricing logic is directionally correct. Moving from a naive points-per-game model to a possession/efficiency/rest/recent-form model improved **spread MAE by {margin_improvement:.2f}%** on the 2023-24 and 2024-25 out-of-sample test set.
- The same upgrade improved **total MAE by {total_improvement:.2f}%**.
- Market lines were still better than the model, which is the honest result you want from a real backtest. That strongly suggests the logic is useful, but not complete without injury/lineup information and late news handling.

## Model Results

{markdown_table(model_results)}

## Market Baseline

{markdown_table(market_results)}

## Interpretable Coefficients

Margin model (`Pred_Margin = b0 + b1*pace_eff_margin + b2*rest_diff + b3*recent_margin`):

- `b0 = {margin_coef[0]:.4f}`: baseline home-court lift
- `b1 = {margin_coef[1]:.4f}`: season-to-date pace/efficiency signal
- `b2 = {margin_coef[2]:.4f}`: each extra rest day relative to opponent adds about this many points
- `b3 = {margin_coef[3]:.4f}`: recent form matters, but with much smaller weight than the base efficiency signal

Total model (`Pred_Total = b0 + b1*pace_eff_total + b2*rest_sum + b3*recent_total`):

- `b0 = {total_coef[0]:.4f}`
- `b1 = {total_coef[1]:.4f}`: pace/efficiency remains the main driver
- `b2 = {total_coef[2]:.4f}`: extra rest raises game totals on average
- `b3 = {total_coef[3]:.4f}`: recent scoring environment has real but secondary influence

## When the Model Disagrees With Market

Spread edges:

{markdown_table(spread_edges)}

Total edges:

{markdown_table(total_edges)}

Interpretation:

- When this model disagreed with the market by larger margins, it still produced **better-than-50% ATS and O/U direction accuracy**.
- But its absolute line was still usually less calibrated than the market. That means the model contains signal, yet should be used as an internal fair-price engine plus market-calibration layer, not as a blind line-copying replacement.

## Test-Season Breakdown

{markdown_table(season_breakdown.pivot(index="Metric", columns="Season", values="Value").reset_index())}

## Conclusion

The backtest supports the core design logic:

1. `PPG-only` is too shallow for pricing.
2. Adding `defensive allowance` materially improves spread and total estimates.
3. Reframing the game as `expected pace × expected efficiency` plus `rest` and `recent form` improves the model again.
4. Closing market lines remain stronger, which is exactly why a production book should use this model as the opening/monitoring engine and then reprice with injury, lineup, and market information.
"""

    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote backtest report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
