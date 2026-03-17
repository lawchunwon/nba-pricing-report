from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

from export_nba_traditional_stats_2025_2026 import REQUEST_HEADERS


BASE_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = BASE_DIR / ".cache" / "nba_pricing"
DEFAULT_OUTPUT_DIR = BASE_DIR / "pricing_outputs"

SEASON = "2025-26"
SEASON_TYPE = "Regular Season"
ET = ZoneInfo("America/New_York")

HTTP_TIMEOUT_SECONDS = 25.0
HTTP_CLIENT_NAME = "nba_pricing_official_client"
CACHE_TTL_SECONDS = {
    "scoreboard": 15 * 60,
    "games_page": 15 * 60,
    "team_stats": 60 * 60,
    "player_stats": 60 * 60,
    "injury_page": 10 * 60,
    "injury_pdf_probe": 30 * 60,
    "injury_pdf": 60 * 60,
    "espn_scoreboard": 15 * 60,
    "espn_odds": 30 * 60,
    "espn_summary": 30 * 60,
}

HOST_RATE_LIMITS = {
    "stats.nba.com": {
        "min_interval": 1.8,
        "max_retries": 4,
        "backoff_seconds": [2.0, 4.0, 8.0, 16.0],
        "circuit_breaker_seconds": 90.0,
    },
    "official.nba.com": {
        "min_interval": 0.8,
        "max_retries": 3,
        "backoff_seconds": [1.0, 2.0, 4.0],
        "circuit_breaker_seconds": 45.0,
    },
    "ak-static.cms.nba.com": {
        "min_interval": 0.5,
        "max_retries": 3,
        "backoff_seconds": [1.0, 2.0, 4.0],
        "circuit_breaker_seconds": 45.0,
    },
    "www.nba.com": {
        "min_interval": 0.8,
        "max_retries": 3,
        "backoff_seconds": [1.0, 2.0, 4.0],
        "circuit_breaker_seconds": 45.0,
    },
    "www.espn.com": {
        "min_interval": 0.6,
        "max_retries": 3,
        "backoff_seconds": [1.0, 2.0, 4.0],
        "circuit_breaker_seconds": 45.0,
    },
    "site.api.espn.com": {
        "min_interval": 0.4,
        "max_retries": 3,
        "backoff_seconds": [1.0, 2.0, 4.0],
        "circuit_breaker_seconds": 45.0,
    },
    "sports.core.api.espn.com": {
        "min_interval": 0.4,
        "max_retries": 3,
        "backoff_seconds": [1.0, 2.0, 4.0],
        "circuit_breaker_seconds": 45.0,
    },
}

NBA_HEADERS = dict(REQUEST_HEADERS)
NBA_HEADERS["Referer"] = "https://www.nba.com/"
NBA_HEADERS["Origin"] = "https://www.nba.com"
NBA_HEADERS["Connection"] = "keep-alive"
NBA_HEADERS["Pragma"] = "no-cache"
NBA_HEADERS["Cache-Control"] = "no-cache"

VALID_INJURY_STATUSES = {
    "Available",
    "Probable",
    "Questionable",
    "Doubtful",
    "Out",
}
INJURY_STATUS_ALIASES = {
    "available": "Available",
    "probable": "Probable",
    "questionable": "Questionable",
    "doubtful": "Doubtful",
    "out": "Out",
}
INJURY_TEAM_COUNT_LIMIT = 6

AVAILABILITY_PENALTIES = {
    "Available": 0.0,
    "Probable": 0.15,
    "Questionable": 0.40,
    "Doubtful": 0.75,
    "Out": 1.0,
}

HOME_COURT_BASE = 2.5
REST_EDGE_POINTS = 0.6
B2B_SECOND_LEG_POINTS = 1.0
ALTITUDE_POINTS = 0.5

SPREAD_CAPS = {
    "team_base": 7.0,
    "injury_rotation": 5.0,
    "schedule": (-3.0, 5.0),
    "matchup": 2.0,
    "possession_paint": 3.0,
    "recent_form": 2.5,
}

TOTAL_CAPS = {
    "shot_ft": 3.0,
    "injury_rotation": 4.0,
    "schedule": (-2.0, 1.0),
    "endgame_variance": 1.0,
}

SPREAD_INJURY_SCALE = 5.0
TOTAL_INJURY_SCALE = 4.0

PACE_RANGE = (90.0, 108.5)
PACE_REST_BONUS = 0.2
PACE_B2B_PENALTY = 0.7
PACE_TRANSITION_WEIGHT = 0.35
PACE_OREB_WEIGHT = 6.0
PACE_TOV_WEIGHT = 6.0

PACE_DRAG_CAP = 2.75
PACE_CONTENDER_MATCHUP_DRAG = 0.8
PACE_ELITE_DEFENSE_DRAG = 0.6
PACE_LATE_SEASON_DRAG = 0.4
PACE_INJURY_PRIMARY_CREATOR_WEIGHT = 0.9
PACE_INJURY_WING_WEIGHT = 0.5
PACE_INJURY_RIM_PROTECTOR_WEIGHT = 0.25
PACE_INJURY_DRAG_CAP = 0.8
PACE_EXPECTED_FACTOR_RANGE = (0.35, 1.0)
PACE_ENDGAME_BASELINE = 90.0
PACE_ENDGAME_DIVISOR = 8.0

SHOT_FACTOR_BASELINES = {
    "three_rate": 0.39,
    "ft_rate": 0.20,
    "oreb_rate": 0.27,
    "tov_rate": 0.13,
}
SHOT_FACTOR_WEIGHTS = {
    "three_rate": 18.0,
    "ft_rate": 16.0,
    "oreb_rate": 10.0,
    "tov_rate": -12.0,
}
SHOT_CONTEXT_DISCOUNT_CAP = (0.65, 1.0)
SHOT_CONTEXT_CONTENDER_DISCOUNT = 0.15
SHOT_CONTEXT_DEFENSE_DISCOUNT = 0.10
SHOT_CONTEXT_INJURY_DISCOUNT = 0.10
SHOT_CONTEXT_INJURY_TRIGGER = 0.6

TOTAL_SCHEDULE_REST_BONUS = 0.15
TOTAL_SCHEDULE_B2B_PENALTY = 0.9
TOTAL_SCHEDULE_TRAVEL_PENALTY = 0.25
TOTAL_SCHEDULE_DENSE_SLATE_PENALTY = 0.15

ENDGAME_CLOSE_GAME_SPREAD = 10.0
ENDGAME_FT_WEIGHT = 3.0
ENDGAME_BLOWOUT_PENALTY = 0.35

SPREAD_TEAM_BASE_CAP_CANDIDATES = (6.5, 7.0, 7.5)
SPREAD_POSSESSION_PAINT_WEIGHTS = {
    "oreb_matchup_adv": 10.0,
    "rebound_control_edge": 7.0,
    "ball_security_edge": 8.0,
    "turnover_pressure_edge": 8.0,
    "paint_pressure_edge": 5.0,
}
SPREAD_POSSESSION_PAINT_WEIGHT_CANDIDATES = {
    "oreb_matchup_adv": (8.0, 10.0, 12.0, 14.0),
    "rebound_control_edge": (5.0, 7.0, 9.0),
    "ball_security_edge": (6.0, 8.0, 10.0),
    "turnover_pressure_edge": (6.0, 8.0, 10.0),
    "paint_pressure_edge": (4.0, 5.0, 6.0, 8.0),
}
SPREAD_PAINT_FALLBACK_TWO_POINT_WEIGHT = 0.55
SPREAD_PAINT_FALLBACK_FT_WEIGHT = 0.25
SPREAD_PAINT_FALLBACK_OREB_WEIGHT = 0.20
SPREAD_PAINT_FALLBACK_DISCOUNT = 0.60
SPREAD_FAVORITE_COOLDOWN_THRESHOLD = 9.0
SPREAD_FAVORITE_COOLDOWN_THRESHOLD_CANDIDATES = (8.0, 9.0, 10.0)
SPREAD_FAVORITE_COOLDOWN_QUADRATIC_FACTOR = 0.12
SPREAD_FAVORITE_COOLDOWN_CAP = 2.5
SPREAD_FAVORITE_SUPPORT_POSSESSION_DIVISOR = 2.0
SPREAD_FAVORITE_SUPPORT_INJURY_DIVISOR = 4.0
SPREAD_FAVORITE_SUPPORT_DISCOUNT_FLOOR = 0.4
SPREAD_FLIP_GUARD_THRESHOLD = 1.5
SPREAD_FLIP_GUARD_MIN_ABS = 0.35
SPREAD_FLIP_GUARD_RAW_SHARE = 0.10
SPREAD_STAGE_ONE_RAW_SHARE_CAP = 0.45
SPREAD_STAGE_TWO_RAW_SHARE_CAP = 0.20
SPREAD_HIGH_CONFIDENCE_NO_FLIP_THRESHOLD = 3.5
SPREAD_HIGH_CONFIDENCE_TEAM_BASE_THRESHOLD = 2.0

SPREAD_STAGE_ONE_THRESHOLD = 2.5
SPREAD_STAGE_ONE_FACTOR = 0.5
SPREAD_STAGE_ONE_CAP = 5.0
SPREAD_EDGE_DECAY_THRESHOLD = 4.5
SPREAD_EDGE_DECAY_FACTOR = 0.25
SPREAD_EDGE_DECAY_CAP = 2.0

SPREAD_STAGE_ONE_THRESHOLD_CANDIDATES = (2.5, 3.0)
SPREAD_STAGE_ONE_FACTOR_CANDIDATES = (0.4, 0.45, 0.5)
SPREAD_STAGE_ONE_CAP_CANDIDATES = (4.0, 4.5, 5.0)
SPREAD_EDGE_DECAY_FACTOR_CANDIDATES = (0.15, 0.2, 0.25)

TOTAL_ENVIRONMENT_UPLIFT_CAP = 5.0
TOTAL_ENVIRONMENT_TEMPO_THRESHOLD = 96.5
TOTAL_ENVIRONMENT_EFFICIENCY_THRESHOLD = 220.0
TOTAL_ENVIRONMENT_RECENT_ACCELERATION_THRESHOLD = 0.25
TOTAL_ENVIRONMENT_WEAK_DEFENSE_DELTA = 1.5
TOTAL_ENVIRONMENT_ELITE_OFFENSE_DELTA = 2.0
TOTAL_ENVIRONMENT_SPREAD_DISPARITY_THRESHOLD = 10.0
TOTAL_CALIBRATION_BOUNDS = {
    "intercept": (0.0, 3.5),
    "tempo": (0.0, 1.2),
    "efficiency": (0.0, 0.25),
    "recent_acceleration": (0.0, 1.0),
    "weak_defense": (0.0, 1.5),
    "elite_offense": (0.0, 1.5),
    "spread_disparity": (0.0, 0.5),
}
TOTAL_CALIBRATION_COEFFICIENTS = {
    "intercept": 3.5,
    "tempo": 0.0,
    "efficiency": 0.25,
    "recent_acceleration": 0.0,
    "weak_defense": 1.5,
    "elite_offense": 0.38,
    "spread_disparity": 0.5,
}
TOTAL_OFFSET_DEAD_ZONE = 1.5
TOTAL_OFFSET_EXP_RATE = 0.45
TOTAL_OFFSET_CAP = 2.5
TOTAL_COOLDOWN_UPLIFT_EXCESS_FACTOR = 0.35
TOTAL_COOLDOWN_FLAG_FACTOR = 0.25
TOTAL_COOLDOWN_FLAG_FACTOR_CANDIDATES = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
TOTAL_COOLDOWN_CAP = 1.75
TOTAL_REGRESSION_HUBER_DELTA = 12.0
TOTAL_REGRESSION_RIDGE = 0.10
TOTAL_REGRESSION_CLIP = (-6.0, 6.0)
TOTAL_REGRESSION_LARGE_ADJUSTMENT_THRESHOLD = 4.0
TOTAL_RESIDUALIZE_CORR_THRESHOLD = 0.60
TOTAL_STABILITY_MAX_CHANGE = 0.35
TOTAL_REGRESSION_FEATURE_ORDER = (
    "total_opponent_defense_context",
    "total_b2b_context",
    "total_recent_scoring_context",
    "total_recent_points_allowed_context",
    "total_defense_scoring_interaction_context",
)
TOTAL_REGRESSION_MODEL = {
    "intercept": 0.0,
    "coefficients": {
        "total_opponent_defense_context": 0.0,
        "total_b2b_context": 0.0,
        "total_recent_scoring_context": 0.0,
        "total_recent_points_allowed_context": 0.0,
        "total_defense_scoring_interaction_context": 0.0,
    },
    "means": {
        "total_opponent_defense_context": 0.0,
        "total_b2b_context": 0.0,
        "total_recent_scoring_context": 0.0,
        "total_recent_points_allowed_context": 0.0,
        "total_defense_scoring_interaction_context": 0.0,
    },
    "stds": {
        "total_opponent_defense_context": 1.0,
        "total_b2b_context": 1.0,
        "total_recent_scoring_context": 1.0,
        "total_recent_points_allowed_context": 1.0,
        "total_defense_scoring_interaction_context": 1.0,
    },
    "residualization": {},
    "accepted_features": [],
    "interaction_included": False,
}
TOTAL_MARKET_SHRINKAGE_FACTOR = 0.0
TOTAL_MARKET_SHRINKAGE_CANDIDATES = (0.0, 0.1, 0.15)

MARKET_SOURCE_LABEL = "ESPN pickcenter / DraftKings"
DISAGREEMENT_THRESHOLDS = (1.5, 2.5, 3.5, 5.5)

BENCHMARK_DATES = (
    "2026-03-10",
    "2026-03-11",
    "2026-03-12",
    "2026-03-13",
)
BENCHMARK_DIR = BASE_DIR / "pricing" / "benchmarks"
BENCHMARK_COVERAGE_MANIFEST = BENCHMARK_DIR / "benchmark_2026_03_10_to_2026_03_13_coverage.json"
BENCHMARK_SCORED_MANIFEST = BENCHMARK_DIR / "benchmark_2026_03_10_to_2026_03_13_scored.json"
BENCHMARK_TOTAL_BASELINE_SNAPSHOT = BENCHMARK_DIR / "benchmark_2026_03_10_to_2026_03_13_total_baseline.json"
BENCHMARK_SPREAD_MIN_COUNT_AT_1P5 = 19
BENCHMARK_SPREAD_MIN_ACCURACY_AT_1P5 = 0.55
BENCHMARK_SPREAD_MIN_ACCURACY_AT_3P5 = 0.50
BENCHMARK_SPREAD_MAX_MAE_REGRESSION = 0.25
BENCHMARK_SPREAD_BIG_FAVORITE_MARKET_THRESHOLD = 8.0
BENCHMARK_SPREAD_BIG_FAVORITE_MIN_IMPROVEMENT = 0.75
BENCHMARK_SPREAD_BIG_FAVORITE_MIN_IMPROVEMENT_RATE = 0.20
BENCHMARK_SPREAD_POSSESSION_MIN_SAMPLE = 8
BENCHMARK_SPREAD_POSSESSION_THRESHOLD = 1.0
BENCHMARK_SPREAD_POSSESSION_THRESHOLD_FALLBACK = 0.75
BENCHMARK_SPREAD_MAX_AVG_EDGE_ABS = 2.5
BENCHMARK_SPREAD_MAX_RAW_GT9_SHARE_DELTA = 0.05
BENCHMARK_TOTAL_MAX_AVG_EDGE_ABS = 1.5
BENCHMARK_TOTAL_MIN_MAE_IMPROVEMENT = 0.05
BENCHMARK_TOTAL_MAX_OU_ACCURACY_DROP = 0.05
BENCHMARK_TOTAL_SENSITIVITY_DELTA = 0.2
BENCHMARK_DAY_MAE_CEILINGS = {
    "2026-03-10": {"spread": 10.06, "total": 29.37},
    "2026-03-11": {"spread": 15.74, "total": 23.24},
    "2026-03-12": {"spread": 6.87, "total": 26.29},
    "2026-03-13": {"spread": 8.50, "total": 27.75},
}

SANITY_LIMITS = {
    "fair_total": (180.0, 260.0),
    "fair_spread": (-20.0, 20.0),
    "team_points": (80.0, 150.0),
}

LEAGUE_AVG_DEFRTG_FALLBACK = 114.0

PLAYER_STAT_CONFIGS = {
    "per_game": {"per_mode": "PerGame", "last_n_games": 0},
    "per36": {"per_mode": "Per36", "last_n_games": 0},
    "last5": {"per_mode": "PerGame", "last_n_games": 5},
}

TEAM_FULL_NAME_TO_ABBR = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Charlotte Bobcats": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC",
    "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New Orleans Hornets": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}

TEAM_ABBR_TO_FULL_NAME = {abbr: name for name, abbr in TEAM_FULL_NAME_TO_ABBR.items()}
TEAM_ABBR_TO_FULL_NAME.update(
    {
        "BKN": "Brooklyn Nets",
        "GSW": "Golden State Warriors",
        "NOP": "New Orleans Pelicans",
        "PHX": "Phoenix Suns",
    }
)

TEAM_NAME_ALIASES = {
    "ATLANTA": "ATL",
    "ATLANTA HAWKS": "ATL",
    "BOSTON": "BOS",
    "BOSTON CELTICS": "BOS",
    "BROOKLYN": "BKN",
    "BROOKLYN NETS": "BKN",
    "CHARLOTTE": "CHA",
    "CHARLOTTE HORNETS": "CHA",
    "CHICAGO": "CHI",
    "CHICAGO BULLS": "CHI",
    "CLEVELAND": "CLE",
    "CLEVELAND CAVALIERS": "CLE",
    "DALLAS": "DAL",
    "DALLAS MAVERICKS": "DAL",
    "DENVER": "DEN",
    "DENVER NUGGETS": "DEN",
    "DETROIT": "DET",
    "DETROIT PISTONS": "DET",
    "GOLDEN STATE": "GSW",
    "GOLDEN STATE WARRIORS": "GSW",
    "GS": "GSW",
    "HOUSTON": "HOU",
    "HOUSTON ROCKETS": "HOU",
    "INDIANA": "IND",
    "INDIANA PACERS": "IND",
    "LA CLIPPERS": "LAC",
    "LOS ANGELES CLIPPERS": "LAC",
    "LOS ANGELES LAKERS": "LAL",
    "MEMPHIS": "MEM",
    "MEMPHIS GRIZZLIES": "MEM",
    "MIAMI": "MIA",
    "MIAMI HEAT": "MIA",
    "MILWAUKEE": "MIL",
    "MILWAUKEE BUCKS": "MIL",
    "MINNESOTA": "MIN",
    "MINNESOTA TIMBERWOLVES": "MIN",
    "NEW ORLEANS": "NOP",
    "NEW ORLEANS PELICANS": "NOP",
    "NO": "NOP",
    "NEW YORK": "NYK",
    "NEW YORK KNICKS": "NYK",
    "NY": "NYK",
    "OKLAHOMA CITY": "OKC",
    "OKLAHOMA CITY THUNDER": "OKC",
    "ORLANDO": "ORL",
    "ORLANDO MAGIC": "ORL",
    "PHILADELPHIA": "PHI",
    "PHILADELPHIA 76ERS": "PHI",
    "PHOENIX": "PHX",
    "PHOENIX SUNS": "PHX",
    "PORTLAND": "POR",
    "PORTLAND TRAIL BLAZERS": "POR",
    "SACRAMENTO": "SAC",
    "SACRAMENTO KINGS": "SAC",
    "SAN ANTONIO": "SAS",
    "SAN ANTONIO SPURS": "SAS",
    "SA": "SAS",
    "TORONTO": "TOR",
    "TORONTO RAPTORS": "TOR",
    "UTAH": "UTA",
    "UTAH JAZZ": "UTA",
    "WASHINGTON": "WAS",
    "WASHINGTON WIZARDS": "WAS",
    "WSH": "WAS",
}
TEAM_NAME_ALIASES.update({abbr: abbr for abbr in TEAM_ABBR_TO_FULL_NAME})
TEAM_NAME_ALIASES.update({name.upper(): abbr for abbr, name in TEAM_ABBR_TO_FULL_NAME.items()})

HIGH_ALTITUDE_TEAMS = {"DEN", "UTA"}

TEAM_STAT_CONFIGS = {
    "season_base": {"measure_type": "Base", "last_n_games": 0, "location": ""},
    "season_advanced": {"measure_type": "Advanced", "last_n_games": 0, "location": ""},
    "season_scoring": {"measure_type": "Scoring", "last_n_games": 0, "location": ""},
    "last5_base": {"measure_type": "Base", "last_n_games": 5, "location": ""},
    "last5_advanced": {"measure_type": "Advanced", "last_n_games": 5, "location": ""},
    "last10_base": {"measure_type": "Base", "last_n_games": 10, "location": ""},
    "last10_advanced": {"measure_type": "Advanced", "last_n_games": 10, "location": ""},
    "last10_scoring": {"measure_type": "Scoring", "last_n_games": 10, "location": ""},
    "home_advanced": {"measure_type": "Advanced", "last_n_games": 0, "location": "Home"},
    "away_advanced": {"measure_type": "Advanced", "last_n_games": 0, "location": "Road"},
}

OUTPUT_FIELD_ORDER = [
    "game_date",
    "game_id",
    "away_team",
    "home_team",
    "game_time_et",
    "pricing_status",
    "confidence",
    "fair_spread_home_raw",
    "spread_extreme_gap_adjustment",
    "spread_favorite_cooldown",
    "fair_spread_home",
    "spread_market_shrinkage",
    "spread_edge_decay",
    "spread_flip_guard_applied",
    "spread_flip_guard_stage",
    "fair_total_raw",
    "fair_total",
    "expected_home_points",
    "expected_away_points",
    "spread_team_base_raw",
    "spread_team_base",
    "spread_team_base_netrtg_diff",
    "spread_team_base_offrtg_diff",
    "spread_team_base_defrtg_diff",
    "spread_team_base_last10_netrtg_diff",
    "spread_team_base_home_away_split_adj",
    "spread_team_base_efg_edge",
    "spread_team_base_ft_edge",
    "spread_injury_rotation",
    "home_spread_injury_cost",
    "away_spread_injury_cost",
    "home_total_injury_shift",
    "away_total_injury_shift",
    "home_pace_injury_drag",
    "away_pace_injury_drag",
    "home_injury_impact_players",
    "away_injury_impact_players",
    "spread_schedule",
    "home_days_rest",
    "away_days_rest",
    "home_recent_games_in_4_nights",
    "away_recent_games_in_4_nights",
    "home_is_b2b_second_leg",
    "away_is_b2b_second_leg",
    "home_travel_penalty",
    "away_travel_penalty",
    "spread_schedule_home_court",
    "spread_schedule_rest_edge",
    "spread_schedule_home_b2b_penalty",
    "spread_schedule_away_b2b_bonus",
    "spread_schedule_home_travel_penalty",
    "spread_schedule_away_travel_bonus",
    "spread_schedule_altitude",
    "spread_matchup",
    "home_fg3a_rate",
    "away_fg3a_rate",
    "spread_matchup_fg3a_rate_diff",
    "spread_possession_paint_raw",
    "spread_oreb_matchup_adv",
    "spread_rebound_control_edge",
    "spread_ball_security_edge",
    "spread_turnover_pressure_edge",
    "spread_paint_pressure_edge",
    "spread_possession_paint",
    "spread_recent_form",
    "home_player_form_shift",
    "away_player_form_shift",
    "spread_recent_team_adj",
    "spread_recent_player_adj",
    "spread_recent_form_pre_cap",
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
    "injury_data_status",
    "selected_injury_report_timestamp_et",
    "injury_report_url",
    "data_cutoff_date_et",
    "data_freshness_score",
    "market_source",
    "market_spread_input",
    "market_total_input",
    "edge_spread",
    "edge_total",
    "warnings",
]
