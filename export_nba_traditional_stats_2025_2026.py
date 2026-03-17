#!/usr/bin/env python3

import argparse
import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode


API_URL = "https://stats.nba.com/stats/leaguedashplayerstats"
PAGE_URL = "https://www.nba.com/stats/players/traditional"
SEASON = "2025-26"
SEASON_TYPE = "Regular Season"
MEASURE_TYPE = "Base"
DEFAULT_PER_MODES = {
    "Totals": "nba_2025_2026_regular_season_players_traditional_totals.csv",
    "PerGame": "nba_2025_2026_regular_season_players_traditional_per_game.csv",
    "Per36": "nba_2025_2026_regular_season_players_traditional_per36.csv",
}

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/145.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    'Sec-Ch-Ua': '"Not:A-Brand";v="99", "Google Chrome";v="145", "Chromium";v="145"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Fetch-Dest": "empty",
}

BASE_PARAMS = {
    "College": "",
    "Conference": "",
    "Country": "",
    "DateFrom": "",
    "DateTo": "",
    "Division": "",
    "DraftPick": "",
    "DraftYear": "",
    "GameScope": "",
    "GameSegment": "",
    "Height": "",
    "LastNGames": "0",
    "LeagueID": "00",
    "Location": "",
    "MeasureType": MEASURE_TYPE,
    "Month": "0",
    "OpponentTeamID": "0",
    "Outcome": "",
    "PORound": "0",
    "PaceAdjust": "N",
    "Period": "0",
    "PlayerExperience": "",
    "PlayerPosition": "",
    "PlusMinus": "N",
    "Rank": "N",
    "Season": SEASON,
    "SeasonSegment": "",
    "SeasonType": SEASON_TYPE,
    "ShotClockRange": "",
    "StarterBench": "",
    "TeamID": "0",
    "TwoWay": "0",
    "VsConference": "",
    "VsDivision": "",
    "Weight": "",
    "sort": "PTS",
    "dir": "-1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export NBA 2025-26 regular season player traditional stats."
    )
    parser.add_argument(
        "--per-mode",
        action="append",
        choices=sorted(DEFAULT_PER_MODES.keys()),
        help="PerMode to export. Repeat to export multiple modes. Defaults to all.",
    )
    parser.add_argument(
        "--last-n-games",
        type=int,
        default=0,
        help="Only include the last N games in the query window. Default: 0 (full season).",
    )
    return parser.parse_args()


def build_output_filename(per_mode: str, last_n_games: int) -> str:
    if last_n_games == 0:
        return DEFAULT_PER_MODES[per_mode]

    per_mode_slug = {
        "Totals": "totals",
        "PerGame": "per_game",
        "Per36": "per36",
    }[per_mode]
    return (
        f"nba_2025_2026_regular_season_players_traditional_"
        f"last_{last_n_games}_games_{per_mode_slug}.csv"
    )


def build_source_page_url(per_mode: str) -> str:
    return f"{PAGE_URL}?PerMode={per_mode}&sort=PTS&dir=-1"


def fetch_stats(per_mode: str, last_n_games: int) -> tuple[list[str], list[list[object]]]:
    params = dict(BASE_PARAMS)
    params["PerMode"] = per_mode
    params["LastNGames"] = str(last_n_games)
    url = f"{API_URL}?{urlencode(params)}"
    command = ["curl", "--compressed", "-sS", url]
    for key, value in REQUEST_HEADERS.items():
        command.extend(["-H", f"{key}: {value}"])
    last_error = None
    for attempt in range(3):
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if result.stdout.strip():
            payload = json.loads(result.stdout)
            break
        last_error = result.stderr.strip() or "Empty response body"
        time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"Failed to fetch {per_mode} data: {last_error}")

    result_set = payload["resultSets"][0]
    return result_set["headers"], result_set["rowSet"]


def write_csv(
    headers: list[str],
    rows: list[list[object]],
    per_mode: str,
    last_n_games: int,
    output_path: Path,
) -> None:
    extracted_at = datetime.now(timezone.utc).isoformat()
    fieldnames = [
        "SEASON",
        "SEASON_TYPE",
        "PER_MODE",
        "LAST_N_GAMES",
        "SOURCE_PAGE_URL",
        "SOURCE_API_URL",
        "EXTRACTED_AT_UTC",
        *headers,
    ]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            record = dict(zip(headers, row))
            record.update(
                {
                    "SEASON": SEASON,
                    "SEASON_TYPE": SEASON_TYPE,
                    "PER_MODE": per_mode,
                    "LAST_N_GAMES": last_n_games,
                    "SOURCE_PAGE_URL": build_source_page_url(per_mode),
                    "SOURCE_API_URL": API_URL,
                    "EXTRACTED_AT_UTC": extracted_at,
                }
            )
            writer.writerow(record)


def main() -> int:
    args = parse_args()
    per_modes = args.per_mode or list(DEFAULT_PER_MODES.keys())

    for per_mode in per_modes:
        filename = build_output_filename(per_mode, args.last_n_games)
        headers, rows = fetch_stats(per_mode, args.last_n_games)
        write_csv(headers, rows, per_mode, args.last_n_games, Path(filename))
        print(f"Wrote {len(rows)} rows to {filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
