from __future__ import annotations

import hashlib
import io
import json
import random
import re
import time
import zlib
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx
import pandas as pd
import pdfplumber

from .constants import (
    CACHE_DIR,
    CACHE_TTL_SECONDS,
    ET,
    HIGH_ALTITUDE_TEAMS,
    HOST_RATE_LIMITS,
    HTTP_CLIENT_NAME,
    HTTP_TIMEOUT_SECONDS,
    INJURY_STATUS_ALIASES,
    INJURY_TEAM_COUNT_LIMIT,
    LEAGUE_AVG_DEFRTG_FALLBACK,
    MARKET_SOURCE_LABEL,
    NBA_HEADERS,
    PLAYER_STAT_CONFIGS,
    SEASON,
    SEASON_TYPE,
    TEAM_ABBR_TO_FULL_NAME,
    TEAM_FULL_NAME_TO_ABBR,
    TEAM_NAME_ALIASES,
    TEAM_STAT_CONFIGS,
)


@dataclass
class GameInfo:
    game_id: str
    game_date: date
    home_team: str
    away_team: str
    home_team_name: str
    away_team_name: str
    game_time_et: str
    tipoff_et: datetime | None = None
    is_neutral: bool = False


@dataclass
class EspnEventInfo:
    event_id: str
    game_date: date
    away_team: str
    home_team: str
    away_team_name: str
    home_team_name: str
    status_name: str
    completed: bool
    summary_url: str


@dataclass
class MarketLine:
    event_id: str
    away_team: str
    home_team: str
    market_source: str
    market_home_open_line: float | None
    market_home_close_line: float | None
    market_total_open: float | None
    market_total_close: float | None

    @property
    def market_implied_spread_home_open(self) -> float | None:
        if self.market_home_open_line is None:
            return None
        return -self.market_home_open_line

    @property
    def market_implied_spread_home_close(self) -> float | None:
        if self.market_home_close_line is None:
            return None
        return -self.market_home_close_line


@dataclass
class GameSummaryResult:
    event_id: str
    away_team: str
    home_team: str
    away_score: int | None
    home_score: int | None
    completed: bool
    summary_url: str

    @property
    def actual_home_margin(self) -> int | None:
        if self.home_score is None or self.away_score is None:
            return None
        return self.home_score - self.away_score

    @property
    def actual_total(self) -> int | None:
        if self.home_score is None or self.away_score is None:
            return None
        return self.home_score + self.away_score


@dataclass
class ScheduleContext:
    team: str
    is_home: bool
    days_rest: int
    is_b2b_second_leg: bool
    recent_games_in_4_nights: int
    streak_games: int
    travel_penalty: float
    high_altitude: bool


@dataclass
class InjuryEntry:
    team_abbr: str
    player_name: str
    status: str
    reason: str
    matchup: str


@dataclass
class InjuryReportCandidate:
    timestamp_et: datetime
    url: str
    source: str


@dataclass
class InjuryReport:
    reliable: bool
    report_date: date | None
    entries_by_team: dict[str, list[InjuryEntry]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    source_url: str | None = None
    selected_timestamp_et: datetime | None = None
    selection_reason: str | None = None
    hours_before_tipoff: float | None = None

    def entries_for_team(self, team_abbr: str) -> list[InjuryEntry]:
        return list(self.entries_by_team.get(team_abbr, []))

    @property
    def status_label(self) -> str:
        return "reliable" if self.reliable else "unreliable"


@dataclass
class PlayerStatsBundle:
    per_game: pd.DataFrame
    per36: pd.DataFrame
    last5: pd.DataFrame
    cutoff_date_et: date
    fetched_at_utc: str


@dataclass
class TeamStatsBundle:
    season_base: pd.DataFrame
    season_advanced: pd.DataFrame
    season_scoring: pd.DataFrame
    last5_base: pd.DataFrame
    last5_advanced: pd.DataFrame
    last10_base: pd.DataFrame
    last10_advanced: pd.DataFrame
    last10_scoring: pd.DataFrame
    home_advanced: pd.DataFrame
    away_advanced: pd.DataFrame
    cutoff_date_et: date
    fetched_at_utc: str

    def league_avg_defrtg(self) -> float:
        if self.season_advanced.empty or "DEF_RATING" not in self.season_advanced.columns:
            return LEAGUE_AVG_DEFRTG_FALLBACK
        return float(self.season_advanced["DEF_RATING"].mean())


class OfficialNBAClient:
    def __init__(self) -> None:
        self.client = httpx.Client(
            headers=NBA_HEADERS,
            follow_redirects=True,
            http2=False,
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        self._last_request_at: dict[str, float] = {}
        self._circuit_until: dict[str, float] = {}
        self._consecutive_failures: dict[str, int] = {}
        self._warmed = False

    def warm(self) -> None:
        if self._warmed:
            return
        for url in ("https://www.nba.com/", "https://stats.nba.com/"):
            try:
                self._request_bytes(url, expected_statuses={200, 301, 302}, cache=False)
            except Exception:
                continue
        self._warmed = True

    def fetch_text(
        self,
        url: str,
        cache_prefix: str,
        cache_key: str,
        *,
        data_game_date: date | None,
        ttl_key: str,
        headers: dict[str, str] | None = None,
        allow_stale_on_error: bool = True,
        force_refresh: bool = False,
    ) -> str:
        payload = self._fetch_cached_bytes(
            url,
            cache_prefix,
            cache_key,
            suffix="txt",
            data_game_date=data_game_date,
            ttl_seconds=CACHE_TTL_SECONDS[ttl_key],
            headers=headers,
            allow_stale_on_error=allow_stale_on_error,
            force_refresh=force_refresh,
        )
        return payload.decode("utf-8", errors="ignore")

    def fetch_json(
        self,
        url: str,
        cache_prefix: str,
        cache_key: str,
        *,
        data_game_date: date | None,
        ttl_key: str,
        headers: dict[str, str] | None = None,
        allow_stale_on_error: bool = True,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        payload = self._fetch_cached_bytes(
            url,
            cache_prefix,
            cache_key,
            suffix="json",
            data_game_date=data_game_date,
            ttl_seconds=CACHE_TTL_SECONDS[ttl_key],
            headers=headers,
            allow_stale_on_error=allow_stale_on_error,
            force_refresh=force_refresh,
        )
        return json.loads(payload.decode("utf-8"))

    def fetch_bytes(
        self,
        url: str,
        cache_prefix: str,
        cache_key: str,
        *,
        data_game_date: date | None,
        ttl_key: str,
        headers: dict[str, str] | None = None,
        allow_stale_on_error: bool = True,
        force_refresh: bool = False,
    ) -> bytes:
        return self._fetch_cached_bytes(
            url,
            cache_prefix,
            cache_key,
            suffix="bin",
            data_game_date=data_game_date,
            ttl_seconds=CACHE_TTL_SECONDS[ttl_key],
            headers=headers,
            allow_stale_on_error=allow_stale_on_error,
            force_refresh=force_refresh,
        )

    def probe_pdf(self, url: str, *, data_game_date: date | None, force_refresh: bool = False) -> bool:
        cache_path = _cache_path("injury_pdf_probe", url, "json")
        if not force_refresh and _cache_is_valid(cache_path, CACHE_TTL_SECONDS["injury_pdf_probe"], data_game_date):
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                return bool(payload.get("exists"))
            except Exception:
                pass

        try:
            payload = self._request_bytes(
                url,
                headers={"Range": "bytes=0-2047"},
                expected_statuses={200, 206, 404},
                cache=False,
            )
            exists = payload is not None
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                exists = False
            else:
                raise
        except RuntimeError as exc:
            if "404" in str(exc):
                exists = False
            else:
                raise

        cache_path.write_text(json.dumps({"exists": exists}), encoding="utf-8")
        return exists

    def _fetch_cached_bytes(
        self,
        url: str,
        cache_prefix: str,
        cache_key: str,
        *,
        suffix: str,
        data_game_date: date | None,
        ttl_seconds: int,
        headers: dict[str, str] | None = None,
        allow_stale_on_error: bool,
        force_refresh: bool,
    ) -> bytes:
        cache_path = _cache_path(cache_prefix, cache_key, suffix)
        if not force_refresh and _cache_is_valid(cache_path, ttl_seconds, data_game_date):
            return cache_path.read_bytes()

        try:
            payload = self._request_bytes(url, headers=headers, cache=True)
        except Exception:
            if allow_stale_on_error and cache_path.exists():
                return cache_path.read_bytes()
            raise

        _write_cache(cache_path, payload)
        return payload

    def _request_bytes(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        expected_statuses: set[int] | None = None,
        cache: bool,
    ) -> bytes | None:
        parsed = urlparse(url)
        host = parsed.netloc
        config = HOST_RATE_LIMITS.get(host, HOST_RATE_LIMITS["www.nba.com"])
        expected = expected_statuses or {200}

        if cache:
            self.warm()

        last_error: Exception | None = None
        for attempt in range(config["max_retries"]):
            self._enforce_circuit_breaker(host)
            self._sleep_for_rate_limit(host, config["min_interval"])
            try:
                response = self.client.get(url, headers=headers)
                if response.status_code in expected:
                    self._consecutive_failures[host] = 0
                    return response.content if response.status_code != 404 else None

                message = f"{response.status_code} from {url}"
                last_error = RuntimeError(message)
                if response.status_code in {403, 429}:
                    failures = self._consecutive_failures.get(host, 0) + 1
                    self._consecutive_failures[host] = failures
                    if failures >= 3:
                        self._circuit_until[host] = time.time() + config["circuit_breaker_seconds"]
                else:
                    self._consecutive_failures[host] = 0
            except Exception as exc:  # pragma: no cover - network dependent
                last_error = exc

            if attempt < config["max_retries"] - 1:
                backoff = config["backoff_seconds"][min(attempt, len(config["backoff_seconds"]) - 1)]
                time.sleep(backoff + random.uniform(0.05, 0.35))

        raise RuntimeError(f"Failed to fetch URL {url}: {last_error}")

    def _sleep_for_rate_limit(self, host: str, min_interval: float) -> None:
        now = time.time()
        last_request = self._last_request_at.get(host, 0.0)
        elapsed = now - last_request
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self._last_request_at[host] = time.time()

    def _enforce_circuit_breaker(self, host: str) -> None:
        until = self._circuit_until.get(host, 0.0)
        if until > time.time():
            time.sleep(until - time.time())
        self._circuit_until.pop(host, None)


_HTTP_CLIENT: OfficialNBAClient | None = None


def _http_client() -> OfficialNBAClient:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None:
        _HTTP_CLIENT = OfficialNBAClient()
    return _HTTP_CLIENT


def normalize_team_key(team: str) -> str:
    key = str(team).strip().upper()
    return TEAM_NAME_ALIASES.get(key, key)


def team_full_name(team_abbr: str) -> str:
    return TEAM_ABBR_TO_FULL_NAME.get(team_abbr, team_abbr)


def ensure_cache_dir() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(prefix: str, key: str, suffix: str) -> Path:
    ensure_cache_dir()
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{prefix}_{digest}.{suffix}"


def _write_cache(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _current_et_date() -> date:
    return datetime.now(timezone.utc).astimezone(ET).date()


def _cache_is_valid(path: Path, ttl_seconds: int, data_game_date: date | None) -> bool:
    if not path.exists():
        return False
    if data_game_date is not None and data_game_date < _current_et_date():
        return True
    age_seconds = time.time() - path.stat().st_mtime
    return age_seconds <= ttl_seconds


def _cutoff_date_for_game(game_date: date) -> date:
    return game_date - timedelta(days=1)


def _format_stats_date(value: date) -> str:
    return value.strftime("%m/%d/%Y")


def _format_tipoff_label(value: datetime | None) -> str:
    if value is None:
        return ""
    return value.strftime("%I:%M %p ET").lstrip("0")


def _game_key(game: GameInfo) -> str:
    if game.game_id:
        return game.game_id
    return f"{game.game_date.isoformat()}:{game.away_team}@{game.home_team}"


def _espn_headers() -> dict[str, str]:
    return {
        "User-Agent": NBA_HEADERS["User-Agent"],
        "Referer": "https://www.espn.com/",
        "Origin": "https://www.espn.com",
    }


def _espn_scoreboard_url(game_date: date) -> str:
    return f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={game_date.strftime('%Y%m%d')}"


def _espn_summary_url(event_id: str) -> str:
    return f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"


def _espn_odds_url(event_id: str) -> str:
    return (
        "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/"
        f"{event_id}/competitions/{event_id}/odds?lang=en&region=us"
    )


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(str(value).replace(" ", ""))
    except ValueError:
        return None


def fetch_games_for_date(game_date: date) -> list[GameInfo]:
    scoreboard_games: list[GameInfo] = []
    html_games: list[GameInfo] = []
    try:
        scoreboard_games = fetch_games_from_scoreboard(game_date)
    except Exception:
        scoreboard_games = []
    try:
        html_games = fetch_games_from_html(game_date)
    except Exception:
        html_games = []

    if not scoreboard_games:
        return html_games
    if not html_games:
        return scoreboard_games

    html_by_id = {game.game_id: game for game in html_games if game.game_id}
    html_by_matchup = {(game.away_team, game.home_team): game for game in html_games}
    merged: list[GameInfo] = []
    for game in scoreboard_games:
        html_game = html_by_id.get(game.game_id) or html_by_matchup.get((game.away_team, game.home_team))
        if html_game:
            merged.append(
                GameInfo(
                    game_id=game.game_id,
                    game_date=game.game_date,
                    home_team=game.home_team,
                    away_team=game.away_team,
                    home_team_name=game.home_team_name,
                    away_team_name=game.away_team_name,
                    game_time_et=game.game_time_et,
                    tipoff_et=html_game.tipoff_et or game.tipoff_et,
                    is_neutral=game.is_neutral or html_game.is_neutral,
                )
            )
        else:
            merged.append(game)
    deduped: list[GameInfo] = []
    seen: set[tuple[str, str, str]] = set()
    for game in merged:
        dedupe_key = (game.game_id, game.away_team, game.home_team)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        deduped.append(game)
    return deduped


def fetch_games_from_scoreboard(game_date: date) -> list[GameInfo]:
    params = {
        "DayOffset": "0",
        "GameDate": game_date.strftime("%m/%d/%Y"),
        "LeagueID": "00",
    }
    url = "https://stats.nba.com/stats/scoreboardv2?" + urlencode(params)
    cache_key = f"scoreboardv2:{url}"
    payload = _http_client().fetch_json(
        url,
        "scoreboard",
        cache_key,
        data_game_date=game_date,
        ttl_key="scoreboard",
    )

    headers = _payload_frame_by_name(payload, "GameHeader")
    line_scores = _payload_frame_by_name(payload, "LineScore")
    if headers.empty:
        return []

    team_rows = {
        (str(row.GAME_ID), int(row.TEAM_ID)): row
        for row in line_scores.itertuples(index=False)
    }

    games: list[GameInfo] = []
    for row in headers.itertuples(index=False):
        game_id = str(row.GAME_ID)
        home_row = team_rows.get((game_id, int(row.HOME_TEAM_ID)))
        away_row = team_rows.get((game_id, int(row.VISITOR_TEAM_ID)))
        if home_row is None or away_row is None:
            continue

        home_team = normalize_team_key(getattr(home_row, "TEAM_ABBREVIATION", ""))
        away_team = normalize_team_key(getattr(away_row, "TEAM_ABBREVIATION", ""))
        status_text = str(getattr(row, "GAME_STATUS_TEXT", ""))
        games.append(
            GameInfo(
                game_id=game_id,
                game_date=game_date,
                home_team=home_team,
                away_team=away_team,
                home_team_name=TEAM_ABBR_TO_FULL_NAME.get(home_team, f"{home_row.TEAM_CITY_NAME} {home_row.TEAM_NAME}".strip()),
                away_team_name=TEAM_ABBR_TO_FULL_NAME.get(away_team, f"{away_row.TEAM_CITY_NAME} {away_row.TEAM_NAME}".strip()),
                game_time_et=status_text,
                tipoff_et=_parse_tipoff_from_status_text(game_date, status_text),
                is_neutral=False,
            )
        )
    return games


def fetch_games_from_html(game_date: date) -> list[GameInfo]:
    url = f"https://www.nba.com/games?date={game_date.isoformat()}"
    html = _http_client().fetch_text(
        url,
        "games_page",
        f"games_page:{url}",
        data_game_date=game_date,
        ttl_key="games_page",
        headers={"User-Agent": NBA_HEADERS["User-Agent"]},
    )
    match = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', html)
    if not match:
        raise RuntimeError("Unable to find __NEXT_DATA__ in NBA games page.")

    payload = json.loads(match.group(1))
    modules = payload["props"]["pageProps"]["gameCardFeed"]["modules"]
    games: list[GameInfo] = []
    for module in modules:
        for card in module.get("cards", []):
            if card.get("cardType") != "game":
                continue
            data = card.get("cardData", {})
            away_team = data.get("awayTeam", {})
            home_team = data.get("homeTeam", {})
            if not away_team or not home_team:
                continue
            home_abbr = normalize_team_key(home_team.get("teamTricode", ""))
            away_abbr = normalize_team_key(away_team.get("teamTricode", ""))
            tipoff_et = _parse_game_time_eastern(data.get("gameTimeEastern"))
            games.append(
                GameInfo(
                    game_id=str(data.get("gameId", "")),
                    game_date=game_date,
                    home_team=home_abbr,
                    away_team=away_abbr,
                    home_team_name=TEAM_ABBR_TO_FULL_NAME.get(home_abbr, home_team.get("teamName", "")),
                    away_team_name=TEAM_ABBR_TO_FULL_NAME.get(away_abbr, away_team.get("teamName", "")),
                    game_time_et=str(data.get("gameStatusText", "")),
                    tipoff_et=tipoff_et,
                    is_neutral=bool(data.get("isNeutral", False)),
                )
            )
    return games


def fetch_espn_events_for_date(game_date: date) -> dict[tuple[str, str], EspnEventInfo]:
    url = _espn_scoreboard_url(game_date)
    payload = _http_client().fetch_json(
        url,
        "espn_scoreboard",
        f"espn_scoreboard:{game_date.isoformat()}",
        data_game_date=game_date,
        ttl_key="espn_scoreboard",
        headers=_espn_headers(),
    )

    events: dict[tuple[str, str], EspnEventInfo] = {}
    for event in payload.get("events", []):
        competitors = event.get("competitions", [{}])[0].get("competitors", [])
        home = next((team for team in competitors if team.get("homeAway") == "home"), None)
        away = next((team for team in competitors if team.get("homeAway") == "away"), None)
        if not home or not away:
            continue

        home_abbr = normalize_team_key(home.get("team", {}).get("abbreviation", ""))
        away_abbr = normalize_team_key(away.get("team", {}).get("abbreviation", ""))
        if not home_abbr or not away_abbr:
            continue

        status_type = event.get("status", {}).get("type", {})
        event_id = str(event.get("id", ""))
        if not event_id:
            continue

        events[(away_abbr, home_abbr)] = EspnEventInfo(
            event_id=event_id,
            game_date=game_date,
            away_team=away_abbr,
            home_team=home_abbr,
            away_team_name=away.get("team", {}).get("displayName", team_full_name(away_abbr)),
            home_team_name=home.get("team", {}).get("displayName", team_full_name(home_abbr)),
            status_name=str(status_type.get("name", "")),
            completed=bool(status_type.get("completed", False)),
            summary_url=_espn_summary_url(event_id),
        )
    return events


def fetch_espn_market_lines_for_games(games: list[GameInfo]) -> dict[tuple[str, str], MarketLine]:
    if not games:
        return {}

    game_date = games[0].game_date
    espn_events = fetch_espn_events_for_date(game_date)
    market_lines: dict[tuple[str, str], MarketLine] = {}
    for game in games:
        event = espn_events.get((game.away_team, game.home_team))
        if event is None:
            continue

        try:
            payload = _http_client().fetch_json(
                _espn_odds_url(event.event_id),
                "espn_odds",
                f"espn_odds:{event.event_id}",
                data_game_date=game_date,
                ttl_key="espn_odds",
                headers=_espn_headers(),
            )
        except Exception:
            continue

        market_line = _parse_espn_market_line_payload(payload, event)
        if market_line is None and game_date < _current_et_date():
            # Historical postmortems sometimes inherit an early-day cached odds payload.
            # Re-fetch once with a refresh key so settled games can recover close lines.
            try:
                payload = _http_client().fetch_json(
                    _espn_odds_url(event.event_id),
                    "espn_odds",
                    f"espn_odds_refresh:{event.event_id}:{_current_et_date().isoformat()}",
                    data_game_date=None,
                    ttl_key="espn_odds",
                    headers=_espn_headers(),
                    allow_stale_on_error=False,
                )
            except Exception:
                payload = None
            if payload is not None:
                market_line = _parse_espn_market_line_payload(payload, event)
        if market_line is not None:
            market_lines[(game.away_team, game.home_team)] = market_line
    return market_lines


def fetch_espn_summary_result(event_id: str, game_date: date) -> GameSummaryResult | None:
    payload = _http_client().fetch_json(
        _espn_summary_url(event_id),
        "espn_summary",
        f"espn_summary:{event_id}",
        data_game_date=game_date,
        ttl_key="espn_summary",
        headers=_espn_headers(),
    )
    return _parse_espn_summary_payload(payload, event_id)


def fetch_schedule_window(end_date: date, lookback_days: int = 6) -> list[GameInfo]:
    games: list[GameInfo] = []
    for offset in range(lookback_days + 1):
        day = end_date - timedelta(days=offset)
        try:
            games.extend(fetch_games_from_scoreboard(day))
        except Exception:
            continue
    return games


def build_schedule_contexts(game_date: date, target_games: list[GameInfo]) -> dict[tuple[str, str], ScheduleContext]:
    historical_games = fetch_schedule_window(game_date, lookback_days=6)
    contexts: dict[tuple[str, str], ScheduleContext] = {}

    games_by_team: dict[str, list[tuple[date, bool]]] = {}
    for game in historical_games:
        if game.game_date >= game_date:
            continue
        games_by_team.setdefault(game.home_team, []).append((game.game_date, True))
        games_by_team.setdefault(game.away_team, []).append((game.game_date, False))

    for game in target_games:
        for team_abbr, is_home in ((game.home_team, True), (game.away_team, False)):
            prior_games = sorted(games_by_team.get(team_abbr, []), key=lambda item: item[0], reverse=True)
            last_game_date = prior_games[0][0] if prior_games else None
            days_rest = 3 if last_game_date is None else max((game_date - last_game_date).days - 1, 0)
            is_b2b_second_leg = days_rest == 0
            recent_games_in_4 = sum(1 for prior_date, _ in prior_games if (game_date - prior_date).days <= 3)

            streak_games = 1
            current_side = is_home
            for _, prior_is_home in prior_games:
                if prior_is_home != current_side:
                    break
                streak_games += 1

            travel_penalty = 0.0
            if prior_games:
                last_is_home = prior_games[0][1]
                if is_home and not last_is_home:
                    travel_penalty = 1.0
                elif not is_home and last_is_home:
                    travel_penalty = 0.5
                elif not is_home and not last_is_home:
                    travel_penalty = 1.0

            contexts[(game.game_id, team_abbr)] = ScheduleContext(
                team=team_abbr,
                is_home=is_home,
                days_rest=days_rest,
                is_b2b_second_leg=is_b2b_second_leg,
                recent_games_in_4_nights=recent_games_in_4,
                streak_games=streak_games,
                travel_penalty=travel_penalty,
                high_altitude=is_home and team_abbr in HIGH_ALTITUDE_TEAMS,
            )

    return contexts


def fetch_team_stats_bundle(game_date: date) -> TeamStatsBundle:
    cutoff_date = _cutoff_date_for_game(game_date)
    frames: dict[str, pd.DataFrame] = {}
    for name, config in TEAM_STAT_CONFIGS.items():
        url = _build_team_stats_url(cutoff_date=cutoff_date, **config)
        payload = _http_client().fetch_json(
            url,
            "team_stats",
            f"team_stats:{SEASON}:{cutoff_date.isoformat()}:{name}",
            data_game_date=game_date,
            ttl_key="team_stats",
        )
        frames[name] = _payload_to_frame(payload)

    return TeamStatsBundle(
        season_base=frames["season_base"],
        season_advanced=frames["season_advanced"],
        season_scoring=frames["season_scoring"],
        last5_base=frames["last5_base"],
        last5_advanced=frames["last5_advanced"],
        last10_base=frames["last10_base"],
        last10_advanced=frames["last10_advanced"],
        last10_scoring=frames["last10_scoring"],
        home_advanced=frames["home_advanced"],
        away_advanced=frames["away_advanced"],
        cutoff_date_et=cutoff_date,
        fetched_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def fetch_player_stats_bundle(game_date: date) -> PlayerStatsBundle:
    cutoff_date = _cutoff_date_for_game(game_date)
    frames: dict[str, pd.DataFrame] = {}
    for name, config in PLAYER_STAT_CONFIGS.items():
        url = _build_player_stats_url(cutoff_date=cutoff_date, **config)
        payload = _http_client().fetch_json(
            url,
            "player_stats",
            f"player_stats:{SEASON}:{cutoff_date.isoformat()}:{name}",
            data_game_date=game_date,
            ttl_key="player_stats",
        )
        frames[name] = _payload_to_frame(payload)

    return PlayerStatsBundle(
        per_game=frames["per_game"],
        per36=frames["per36"],
        last5=frames["last5"],
        cutoff_date_et=cutoff_date,
        fetched_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def fetch_injury_reports_for_games(
    games: list[GameInfo],
    *,
    force_refresh: bool = False,
) -> dict[str, InjuryReport]:
    if not games:
        return {}

    game_date = games[0].game_date
    candidates = discover_injury_report_candidates(game_date, games, force_refresh=force_refresh)
    if not candidates:
        report = InjuryReport(
            reliable=False,
            report_date=None,
            warnings=[f"No official injury PDF found for {game_date.isoformat()}."],
            source_url="https://official.nba.com/nba-injury-report-2025-26-season/",
        )
        return {_game_key(game): report for game in games}

    parsed_reports: dict[str, InjuryReport] = {}
    selected_reports: dict[str, InjuryReport] = {}
    for game in games:
        try:
            candidate = select_injury_report_candidate(game, candidates)
        except RuntimeError as exc:
            selected_reports[_game_key(game)] = InjuryReport(
                reliable=False,
                report_date=None,
                warnings=[str(exc)],
                source_url="https://official.nba.com/nba-injury-report-2025-26-season/",
            )
            continue

        if candidate.url not in parsed_reports:
            pdf_bytes = _http_client().fetch_bytes(
                candidate.url,
                "injury_pdf",
                f"injury_pdf:{candidate.url}",
                data_game_date=game_date,
                ttl_key="injury_pdf",
                headers={"User-Agent": NBA_HEADERS["User-Agent"]},
                force_refresh=force_refresh,
            )
            rows = _extract_injury_rows_from_pdf(pdf_bytes)
            if not rows:
                parsed_reports[candidate.url] = InjuryReport(
                    reliable=False,
                    report_date=None,
                    warnings=["Unable to parse any rows from the official injury PDF."],
                    source_url=candidate.url,
                    selected_timestamp_et=candidate.timestamp_et,
                )
            else:
                parsed_reports[candidate.url] = _build_injury_report(
                    rows,
                    expected_date=game_date,
                    source_url=candidate.url,
                    selected_timestamp_et=candidate.timestamp_et,
                )

        selected_reports[_game_key(game)] = _slice_injury_report_for_game(parsed_reports[candidate.url], game)

    return selected_reports


def discover_injury_report_candidates(
    game_date: date,
    games: list[GameInfo],
    *,
    force_refresh: bool = False,
) -> list[InjuryReportCandidate]:
    source_page = "https://official.nba.com/nba-injury-report-2025-26-season/"
    html = _http_client().fetch_text(
        source_page,
        "injury_page",
        "official_nba_injury_page",
        data_game_date=game_date,
        ttl_key="injury_page",
        headers={"User-Agent": NBA_HEADERS["User-Agent"]},
        force_refresh=force_refresh,
    )
    pattern = re.compile(
        rf"https://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_{re.escape(game_date.isoformat())}_[^\"']+\.pdf"
    )
    candidates: dict[str, InjuryReportCandidate] = {}
    for url in pattern.findall(html):
        timestamp_et = _injury_pdf_timestamp_from_url(url)
        if timestamp_et is None:
            continue
        candidates[url] = InjuryReportCandidate(timestamp_et=timestamp_et, url=url, source="official_page")

    for timestamp_et in _fallback_injury_probe_times(game_date, games):
        url = _injury_pdf_url(timestamp_et)
        if url in candidates:
            continue
        try:
            exists = _http_client().probe_pdf(url, data_game_date=game_date, force_refresh=force_refresh)
        except Exception:
            continue
        if exists:
            candidates[url] = InjuryReportCandidate(timestamp_et=timestamp_et, url=url, source="fallback_probe")

    return sorted(candidates.values(), key=lambda item: item.timestamp_et)


def select_injury_report_candidate(game: GameInfo, candidates: list[InjuryReportCandidate]) -> InjuryReportCandidate:
    if game.tipoff_et is None:
        if not candidates:
            raise RuntimeError(f"No official injury PDF found for {game.game_date.isoformat()}.")
        return candidates[-1]

    eligible = [candidate for candidate in candidates if candidate.timestamp_et <= game.tipoff_et]
    if not eligible:
        raise RuntimeError(
            f"No official injury PDF found on or before tipoff for {game.away_team} @ {game.home_team} on "
            f"{game.game_date.isoformat()}."
        )
    return eligible[-1]


def _parse_espn_market_line_payload(payload: dict[str, Any], event: EspnEventInfo) -> MarketLine | None:
    items = payload.get("items", [])
    if not items:
        return None

    draftkings_item = next(
        (
            item
            for item in items
            if str(item.get("provider", {}).get("id", "")) == "100"
            or str(item.get("provider", {}).get("name", "")).replace(" ", "").lower() == "draftkings"
        ),
        items[0],
    )

    home_team_odds = draftkings_item.get("homeTeamOdds", {})
    open_line = _extract_team_point_spread(home_team_odds, "open")
    close_line = _extract_team_point_spread(home_team_odds, "close", "current")
    if close_line is None:
        close_line = _safe_float(draftkings_item.get("spread"))

    total_open = _extract_total_value(draftkings_item, "open")
    total_close = _extract_total_value(draftkings_item, "close", "current")
    if total_close is None:
        total_close = _safe_float(draftkings_item.get("overUnder"))
    if close_line is None and total_close is None:
        return None

    return MarketLine(
        event_id=event.event_id,
        away_team=event.away_team,
        home_team=event.home_team,
        market_source=MARKET_SOURCE_LABEL,
        market_home_open_line=open_line,
        market_home_close_line=close_line,
        market_total_open=total_open,
        market_total_close=total_close,
    )


def _extract_team_point_spread(team_odds: dict[str, Any], *states: str) -> float | None:
    for state in states:
        point_spread = (team_odds.get(state) or {}).get("pointSpread", {})
        value = _safe_float(point_spread.get("alternateDisplayValue") or point_spread.get("american"))
        if value is not None:
            return value
    return None


def _extract_total_value(item: dict[str, Any], *states: str) -> float | None:
    for state in states:
        total = (item.get(state) or {}).get("total", {})
        value = _safe_float(total.get("alternateDisplayValue") or total.get("american"))
        if value is not None:
            return value
    return None


def _parse_espn_summary_payload(payload: dict[str, Any], event_id: str) -> GameSummaryResult | None:
    header = payload.get("header", {})
    competitions = header.get("competitions", [])
    if not competitions:
        return None

    competition = competitions[0]
    competitors = competition.get("competitors", [])
    home = next((team for team in competitors if team.get("homeAway") == "home"), None)
    away = next((team for team in competitors if team.get("homeAway") == "away"), None)
    if not home or not away:
        return None

    status_type = competition.get("status", {}).get("type", {})
    home_abbr = normalize_team_key(home.get("team", {}).get("abbreviation", ""))
    away_abbr = normalize_team_key(away.get("team", {}).get("abbreviation", ""))
    if not home_abbr or not away_abbr:
        return None

    return GameSummaryResult(
        event_id=event_id,
        away_team=away_abbr,
        home_team=home_abbr,
        away_score=int(away["score"]) if str(away.get("score", "")).isdigit() else None,
        home_score=int(home["score"]) if str(home.get("score", "")).isdigit() else None,
        completed=bool(status_type.get("completed", False)),
        summary_url=_espn_summary_url(event_id),
    )


def _payload_frame_by_name(payload: dict[str, Any], result_name: str) -> pd.DataFrame:
    for result_set in payload.get("resultSets", []):
        if result_set.get("name") != result_name:
            continue
        return pd.DataFrame(result_set.get("rowSet", []), columns=result_set.get("headers", []))
    return pd.DataFrame()


def _build_team_stats_url(*, measure_type: str, last_n_games: int, location: str, cutoff_date: date) -> str:
    params = {
        "Conference": "",
        "DateFrom": "",
        "DateTo": _format_stats_date(cutoff_date),
        "Division": "",
        "GameScope": "",
        "GameSegment": "",
        "LastNGames": str(last_n_games),
        "LeagueID": "00",
        "Location": location,
        "MeasureType": measure_type,
        "Month": "0",
        "OpponentTeamID": "0",
        "Outcome": "",
        "PORound": "0",
        "PaceAdjust": "N",
        "PerMode": "PerGame",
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
    }
    return "https://stats.nba.com/stats/leaguedashteamstats?" + urlencode(params)


def _build_player_stats_url(*, per_mode: str, last_n_games: int, cutoff_date: date) -> str:
    params = {
        "College": "",
        "Conference": "",
        "Country": "",
        "DateFrom": "",
        "DateTo": _format_stats_date(cutoff_date),
        "Division": "",
        "DraftPick": "",
        "DraftYear": "",
        "GameScope": "",
        "GameSegment": "",
        "Height": "",
        "LastNGames": str(last_n_games),
        "LeagueID": "00",
        "Location": "",
        "MeasureType": "Base",
        "Month": "0",
        "OpponentTeamID": "0",
        "Outcome": "",
        "PORound": "0",
        "PaceAdjust": "N",
        "PerMode": per_mode,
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
    return "https://stats.nba.com/stats/leaguedashplayerstats?" + urlencode(params)


def _payload_to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    result_sets = payload.get("resultSets") or payload.get("resultSet")
    if isinstance(result_sets, list):
        result_set = result_sets[0]
    else:
        result_set = result_sets
    if not result_set:
        return pd.DataFrame()

    frame = pd.DataFrame(result_set["rowSet"], columns=result_set["headers"])
    if "TEAM_ABBREVIATION" not in frame.columns and "TEAM_NAME" in frame.columns:
        frame["TEAM_ABBREVIATION"] = frame["TEAM_NAME"].map(lambda name: TEAM_FULL_NAME_TO_ABBR.get(str(name), ""))
    if "TEAM_ABBREVIATION" in frame.columns:
        frame["TEAM_ABBREVIATION"] = frame["TEAM_ABBREVIATION"].map(normalize_team_key)
    return frame


def _parse_tipoff_from_status_text(game_date: date, value: str) -> datetime | None:
    text = str(value).strip()
    match = re.fullmatch(r"(\d{1,2}:\d{2})\s*([AP]M)\s*ET", text, flags=re.I)
    if not match:
        return None
    return datetime.combine(game_date, datetime.strptime(" ".join(match.groups()), "%I:%M %p").time(), tzinfo=ET)


def _parse_game_time_eastern(raw: Any) -> datetime | None:
    if not raw:
        return None
    value = str(raw).strip()
    if not value:
        return None
    if value.endswith("Z"):
        value = value[:-1]
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        return parsed.astimezone(ET)
    return parsed.replace(tzinfo=ET)


def _injury_pdf_timestamp_from_url(url: str) -> datetime | None:
    match = re.search(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf", url)
    if not match:
        return None
    day_text, hour_text, minute_text, meridiem = match.groups()
    day = datetime.strptime(day_text, "%Y-%m-%d").date()
    hour = int(hour_text)
    minute = int(minute_text)
    if meridiem == "AM":
        hour = 0 if hour == 12 else hour
    else:
        hour = 12 if hour == 12 else hour + 12
    return datetime.combine(day, dtime(hour=hour, minute=minute), tzinfo=ET)


def _injury_pdf_url(timestamp_et: datetime) -> str:
    suffix = timestamp_et.strftime("%I_%M%p")
    return f"https://ak-static.cms.nba.com/referee/injury/Injury-Report_{timestamp_et.date().isoformat()}_{suffix}.pdf"


def _fallback_injury_probe_times(game_date: date, games: list[GameInfo]) -> list[datetime]:
    candidates: set[datetime] = set()
    for time_text in ("00:00", "00:15", "00:30", "00:45", "05:30"):
        hour, minute = [int(part) for part in time_text.split(":")]
        candidates.add(datetime.combine(game_date, dtime(hour=hour, minute=minute), tzinfo=ET))

    probe = datetime.combine(game_date, dtime(hour=10, minute=0), tzinfo=ET)
    end = datetime.combine(game_date, dtime(hour=12, minute=45), tzinfo=ET)
    while probe <= end:
        candidates.add(probe)
        probe += timedelta(minutes=15)

    known_tipoffs = [game.tipoff_et for game in games if game.tipoff_et is not None]
    if known_tipoffs:
        latest_tipoff = max(known_tipoffs)
        start = max(
            datetime.combine(game_date, dtime(hour=13, minute=0), tzinfo=ET),
            latest_tipoff - timedelta(hours=4),
        )
        probe = start.replace(minute=(start.minute // 15) * 15, second=0, microsecond=0)
        while probe <= latest_tipoff:
            candidates.add(probe)
            probe += timedelta(minutes=15)
        candidates.add(datetime.combine(game_date, dtime(hour=18, minute=0), tzinfo=ET))
    else:
        probe = datetime.combine(game_date, dtime(hour=13, minute=0), tzinfo=ET)
        end = datetime.combine(game_date, dtime(hour=18, minute=0), tzinfo=ET)
        while probe <= end:
            candidates.add(probe)
            probe += timedelta(minutes=15)

    return sorted(candidates, reverse=True)


def _extract_injury_rows_from_pdf(pdf_bytes: bytes) -> list[dict[str, str]]:
    rows = _extract_injury_rows_with_pdfplumber(pdf_bytes)
    if rows:
        return rows
    return _extract_injury_rows_with_raw_parser(pdf_bytes)


def _extract_injury_rows_with_pdfplumber(pdf_bytes: bytes) -> list[dict[str, str]]:
    elements: list[tuple[int, float, float, str]] = []
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page_index, page in enumerate(pdf.pages, start=1):
                words = page.extract_words(x_tolerance=1.5, y_tolerance=3.0, use_text_flow=True)
                for word in words:
                    clean = _clean_pdf_text(word.get("text", ""))
                    if clean:
                        elements.append((page_index, round(float(word["top"]), 1), round(float(word["x0"]), 1), clean))
    except Exception:
        return []
    return _parse_injury_rows_from_elements(elements, sort_y_descending=False)


def _extract_injury_rows_with_raw_parser(pdf_bytes: bytes) -> list[dict[str, str]]:
    elements: list[tuple[int, float, float, str]] = []
    page_index = 0

    for stream_match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.S):
        raw_data = stream_match.group(1)
        header = pdf_bytes[max(0, stream_match.start() - 300):stream_match.start()]
        data = raw_data
        if b"/FlateDecode" in header:
            try:
                data = zlib.decompress(raw_data)
            except Exception:
                continue
        if b"BT" not in data or b"Tj" not in data:
            continue

        page_index += 1
        for block in re.findall(rb"BT(.*?)ET", data, re.S):
            x = 0.0
            y = 0.0
            pattern = rb"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+Td\s+(.*?)(?=(?:-?\d+(?:\.\d+)?\s+-?\d+(?:\.\d+)?\s+Td)|\Z)"
            for match in re.finditer(pattern, block, re.S):
                x += float(match.group(1))
                y += float(match.group(2))
                for text in _extract_text_fragments(match.group(3)):
                    clean = _clean_pdf_text(text)
                    if clean:
                        elements.append((page_index, round(y, 1), round(x, 1), clean))
    return _parse_injury_rows_from_elements(elements, sort_y_descending=True)


def _parse_injury_rows_from_elements(
    elements: list[tuple[int, float, float, str]],
    *,
    sort_y_descending: bool,
) -> list[dict[str, str]]:
    grouped_rows = _group_pdf_rows(elements, sort_y_descending=sort_y_descending)
    parsed_rows: list[dict[str, str]] = []
    current_date = ""
    current_time = ""
    current_matchup = ""
    current_team = ""

    for row in grouped_rows:
        if not any(row.values()):
            continue
        if row["team"] == "Team" and row["player"] == "Player Name":
            continue
        if row["matchup"]:
            current_matchup = row["matchup"]
        if row["date"]:
            current_date = row["date"]
        if row["time"]:
            current_time = row["time"]
        if row["team"]:
            current_team = row["team"]
        if not current_team:
            continue

        candidate = {
            "date": current_date,
            "time": current_time,
            "matchup": current_matchup,
            "team": current_team,
            "player": row["player"],
            "status": row["status"],
            "reason": row["reason"],
        }
        if (
            parsed_rows
            and not candidate["player"]
            and not candidate["status"]
            and candidate["reason"]
            and parsed_rows[-1]["team"] == candidate["team"]
            and parsed_rows[-1]["matchup"] == candidate["matchup"]
            and not parsed_rows[-1]["reason"]
        ):
            merged_reason = " ".join(part for part in (parsed_rows[-1]["reason"], candidate["reason"]) if part).strip()
            parsed_rows[-1]["reason"] = merged_reason
            continue
        parsed_rows.append(candidate)

    return parsed_rows


def _extract_text_fragments(payload: bytes) -> list[str]:
    fragments: list[str] = []
    for literal in re.findall(rb"\((?:\\.|[^\\)])*\)\s+Tj", payload):
        fragments.append(literal.rsplit(b")", 1)[0][1:].decode("latin-1", errors="ignore"))
    for array in re.findall(rb"\[(.*?)\]\s+TJ", payload, re.S):
        parts = re.findall(rb"\((?:\\.|[^\\)])*\)", array)
        if parts:
            fragments.append("".join(part[1:-1].decode("latin-1", errors="ignore") for part in parts))
    return fragments


def _clean_pdf_text(text: str) -> str:
    clean = text.replace("\\(", "(").replace("\\)", ")").replace("\\n", " ").replace("\\r", " ")
    return re.sub(r"\s+", " ", clean).strip()


def _group_pdf_rows(
    elements: list[tuple[int, float, float, str]],
    *,
    sort_y_descending: bool,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    grouped: dict[tuple[int, float], list[tuple[float, str]]] = {}
    for page_idx, y, x, text in elements:
        grouped.setdefault((page_idx, round(y, 1)), []).append((x, text))

    y_sort_key = (lambda key: -key[1]) if sort_y_descending else (lambda key: key[1])
    for key, items in sorted(grouped.items(), key=lambda item: (item[0][0], y_sort_key(item[0]))):
        columns = {
            "date": [],
            "time": [],
            "matchup": [],
            "team": [],
            "player": [],
            "status": [],
            "reason": [],
        }
        for x, text in sorted(items, key=lambda item: item[0]):
            if x < 100:
                columns["date"].append(text)
            elif x < 185:
                columns["time"].append(text)
            elif x < 255:
                columns["matchup"].append(text)
            elif x < 410:
                columns["team"].append(text)
            elif x < 580:
                columns["player"].append(text)
            elif x < 665:
                columns["status"].append(text)
            else:
                columns["reason"].append(text)
        rows.append({name: " ".join(values).strip() for name, values in columns.items()})
    return rows


def _build_injury_report(
    rows: list[dict[str, str]],
    *,
    expected_date: date,
    source_url: str,
    selected_timestamp_et: datetime,
) -> InjuryReport:
    warnings: list[str] = []
    parsed_date = None
    entries_by_team: dict[str, list[InjuryEntry]] = {}
    for row in rows:
        if row["date"] and parsed_date is None:
            for fmt in ("%m/%d/%Y", "%m/%d/%y"):
                try:
                    parsed_date = datetime.strptime(row["date"], fmt).date()
                    break
                except ValueError:
                    continue

        team_full_name = row["team"].strip()
        if not team_full_name:
            continue
        if team_full_name in {"Injury Report:", "Team", "Page"} or re.match(r"^Page \d+$", team_full_name):
            continue
        team_abbr = TEAM_FULL_NAME_TO_ABBR.get(team_full_name)
        if not team_abbr:
            warnings.append(f"Unknown injury report team name: {team_full_name}")
            continue

        reason = row["reason"].strip()
        if reason.upper().startswith("NOT") and not row["player"] and not row["status"]:
            entries_by_team.setdefault(team_abbr, [])
            continue

        raw_status = row["status"].strip()
        if not raw_status:
            continue
        status = INJURY_STATUS_ALIASES.get(raw_status.lower())
        if not status:
            warnings.append(f"Invalid injury status '{raw_status}' for team {team_abbr}")
            continue

        entry = InjuryEntry(
            team_abbr=team_abbr,
            player_name=_injury_report_name_to_display(row["player"]),
            status=status,
            reason=reason,
            matchup=row["matchup"].strip(),
        )
        entries_by_team.setdefault(team_abbr, []).append(entry)

    reliable = True
    if parsed_date is None:
        parsed_date = selected_timestamp_et.date()
    if parsed_date != expected_date:
        warnings.append(f"Injury report date mismatch: expected {expected_date.isoformat()}, got {parsed_date}")
        reliable = False

    if not entries_by_team:
        warnings.append("Injury report parse produced no team entries.")
        reliable = False

    if any(warning.startswith("Invalid injury status") for warning in warnings):
        reliable = False

    return InjuryReport(
        reliable=reliable,
        report_date=parsed_date,
        entries_by_team=entries_by_team,
        warnings=warnings,
        source_url=source_url,
        selected_timestamp_et=selected_timestamp_et,
    )


def _slice_injury_report_for_game(report: InjuryReport, game: GameInfo) -> InjuryReport:
    target_teams = (game.home_team, game.away_team)
    entries_by_team = {team: report.entries_by_team.get(team, []) for team in target_teams}
    warnings = list(report.warnings)
    missing_teams = [team for team in target_teams if team not in report.entries_by_team]
    reliable = report.reliable
    if missing_teams:
        warnings.append(f"Selected injury report missing team section(s): {', '.join(sorted(missing_teams))}")
        reliable = False

    selection_reason = "latest_available_no_tipoff"
    hours_before_tipoff = None
    if game.tipoff_et is not None and report.selected_timestamp_et is not None:
        hours_before_tipoff = max((game.tipoff_et - report.selected_timestamp_et).total_seconds() / 3600.0, 0.0)
        selection_reason = "latest_on_or_before_tipoff"

    return InjuryReport(
        reliable=reliable,
        report_date=report.report_date,
        entries_by_team=entries_by_team,
        warnings=warnings,
        source_url=report.source_url,
        selected_timestamp_et=report.selected_timestamp_et,
        selection_reason=selection_reason,
        hours_before_tipoff=hours_before_tipoff,
    )


def _injury_report_name_to_display(raw_name: str) -> str:
    name = raw_name.strip()
    if "," not in name:
        return name
    last, first = [part.strip() for part in name.split(",", 1)]
    return f"{first} {last}".strip()
