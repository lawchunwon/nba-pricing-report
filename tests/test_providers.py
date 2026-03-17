from __future__ import annotations
import unittest
from datetime import date, datetime
from unittest.mock import patch

from pricing.constants import ET
from pricing.providers import (
    EspnEventInfo,
    GameInfo,
    InjuryReportCandidate,
    _parse_espn_market_line_payload,
    _parse_espn_summary_payload,
    _parse_game_time_eastern,
    discover_injury_report_candidates,
    select_injury_report_candidate,
)


class ProviderSelectionTests(unittest.TestCase):
    def test_selects_latest_injury_report_before_tipoff(self) -> None:
        game = GameInfo(
            game_id="0022500959",
            game_date=date(2026, 3, 12),
            home_team="OKC",
            away_team="BOS",
            home_team_name="Oklahoma City Thunder",
            away_team_name="Boston Celtics",
            game_time_et="Final",
            tipoff_et=datetime(2026, 3, 12, 21, 30, tzinfo=ET),
        )
        candidates = [
            InjuryReportCandidate(datetime(2026, 3, 12, 12, 0, tzinfo=ET), "url_a", "page"),
            InjuryReportCandidate(datetime(2026, 3, 12, 18, 0, tzinfo=ET), "url_b", "page"),
            InjuryReportCandidate(datetime(2026, 3, 12, 22, 0, tzinfo=ET), "url_c", "page"),
        ]

        selected = select_injury_report_candidate(game, candidates)
        self.assertEqual(selected.url, "url_b")

    def test_raises_when_no_report_exists_before_tipoff(self) -> None:
        game = GameInfo(
            game_id="0022500959",
            game_date=date(2026, 3, 12),
            home_team="OKC",
            away_team="BOS",
            home_team_name="Oklahoma City Thunder",
            away_team_name="Boston Celtics",
            game_time_et="Final",
            tipoff_et=datetime(2026, 3, 12, 9, 0, tzinfo=ET),
        )
        candidates = [
            InjuryReportCandidate(datetime(2026, 3, 12, 10, 0, tzinfo=ET), "url_a", "page"),
        ]

        with self.assertRaises(RuntimeError):
            select_injury_report_candidate(game, candidates)

    def test_discovers_fallback_injury_reports_even_when_official_page_has_earlier_files(self) -> None:
        game = GameInfo(
            game_id="0022500983",
            game_date=date(2026, 3, 16),
            home_team="ATL",
            away_team="ORL",
            home_team_name="Atlanta Hawks",
            away_team_name="Orlando Magic",
            game_time_et="7:00 pm ET",
            tipoff_et=datetime(2026, 3, 16, 19, 0, tzinfo=ET),
        )
        page_html = (
            '<a href="https://ak-static.cms.nba.com/referee/injury/'
            'Injury-Report_2026-03-16_12_00PM.pdf">Noon report</a>'
        )
        fallback_times = [
            datetime(2026, 3, 16, 12, 0, tzinfo=ET),
            datetime(2026, 3, 16, 18, 0, tzinfo=ET),
        ]

        with patch("pricing.providers._fallback_injury_probe_times", return_value=fallback_times):
            with patch("pricing.providers._http_client") as mock_http_client:
                client = mock_http_client.return_value
                client.fetch_text.return_value = page_html
                client.probe_pdf.side_effect = (
                    lambda url, *, data_game_date, force_refresh=False: url.endswith(
                        "Injury-Report_2026-03-16_06_00PM.pdf"
                    )
                )

                candidates = discover_injury_report_candidates(date(2026, 3, 16), [game])

        self.assertEqual(
            [candidate.url for candidate in candidates],
            [
                "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-03-16_12_00PM.pdf",
                "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-03-16_06_00PM.pdf",
            ],
        )
        self.assertEqual(candidates[-1].source, "fallback_probe")

    def test_ignores_probe_failures_while_keeping_known_injury_reports(self) -> None:
        game = GameInfo(
            game_id="0022500983",
            game_date=date(2026, 3, 16),
            home_team="ATL",
            away_team="ORL",
            home_team_name="Atlanta Hawks",
            away_team_name="Orlando Magic",
            game_time_et="7:00 pm ET",
            tipoff_et=datetime(2026, 3, 16, 19, 0, tzinfo=ET),
        )
        page_html = (
            '<a href="https://ak-static.cms.nba.com/referee/injury/'
            'Injury-Report_2026-03-16_12_00PM.pdf">Noon report</a>'
        )
        fallback_times = [datetime(2026, 3, 16, 18, 0, tzinfo=ET)]

        with patch("pricing.providers._fallback_injury_probe_times", return_value=fallback_times):
            with patch("pricing.providers._http_client") as mock_http_client:
                client = mock_http_client.return_value
                client.fetch_text.return_value = page_html
                client.probe_pdf.side_effect = RuntimeError("403 from late injury pdf")

                candidates = discover_injury_report_candidates(date(2026, 3, 16), [game])

        self.assertEqual(len(candidates), 1)
        self.assertEqual(
            candidates[0].url,
            "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-03-16_12_00PM.pdf",
        )

    def test_force_refresh_bypasses_cached_injury_page_and_probes(self) -> None:
        game = GameInfo(
            game_id="0022500983",
            game_date=date(2026, 3, 16),
            home_team="ATL",
            away_team="ORL",
            home_team_name="Atlanta Hawks",
            away_team_name="Orlando Magic",
            game_time_et="7:00 pm ET",
            tipoff_et=datetime(2026, 3, 16, 19, 0, tzinfo=ET),
        )
        page_html = (
            '<a href="https://ak-static.cms.nba.com/referee/injury/'
            'Injury-Report_2026-03-16_12_00PM.pdf">Noon report</a>'
        )
        fallback_times = [datetime(2026, 3, 16, 18, 0, tzinfo=ET)]

        with patch("pricing.providers._fallback_injury_probe_times", return_value=fallback_times):
            with patch("pricing.providers._http_client") as mock_http_client:
                client = mock_http_client.return_value
                client.fetch_text.return_value = page_html
                client.probe_pdf.side_effect = (
                    lambda url, *, data_game_date, force_refresh=False: (
                        force_refresh and url.endswith("Injury-Report_2026-03-16_06_00PM.pdf")
                    )
                )

                candidates = discover_injury_report_candidates(
                    date(2026, 3, 16),
                    [game],
                    force_refresh=True,
                )

        self.assertEqual(len(candidates), 2)
        client.fetch_text.assert_called_once()
        self.assertTrue(client.fetch_text.call_args.kwargs["force_refresh"])
        self.assertTrue(client.probe_pdf.call_args.kwargs["force_refresh"])

    def test_game_time_eastern_is_interpreted_as_et_wall_clock(self) -> None:
        parsed = _parse_game_time_eastern("2026-03-12T19:00:00Z")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.hour, 19)
        self.assertEqual(parsed.tzinfo, ET)

    def test_parse_espn_market_line_payload_extracts_home_close_and_total(self) -> None:
        event = EspnEventInfo(
            event_id="401810814",
            game_date=date(2026, 3, 12),
            away_team="BOS",
            home_team="OKC",
            away_team_name="Boston Celtics",
            home_team_name="Oklahoma City Thunder",
            status_name="STATUS_FINAL",
            completed=True,
            summary_url="https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event=401810814",
        )
        payload = {
            "items": [
                {
                    "provider": {"id": "100", "name": "Draft Kings"},
                    "homeTeamOdds": {
                        "open": {"pointSpread": {"alternateDisplayValue": "-6.5"}},
                        "close": {"pointSpread": {"alternateDisplayValue": "-8.5"}},
                    },
                    "open": {"total": {"alternateDisplayValue": "216.5"}},
                    "close": {"total": {"alternateDisplayValue": "216.5"}},
                }
            ]
        }

        market_line = _parse_espn_market_line_payload(payload, event)
        self.assertIsNotNone(market_line)
        assert market_line is not None
        self.assertEqual(market_line.market_home_open_line, -6.5)
        self.assertEqual(market_line.market_home_close_line, -8.5)
        self.assertEqual(market_line.market_total_close, 216.5)
        self.assertEqual(market_line.market_implied_spread_home_close, 8.5)

    def test_parse_espn_summary_payload_extracts_final_scores(self) -> None:
        payload = {
            "header": {
                "competitions": [
                    {
                        "status": {"type": {"completed": True}},
                        "competitors": [
                            {"homeAway": "home", "score": "104", "team": {"abbreviation": "OKC"}},
                            {"homeAway": "away", "score": "102", "team": {"abbreviation": "BOS"}},
                        ],
                    }
                ]
            }
        }

        summary = _parse_espn_summary_payload(payload, "401810814")
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary.home_score, 104)
        self.assertEqual(summary.away_score, 102)
        self.assertEqual(summary.actual_home_margin, 2)
        self.assertEqual(summary.actual_total, 206)


if __name__ == "__main__":
    unittest.main()
