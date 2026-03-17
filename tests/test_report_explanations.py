from __future__ import annotations

import unittest

from generate_pricing_reports import detailed_section, user_section


class ReportExplanationTests(unittest.TestCase):
    def test_detailed_section_renders_numeric_reason_breakdown(self) -> None:
        row = {
            "away_team": "SAS",
            "home_team": "LAC",
            "fair_spread_home": 0.0934,
            "fair_total": 238.5488,
            "expected_home_points": 119.3211,
            "expected_away_points": 119.2277,
            "selected_injury_report_timestamp_et": "2026-03-16T22:00:00-04:00",
            "fair_spread_home_raw": 0.2668,
            "spread_market_shrinkage": -0.1201,
            "spread_edge_decay": -0.0534,
            "spread_team_base": -4.6316,
            "spread_injury_rotation": -0.5685,
            "spread_schedule": 2.65,
            "spread_matchup": -0.1065,
            "spread_recent_form": 2.5,
            "spread_team_base_netrtg_diff": -6.4,
            "spread_team_base_offrtg_diff": -3.2,
            "spread_team_base_defrtg_diff": 3.1,
            "spread_schedule_home_court": 2.5,
            "spread_schedule_rest_edge": 0.0,
            "spread_schedule_away_travel_bonus": 0.15,
            "spread_matchup_fg3a_rate_diff": -0.01775,
            "home_fg3a_rate": 0.3320,
            "away_fg3a_rate": 0.3498,
            "spread_recent_team_adj": 3.3,
            "spread_recent_player_adj": -0.0673,
            "home_player_form_shift": 0.0947,
            "away_player_form_shift": 0.2631,
            "home_spread_injury_cost": 0.7910,
            "away_spread_injury_cost": 0.6773,
            "home_injury_impact_players": [
                {"player_name": "Kawhi Leonard", "status": "Out", "role": "shooter", "is_core": True, "net_cost": 0.3189}
            ],
            "away_injury_impact_players": [
                {"player_name": "Dylan Harper", "status": "Out", "role": "primary_creator", "is_core": True, "net_cost": 0.2014}
            ],
            "total_base_total": 233.7391,
            "total_environment_uplift": 4.245,
            "total_shot_ft": 1.8592,
            "total_injury_rotation": -2.0195,
            "total_schedule": -0.275,
            "total_endgame_variance": 1.0,
            "expected_pace": 99.2691,
            "expected_combined_efficiency": 235.46,
            "total_opponent_defense_context": -0.3103,
            "total_recent_scoring_context": 23.6,
            "pricing_status": "PRICED",
            "confidence": "high",
            "warnings": [],
        }

        rendered = detailed_section(row)

        self.assertIn("赛季级底盘", rendered)
        self.assertIn("核心球员伤病", rendered)
        self.assertIn("三分出手率", rendered)
        self.assertIn("近期状态", rendered)
        self.assertIn("主场/赛程优势", rendered)
        self.assertIn("Kawhi Leonard", rendered)
        self.assertIn("Dylan Harper", rendered)

    def test_user_section_renders_compact_reason_breakdown(self) -> None:
        row = {
            "away_team": "SAS",
            "home_team": "LAC",
            "fair_spread_home": 0.0934,
            "fair_total": 238.5488,
            "expected_home_points": 119.3211,
            "expected_away_points": 119.2277,
            "spread_team_base": -4.6316,
            "spread_injury_rotation": -0.5685,
            "spread_schedule": 2.65,
            "spread_matchup": -0.1065,
            "spread_recent_form": 2.5,
            "total_base_total": 233.7391,
            "total_shot_ft": 1.8592,
            "total_environment_uplift": 4.245,
            "total_injury_rotation": -2.0195,
            "total_schedule": -0.275,
            "total_endgame_variance": 1.0,
            "home_injury_impact_players": [
                {"player_name": "Kawhi Leonard", "status": "Out", "role": "shooter", "is_core": True, "net_cost": 0.3189}
            ],
            "away_injury_impact_players": [
                {"player_name": "Dylan Harper", "status": "Out", "role": "primary_creator", "is_core": True, "net_cost": 0.2014}
            ],
            "pricing_status": "PRICED",
            "warnings": [],
        }

        rendered = user_section(row)

        self.assertIn("这场为什么是这个数", rendered)
        self.assertIn("赛季底盘", rendered)
        self.assertIn("核心伤病", rendered)
        self.assertIn("近期状态", rendered)
        self.assertIn("赛程/主场", rendered)
        self.assertIn("总分拆解", rendered)
        self.assertIn("Kawhi Leonard", rendered)
        self.assertIn("Dylan Harper", rendered)


if __name__ == "__main__":
    unittest.main()
