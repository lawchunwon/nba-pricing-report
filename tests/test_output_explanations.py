from __future__ import annotations

import unittest

from pricing.constants import OUTPUT_FIELD_ORDER
from pricing.output import PricingResult


class OutputExplanationTests(unittest.TestCase):
    def test_pricing_result_serializes_explanation_fields_for_json_and_csv(self) -> None:
        result = PricingResult(
            game_date="2026-03-16",
            game_id="0022500990",
            away_team="SAS",
            home_team="LAC",
            game_time_et="Final",
            pricing_status="PRICED",
            confidence="high",
            spread_team_base=-4.6316,
            spread_team_base_netrtg_diff=-6.4,
            spread_schedule=2.65,
            spread_schedule_home_court=2.5,
            spread_schedule_away_travel_bonus=0.15,
            spread_matchup=-0.1065,
            spread_matchup_fg3a_rate_diff=-0.01775,
            spread_recent_form=2.5,
            spread_recent_team_adj=3.3,
            spread_recent_player_adj=-0.0673,
            home_spread_injury_cost=0.7910,
            away_spread_injury_cost=0.6773,
            home_injury_impact_players=[
                {
                    "player_name": "Kawhi Leonard",
                    "status": "Out",
                    "role": "shooter",
                    "is_core": True,
                    "net_cost": 0.3189,
                    "total_shift": -0.1594,
                }
            ],
            away_injury_impact_players=[
                {
                    "player_name": "Dylan Harper",
                    "status": "Out",
                    "role": "primary_creator",
                    "is_core": True,
                    "net_cost": 0.2014,
                    "total_shift": -0.2014,
                }
            ],
        )

        json_record = result.to_record(json_mode=True)
        csv_record = result.to_record(json_mode=False)

        self.assertIn("spread_team_base_netrtg_diff", json_record)
        self.assertIn("spread_schedule_home_court", json_record)
        self.assertIn("spread_matchup_fg3a_rate_diff", json_record)
        self.assertIn("spread_recent_team_adj", json_record)
        self.assertEqual(json_record["home_injury_impact_players"][0]["player_name"], "Kawhi Leonard")

        self.assertIsInstance(csv_record["home_injury_impact_players"], str)
        self.assertIn("Kawhi Leonard", csv_record["home_injury_impact_players"])
        self.assertIn("core", csv_record["home_injury_impact_players"])

    def test_output_field_order_contains_explanation_columns(self) -> None:
        for field_name in (
            "spread_team_base_netrtg_diff",
            "spread_schedule_home_court",
            "spread_matchup_fg3a_rate_diff",
            "spread_recent_team_adj",
            "home_spread_injury_cost",
            "away_spread_injury_cost",
            "home_injury_impact_players",
            "away_injury_impact_players",
        ):
            self.assertIn(field_name, OUTPUT_FIELD_ORDER)


if __name__ == "__main__":
    unittest.main()
