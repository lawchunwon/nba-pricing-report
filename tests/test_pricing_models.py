from __future__ import annotations

import unittest
from dataclasses import replace
from datetime import date
from unittest.mock import patch

from pricing.spread_model import (
    TeamSnapshot,
    apply_market_spread_shrinkage,
    compute_extreme_gap_adjustment,
    compute_favorite_cooldown_adjustment,
    price_spread,
)
import pandas as pd

from pricing.player_model import PlayerContext, build_team_player_metrics, normalize_player_name
from pricing.providers import InjuryEntry
from pricing.total_model import price_total
from pricing.total_model import compute_dead_zone_total_offset, compute_total_uplift_cooldown_adjustment


def make_snapshot(**overrides) -> TeamSnapshot:
    base = TeamSnapshot(
        team_abbr="AAA",
        games_played=40,
        offrtg_season=116.0,
        defrtg_season=112.0,
        netrtg_season=4.0,
        pace_season=99.0,
        offrtg_last5=116.5,
        defrtg_last5=111.5,
        pace_last5=99.5,
        offrtg_last10=117.0,
        defrtg_last10=111.0,
        netrtg_last10=6.0,
        pace_last10=100.0,
        points_for_season=115.0,
        points_for_last5=116.5,
        points_for_last10=117.0,
        points_allowed_proxy_season=110.88,
        points_allowed_proxy_last5=110.94,
        points_allowed_proxy_last10=111.0,
        defense_rank=12,
        weak_defense_pct=0.3793,
        side_netrtg_split=3.0,
        efg_pct=0.56,
        ft_rate=0.21,
        oreb_rate=0.28,
        dreb_rate=0.72,
        reb_rate=0.52,
        tov_rate=0.125,
        steal_rate=0.085,
        fg3a_rate=0.40,
        two_point_rate=0.60,
        paint_share=0.46,
        paint_share_reliable=True,
        days_rest=1,
        is_b2b_second_leg=False,
        recent_games_in_4_nights=1,
        travel_penalty=0.0,
        high_altitude=False,
        player_form_shift=0.2,
        spread_injury_cost=0.0,
        total_injury_shift=0.0,
        pace_injury_drag=0.0,
        core_questionable_or_doubtful=0,
    )
    return replace(base, **overrides)


class PricingModelTests(unittest.TestCase):
    def test_spread_flips_when_teams_swapped_without_home_advantage(self) -> None:
        home = make_snapshot(team_abbr="HOME")
        away = make_snapshot(
            team_abbr="AWAY",
            offrtg_season=112.0,
            defrtg_season=115.0,
            netrtg_season=-3.0,
            pace_season=98.0,
            offrtg_last10=113.0,
            defrtg_last10=116.0,
            netrtg_last10=-3.0,
            pace_last10=98.5,
            side_netrtg_split=-2.0,
            efg_pct=0.53,
            ft_rate=0.18,
            oreb_rate=0.25,
            tov_rate=0.14,
            fg3a_rate=0.36,
            player_form_shift=-0.1,
        )
        with patch("pricing.spread_model.HOME_COURT_BASE", 0.0):
            spread_home = price_spread(home, away)["fair_spread_home_raw"]
            spread_swapped = price_spread(away, home)["fair_spread_home_raw"]
        self.assertAlmostEqual(spread_home, -spread_swapped, places=6)

    def test_total_is_swap_invariant(self) -> None:
        home = make_snapshot(team_abbr="HOME")
        away = make_snapshot(
            team_abbr="AWAY",
            offrtg_season=112.0,
            defrtg_season=115.0,
            netrtg_season=-3.0,
            offrtg_last10=113.0,
            defrtg_last10=116.0,
            netrtg_last10=-3.0,
            side_netrtg_split=-2.0,
            efg_pct=0.53,
            ft_rate=0.18,
            oreb_rate=0.25,
            tov_rate=0.14,
            fg3a_rate=0.36,
            player_form_shift=-0.1,
        )
        with patch("pricing.spread_model.HOME_COURT_BASE", 0.0):
            spread_home = price_spread(home, away)["fair_spread_home_raw"]
            spread_swapped = price_spread(away, home)["fair_spread_home_raw"]
        total_home = price_total(home, away, 114.0, spread_home, date(2026, 1, 20))["fair_total"]
        total_swapped = price_total(away, home, 114.0, spread_swapped, date(2026, 1, 20))["fair_total"]
        self.assertAlmostEqual(total_home, total_swapped, places=6)

    def test_home_core_absence_reduces_spread(self) -> None:
        healthy_home = make_snapshot(team_abbr="HOME", spread_injury_cost=0.0)
        injured_home = make_snapshot(team_abbr="HOME", spread_injury_cost=0.8)
        away = make_snapshot(team_abbr="AWAY", netrtg_season=2.0, netrtg_last10=1.5)

        healthy_spread = price_spread(healthy_home, away)["fair_spread_home_raw"]
        injured_spread = price_spread(injured_home, away)["fair_spread_home_raw"]
        self.assertLess(injured_spread, healthy_spread)

    def test_rim_protector_absence_pushes_total_up(self) -> None:
        home = make_snapshot(team_abbr="HOME")
        healthy_away = make_snapshot(team_abbr="AWAY", total_injury_shift=0.0)
        rim_protector_out = make_snapshot(team_abbr="AWAY", total_injury_shift=0.6)

        healthy_total = price_total(home, healthy_away, 114.0, 0.0, date(2026, 1, 20))["fair_total"]
        rim_out_total = price_total(home, rim_protector_out, 114.0, 0.0, date(2026, 1, 20))["fair_total"]
        self.assertGreater(rim_out_total, healthy_total)

    def test_contender_pace_drag_reduces_expected_pace(self) -> None:
        normal_home = make_snapshot(team_abbr="HOME", netrtg_season=2.0, defrtg_season=114.5, games_played=55)
        normal_away = make_snapshot(team_abbr="AWAY", netrtg_season=1.5, defrtg_season=114.3, games_played=55)
        contender_home = make_snapshot(team_abbr="HOME", netrtg_season=6.0, defrtg_season=111.5, games_played=64)
        contender_away = make_snapshot(team_abbr="AWAY", netrtg_season=5.5, defrtg_season=111.0, games_played=64)

        normal_total = price_total(normal_home, normal_away, 114.0, 0.5, date(2026, 3, 12))
        contender_total = price_total(contender_home, contender_away, 114.0, 0.5, date(2026, 3, 12))

        self.assertLess(contender_total["expected_pace"], normal_total["expected_pace"])

    def test_pace_injury_drag_reduces_total(self) -> None:
        healthy_home = make_snapshot(team_abbr="HOME", pace_injury_drag=0.0, total_injury_shift=0.0)
        healthy_away = make_snapshot(team_abbr="AWAY", pace_injury_drag=0.0, total_injury_shift=0.0)
        injured_home = make_snapshot(team_abbr="HOME", pace_injury_drag=0.8, total_injury_shift=-0.5)

        healthy_total = price_total(healthy_home, healthy_away, 114.0, 1.0, date(2026, 3, 12))["fair_total"]
        injured_total = price_total(injured_home, healthy_away, 114.0, 1.0, date(2026, 3, 12))["fair_total"]

        self.assertLess(injured_total, healthy_total)

    def test_market_shrinkage_only_applies_beyond_threshold(self) -> None:
        result = apply_market_spread_shrinkage(12.0, 8.5)

        self.assertAlmostEqual(float(result["spread_market_shrinkage"]), -0.5, places=4)
        self.assertAlmostEqual(float(result["spread_edge_decay"]), 0.0, places=4)
        self.assertAlmostEqual(float(result["fair_spread_home"]), 11.5, places=4)

    def test_market_shrinkage_is_disabled_without_market_line(self) -> None:
        result = apply_market_spread_shrinkage(7.25, None)

        self.assertEqual(result["fair_spread_home"], 7.25)
        self.assertEqual(result["spread_market_shrinkage"], 0.0)
        self.assertEqual(result["spread_edge_decay"], 0.0)

    def test_edge_decay_applies_after_stage_one(self) -> None:
        result = apply_market_spread_shrinkage(16.0, 8.0)

        self.assertAlmostEqual(float(result["spread_market_shrinkage"]), -2.75, places=4)
        self.assertAlmostEqual(float(result["spread_edge_decay"]), -0.1875, places=4)
        self.assertAlmostEqual(float(result["fair_spread_home"]), 13.0625, places=4)

    def test_extreme_gap_adjustment_only_applies_above_threshold(self) -> None:
        self.assertEqual(compute_extreme_gap_adjustment(9.5), 0.0)
        self.assertAlmostEqual(compute_extreme_gap_adjustment(12.0), 0.0, places=4)

    def test_favorite_cooldown_is_non_linear_and_discounted_by_support(self) -> None:
        unsupported = compute_favorite_cooldown_adjustment(
            12.0,
            spread_possession_paint=0.2,
            spread_injury_rotation=0.0,
        )
        supported = compute_favorite_cooldown_adjustment(
            12.0,
            spread_possession_paint=2.0,
            spread_injury_rotation=0.0,
        )

        self.assertLess(unsupported, 0.0)
        self.assertLess(abs(supported), abs(unsupported))

    def test_stage_caps_preserve_side_for_meaningful_raw_edge(self) -> None:
        result = apply_market_spread_shrinkage(-3.0, 5.0)

        self.assertLess(float(result["fair_spread_home"]), 0.0)
        self.assertFalse(bool(result["spread_flip_guard_applied"]))

    def test_high_confidence_market_conflict_skips_stage_two(self) -> None:
        result = apply_market_spread_shrinkage(4.0, -4.0, spread_team_base=2.5)

        self.assertEqual(int(result["spread_flip_guard_stage"]), 0)
        self.assertAlmostEqual(float(result["spread_market_shrinkage"]), -1.8, places=4)
        self.assertAlmostEqual(float(result["spread_edge_decay"]), 0.0, places=4)
        self.assertAlmostEqual(float(result["fair_spread_home"]), 2.2, places=4)

    def test_high_tempo_environment_adds_total_uplift(self) -> None:
        home = make_snapshot(
            team_abbr="HOME",
            pace_season=101.5,
            pace_last10=103.0,
            offrtg_season=118.5,
            offrtg_last10=120.0,
            defrtg_season=116.5,
        )
        away = make_snapshot(
            team_abbr="AWAY",
            pace_season=100.8,
            pace_last10=102.2,
            offrtg_season=117.8,
            offrtg_last10=119.2,
            defrtg_season=116.0,
        )

        total = price_total(home, away, 114.0, 1.0, date(2026, 3, 12))
        self.assertGreater(total["total_environment_uplift"], 0.0)
        self.assertEqual(total["total_base_offset"], 0.0)

    def test_spread_returns_explanation_components(self) -> None:
        home = make_snapshot(
            team_abbr="HOME",
            side_netrtg_split=3.5,
            fg3a_rate=0.34,
            days_rest=1,
            travel_penalty=0.0,
            player_form_shift=0.2,
            spread_injury_cost=0.7,
            netrtg_season=1.0,
            netrtg_last10=6.0,
        )
        away = make_snapshot(
            team_abbr="AWAY",
            side_netrtg_split=1.0,
            fg3a_rate=0.38,
            days_rest=1,
            travel_penalty=0.5,
            player_form_shift=-0.3,
            spread_injury_cost=0.2,
            netrtg_season=5.0,
            netrtg_last10=4.0,
        )

        result = price_spread(home, away)

        self.assertAlmostEqual(result["spread_schedule_home_court"], 2.5, places=4)
        self.assertAlmostEqual(result["spread_schedule_away_travel_bonus"], 0.15, places=4)
        self.assertAlmostEqual(result["spread_matchup_fg3a_rate_diff"], -0.04, places=4)
        self.assertAlmostEqual(result["spread_recent_team_adj"], 3.6, places=4)
        self.assertAlmostEqual(result["spread_recent_player_adj"], 0.2, places=4)
        self.assertAlmostEqual(result["spread_recent_form_pre_cap"], 3.8, places=4)

    def test_build_team_player_metrics_exposes_injury_impact_players(self) -> None:
        context = PlayerContext(
            players=pd.DataFrame(
                [
                    {
                        "TEAM_ABBREVIATION": "LAC",
                        "PLAYER_NAME": "Kawhi Leonard",
                        "PLAYER_VALUE": 0.55,
                        "BROAD_ROLE": "shooter",
                        "IS_CORE": True,
                        "FORM_DELTA": 0.2,
                    },
                    {
                        "TEAM_ABBREVIATION": "LAC",
                        "PLAYER_NAME": "Sean Pedulla",
                        "PLAYER_VALUE": 0.12,
                        "BROAD_ROLE": "primary_creator",
                        "IS_CORE": False,
                        "FORM_DELTA": 0.0,
                    },
                ]
            ),
            freshness_score=1.0,
            freshness_ok=True,
            latest_extract_et=date(2026, 3, 15),
        )

        metrics = build_team_player_metrics(
            context,
            "LAC",
            [
                InjuryEntry("LAC", "Kawhi Leonard", "Out", "ankle", "SAS @ LAC"),
                InjuryEntry("LAC", "Sean Pedulla", "Out", "two-way", "SAS @ LAC"),
            ],
        )

        self.assertEqual(metrics.injury_impact_players[0]["player_name"], "Kawhi Leonard")
        self.assertTrue(metrics.injury_impact_players[0]["is_core"])
        self.assertIn("net_cost", metrics.injury_impact_players[0])

    def test_slow_elite_defense_environment_has_no_uplift(self) -> None:
        home = make_snapshot(
            team_abbr="HOME",
            pace_season=95.0,
            pace_last10=94.5,
            offrtg_season=111.0,
            offrtg_last10=111.5,
            defrtg_season=110.0,
            games_played=64,
        )
        away = make_snapshot(
            team_abbr="AWAY",
            pace_season=94.8,
            pace_last10=94.0,
            offrtg_season=110.5,
            offrtg_last10=111.0,
            defrtg_season=109.5,
            games_played=64,
        )

        total = price_total(home, away, 114.0, 1.0, date(2026, 3, 12))
        self.assertEqual(total["total_environment_uplift"], 0.0)
        self.assertEqual(total["total_base_offset"], 0.0)

    def test_total_market_shrinkage_is_zero_without_market_line(self) -> None:
        home = make_snapshot(team_abbr="HOME")
        away = make_snapshot(team_abbr="AWAY")

        total = price_total(home, away, 114.0, 0.5, date(2026, 3, 12))
        self.assertEqual(total["total_market_shrinkage"], 0.0)
        self.assertEqual(total["fair_total"], total["fair_total_raw"])

    def test_dead_zone_total_offset_is_zero_inside_dead_zone(self) -> None:
        self.assertEqual(compute_dead_zone_total_offset(224.0, 225.0), 0.0)

    def test_dead_zone_total_offset_is_monotonic_and_capped(self) -> None:
        small_gap = compute_dead_zone_total_offset(220.0, 223.0)
        big_gap = compute_dead_zone_total_offset(220.0, 235.0)

        self.assertGreater(big_gap, small_gap)
        self.assertLessEqual(big_gap, 2.5)

    def test_uplift_cooldown_is_negative_only_when_triggered(self) -> None:
        adjustment, flags = compute_total_uplift_cooldown_adjustment(
            total_environment_uplift=4.2,
            strong_defense_pair=True,
            total_b2b_context=-1.0,
            total_recent_scoring_context=-5.0,
        )

        self.assertEqual(flags, 3)
        self.assertLess(adjustment, 0.0)

    def test_recent_form_cap_is_wider_than_previous_version(self) -> None:
        home = make_snapshot(team_abbr="HOME", netrtg_season=0.0, netrtg_last10=10.0, player_form_shift=0.0)
        away = make_snapshot(team_abbr="AWAY", netrtg_season=0.0, netrtg_last10=-5.0, player_form_shift=0.0)

        spread = price_spread(home, away)
        self.assertEqual(spread["spread_recent_form"], 2.5)

    def test_possession_paint_component_rewards_extra_possessions(self) -> None:
        home = make_snapshot(team_abbr="HOME", oreb_rate=0.34, dreb_rate=0.76, reb_rate=0.56, steal_rate=0.10, paint_share=0.50)
        away = make_snapshot(team_abbr="AWAY", oreb_rate=0.24, dreb_rate=0.66, reb_rate=0.48, steal_rate=0.07, paint_share=0.40)

        spread = price_spread(home, away)
        self.assertGreater(spread["spread_possession_paint"], 0.0)

    def test_normalize_player_name_strips_diacritics(self) -> None:
        self.assertEqual(normalize_player_name("Nikola Vučević"), normalize_player_name("Nikola Vucevic"))
        self.assertEqual(normalize_player_name("Nikola Topić"), normalize_player_name("Nikola Topic"))


if __name__ == "__main__":
    unittest.main()
