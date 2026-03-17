from __future__ import annotations

import itertools
import unittest

import numpy as np
import pandas as pd

from pricing.benchmark import (
    analyze_spread_stage2_sensitivity,
    fit_total_regression_model,
    huber_irls,
    select_spread_parameters,
    select_spread_vnext_configuration,
    select_total_shrinkage_candidate,
    select_total_vnext_configuration,
)


def make_total_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_date": ["2026-03-10", "2026-03-10", "2026-03-11", "2026-03-11", "2026-03-12", "2026-03-12"],
            "away_team": ["A", "C", "E", "G", "I", "K"],
            "home_team": ["B", "D", "F", "H", "J", "L"],
            "actual_total": [228, 241, 219, 233, 245, 214],
            "fair_total_pre_feature": [221.0, 229.5, 214.5, 227.0, 236.0, 216.0],
            "market_total_close": [225.5, 234.5, 220.5, 230.5, 238.5, 215.5],
            "fair_total_raw": [223.0, 231.0, 216.0, 228.5, 238.0, 216.0],
            "fair_total": [223.0, 231.0, 216.0, 228.5, 238.0, 216.0],
            "total_environment_uplift": [2.8, 4.2, 0.0, 3.4, 4.6, 0.0],
            "expected_pace": [98.5, 101.2, 95.0, 99.3, 100.5, 94.8],
            "expected_combined_efficiency": [223.5, 228.0, 219.0, 225.5, 227.0, 218.5],
            "total_opponent_defense_context": [0.25, 0.60, -0.35, 0.15, 0.55, -0.10],
            "total_b2b_context": [-0.25, -1.25, 0.0, -0.5, -1.5, 0.0],
            "total_recent_scoring_context": [3.0, 6.2, -3.8, 1.6, 5.4, -1.2],
            "total_recent_points_allowed_context": [1.5, 3.4, -2.2, 0.4, 2.8, -0.6],
            "total_defense_scoring_interaction_context": [0.75, 3.72, 1.33, 0.24, 2.97, 0.12],
            "total_recent_window_weight": [1.0, 1.0, 0.5, 1.0, 1.0, 0.35],
            "total_cooldown_flag_count": [0, 3, 1, 1, 2, 0],
            "spread_team_base_raw": [6.5, -4.2, 8.3, -7.1, 5.8, -3.8],
            "spread_team_base": [6.0, -4.0, 7.5, -6.5, 5.5, -3.5],
            "spread_injury_rotation": [0.5, -0.5, 0.2, -0.4, 0.3, -0.2],
            "spread_schedule": [2.5, 2.0, 2.5, 2.5, 2.5, 2.0],
            "spread_matchup": [0.2, -0.3, 0.1, -0.2, 0.0, -0.1],
            "spread_possession_paint_raw": [1.1, -0.72, 1.41, -1.05, 0.88, -0.57],
            "spread_oreb_matchup_adv": [0.03, -0.02, 0.04, -0.03, 0.025, -0.015],
            "spread_rebound_control_edge": [0.02, -0.01, 0.03, -0.02, 0.015, -0.01],
            "spread_ball_security_edge": [0.02, -0.015, 0.025, -0.02, 0.02, -0.01],
            "spread_turnover_pressure_edge": [0.03, -0.02, 0.035, -0.025, 0.02, -0.015],
            "spread_paint_pressure_edge": [0.052, -0.034, 0.064, -0.05, 0.041, -0.03],
            "spread_possession_paint": [1.1, -0.7, 1.3, -1.1, 0.9, -0.6],
            "spread_recent_form": [2.5, -1.0, 2.0, -2.5, 1.5, -1.5],
            "fair_spread_home_raw": [11.0, -4.5, 13.1, -8.2, 10.0, -4.7],
            "spread_extreme_gap_adjustment": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "spread_favorite_cooldown": [-0.3, 0.0, -0.6, 0.0, -0.2, 0.0],
            "market_implied_spread_home_close": [8.0, -2.0, 10.5, -5.0, 6.5, -3.0],
            "actual_home_margin": [9.0, -3.0, 11.0, -6.0, 7.0, -2.0],
            "fair_spread_home": [8.2, -2.3, 10.1, -5.5, 6.8, -2.8],
            "spread_edge_vs_close_adjusted": [0.2, -0.3, -0.4, -0.5, 0.3, 0.2],
            "spread_pick_result_vs_close_adjusted": ["WIN", "LOSS", "WIN", "WIN", "WIN", "LOSS"],
            "abs_error_model_total": [5.0, 10.0, 3.0, 4.5, 7.0, 2.0],
        }
    )


class BenchmarkSelectionTests(unittest.TestCase):
    def test_huber_irls_matches_bruteforce_reference(self) -> None:
        x = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [2.0, 1.0],
                [1.5, -0.5],
            ],
            dtype=float,
        )
        y = np.array([2.0, -0.5, 1.6, 2.4, 2.2], dtype=float)
        beta = huber_irls(x, y, delta=1.0, ridge=0.0)
        reference = self._bruteforce_huber_reference(x, y, delta=1.0)
        for observed, expected in zip(beta, reference):
            self.assertLess(abs(observed - expected) / max(abs(expected), 1e-6), 0.01)

    def test_fit_total_regression_model_emits_stable_payload(self) -> None:
        frame = make_total_frame()
        model = fit_total_regression_model(frame, flag_coef=0.40)

        self.assertIn("intercept", model)
        self.assertIn("coefficients", model)
        self.assertIn("stability_rows", model)
        self.assertIn("total_opponent_defense_context", model["coefficients"])

    def test_select_total_shrinkage_candidate_returns_valid_factor(self) -> None:
        frame = make_total_frame().copy()
        frame["candidate_fair_total_raw"] = frame["fair_total_raw"]
        selected = select_total_shrinkage_candidate(frame)

        self.assertIn(selected["factor"], {0.0, 0.1, 0.15})

    def test_select_spread_parameters_returns_frozen_candidate(self) -> None:
        frame = make_total_frame()
        selected = select_spread_parameters(frame)

        self.assertIn("favorite_threshold", selected)
        self.assertIn("mae", selected)

    def test_select_spread_vnext_configuration_returns_selection(self) -> None:
        frame = make_total_frame()
        selected = select_spread_vnext_configuration(frame)

        self.assertIn("evaluated_frame", selected)
        self.assertIn("baseline", selected)
        self.assertIn("sweep_rows", selected)
        self.assertIn("team_base_cap", selected)

    def test_analyze_spread_stage2_sensitivity_returns_recommendation_payload(self) -> None:
        frame = make_total_frame()
        selected = select_spread_vnext_configuration(frame)
        analysis = analyze_spread_stage2_sensitivity(frame, selected)

        self.assertIn("baseline", analysis)
        self.assertIn("team_base_rows", analysis)
        self.assertIn("favorite_rows", analysis)
        self.assertIn("weight_rows", analysis)

    def test_select_total_vnext_configuration_returns_selection(self) -> None:
        frame = make_total_frame()
        selected = select_total_vnext_configuration(frame)

        self.assertIn("flag_coef", selected)
        self.assertIn("market_shrink_selection", selected)
        self.assertIn("evaluated_frame", selected)

    def _bruteforce_huber_reference(self, x: np.ndarray, y: np.ndarray, *, delta: float) -> np.ndarray:
        coarse_ranges = [
            np.linspace(0.0, 0.5, 101),
            np.linspace(1.0, 1.7, 101),
            np.linspace(-0.7, -0.1, 101),
        ]
        best_beta = self._grid_search_huber(x, y, delta, coarse_ranges)
        refine_ranges = [
            np.linspace(best_beta[0] - 0.03, best_beta[0] + 0.03, 121),
            np.linspace(best_beta[1] - 0.05, best_beta[1] + 0.05, 121),
            np.linspace(best_beta[2] - 0.05, best_beta[2] + 0.05, 121),
        ]
        return self._grid_search_huber(x, y, delta, refine_ranges)

    def _grid_search_huber(self, x: np.ndarray, y: np.ndarray, delta: float, ranges: list[np.ndarray]) -> np.ndarray:
        best_beta = None
        best_loss = None
        for beta in itertools.product(*ranges):
            intercept = beta[0]
            coef = np.array(beta[1:], dtype=float)
            residuals = y - (intercept + x @ coef)
            abs_residuals = np.abs(residuals)
            huber = np.where(
                abs_residuals <= delta,
                0.5 * np.square(residuals),
                delta * (abs_residuals - 0.5 * delta),
            )
            loss = float(np.sum(huber))
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_beta = np.array(beta, dtype=float)
        assert best_beta is not None
        return best_beta


if __name__ == "__main__":
    unittest.main()
