"""Offline checks for independent credit searches; no optimizer is called."""

import copy
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import fixed_capital_common as common
import run_fixed_capital_experiment as experiment


def candidate(fleet, profit=None, status="completed_feasible", feasible=True):
    return {
        "fixed_fleet": fleet,
        "feasible": feasible,
        "three_year_profit": profit,
        "status_tag": status,
        "candidate_dir": "candidates/F%04d" % fleet,
    }


class InitialGridTests(unittest.TestCase):
    def test_physical_credit_bounds_include_one_upper_and_all_step_multiples(self):
        for maximum in (185, 370, 555, 740, 1111):
            with self.subTest(maximum=maximum):
                expected = sorted({1, maximum, *range(50, maximum + 1, 50)})
                self.assertEqual(experiment.initial_grid(maximum), expected)

    def test_small_domain_does_not_disappear_below_old_coarse_minimum(self):
        self.assertEqual(experiment.initial_grid(1), [1])
        self.assertEqual(experiment.initial_grid(37), [1, 37])
        self.assertEqual(experiment.initial_grid(50), [1, 50])

    def test_custom_step_still_preserves_both_endpoints(self):
        self.assertEqual(experiment.initial_grid(201, step=100), [1, 100, 200, 201])


class RefinementGridTests(unittest.TestCase):
    def assert_valid_grid(self, grid, maximum):
        self.assertEqual(grid, sorted(set(grid)))
        self.assertTrue(all(isinstance(x, int) and 1 <= x <= maximum for x in grid))
        self.assertIn(1, grid)
        self.assertIn(maximum, grid)

    def assert_interval_covered(self, grid, lower, upper):
        missing = set(range(lower, upper + 1)) - set(grid)
        self.assertFalse(missing, "Missing integer fleets: %s" % sorted(missing))

    def test_all_local_maxima_get_their_neighbor_cells_even_below_near_best(self):
        rows = [
            candidate(1, 5), candidate(50, 20), candidate(100, 10),
            candidate(150, 3), candidate(200, 12), candidate(250, 8),
            candidate(300, 1),
        ]
        grid = experiment.refinement_grid(rows, 300)
        self.assert_valid_grid(grid, 300)
        self.assert_interval_covered(grid, 1, 100)
        self.assert_interval_covered(grid, 150, 250)

    def test_nonmaximal_near_best_points_extend_the_refined_region(self):
        rows = [
            candidate(1, 20), candidate(50, 90), candidate(100, 98.5),
            candidate(150, 99), candidate(200, 100), candidate(250, 80),
            candidate(300, 50),
        ]
        grid = experiment.refinement_grid(rows, 300, near_fraction=.02)
        self.assert_valid_grid(grid, 300)
        # F100 is not a local maximum, but its 50..150 neighbor cell matters.
        self.assert_interval_covered(grid, 50, 250)

    def test_negative_profit_near_best_uses_absolute_best_scale(self):
        rows = [
            candidate(1, -200), candidate(50, -105), candidate(100, -101.5),
            candidate(150, -101), candidate(200, -100), candidate(250, -120),
            candidate(300, -150),
        ]
        grid = experiment.refinement_grid(rows, 300, near_fraction=.02)
        self.assert_valid_grid(grid, 300)
        self.assert_interval_covered(grid, 50, 250)

    def test_infeasible_boundary_is_filled_in_both_directions(self):
        rows = [
            candidate(1, 1), candidate(50, 10),
            candidate(100, status="budget_precheck_infeasible", feasible=False),
            candidate(150, 9), candidate(200, 1),
        ]
        grid = experiment.refinement_grid(rows, 200)
        self.assert_valid_grid(grid, 200)
        self.assert_interval_covered(grid, 50, 150)

    def test_unresolved_and_error_points_are_not_silently_pruned(self):
        rows = [
            candidate(1, status="budget_precheck_infeasible", feasible=False),
            candidate(50, status="budget_precheck_infeasible", feasible=False),
            candidate(100, status="unresolved", feasible=False),
            candidate(150, status="error", feasible=False),
            candidate(200, status="budget_precheck_infeasible", feasible=False),
        ]
        grid = experiment.refinement_grid(rows, 250)
        self.assert_valid_grid(grid, 250)
        self.assert_interval_covered(grid, 1, 200)

    def test_no_feasible_coarse_point_still_searches_small_fleets(self):
        grid = experiment.refinement_grid([
            candidate(1, status="budget_precheck_infeasible", feasible=False),
            candidate(50, status="budget_precheck_infeasible", feasible=False),
            candidate(100, status="budget_precheck_infeasible", feasible=False),
            candidate(150, status="budget_precheck_infeasible", feasible=False),
        ], 185)
        self.assert_valid_grid(grid, 185)
        self.assert_interval_covered(grid, 1, 100)

    def test_half_window_is_kept_when_grid_cells_are_narrow(self):
        rows = [candidate(1, 1), candidate(20, 10), candidate(40, 1), candidate(90, 0)]
        grid = experiment.refinement_grid(rows, 90, half_window=50)
        self.assert_valid_grid(grid, 90)
        self.assert_interval_covered(grid, 1, 70)


class BestCandidateTests(unittest.TestCase):
    def test_coarse_best_is_not_lost_when_later_phase_is_worse(self):
        coarse_best = candidate(100, 101)
        rows = [candidate(50, 90), coarse_best, candidate(111, 100), candidate(110, 99)]
        self.assertIs(experiment.select_best(rows), coarse_best)

    def test_only_completed_finite_feasible_results_can_win(self):
        winner = candidate(100, 100)
        rows = [
            winner,
            candidate(200, 1000, status="unresolved"),
            candidate(250, 2000, status="error"),
            candidate(300, 3000, feasible=False),
            candidate(350, math.nan), candidate(400, math.inf), candidate(450, -math.inf),
            candidate(500, None),
        ]
        self.assertIs(experiment.select_best(rows), winner)

    def test_no_completed_feasible_result_returns_none(self):
        self.assertIsNone(experiment.select_best([]))
        self.assertIsNone(experiment.select_best([
            candidate(50, status="unresolved", feasible=False),
            candidate(100, status="budget_precheck_infeasible", feasible=False),
        ]))

    def test_negative_profits_and_zero_are_valid_completed_results(self):
        least_loss = candidate(50, -2)
        self.assertIs(experiment.select_best([candidate(100, -10), least_loss]), least_loss)
        zero = candidate(150, 0)
        self.assertIs(experiment.select_best([least_loss, zero]), zero)

    def test_duplicate_phase_references_do_not_remove_the_best_candidate(self):
        winner = candidate(100, 101)
        self.assertIs(experiment.select_best([winner, candidate(111, 100), winner]), winner)


class CandidateFinancialValidationTests(unittest.TestCase):
    def fixture(self):
        expected = {
            "n_stages": 12, "p_o": 10.,
            "financing_profile": {
                "funding_timing_version": "lease_upfront_interest_v1",
                "loan_annual_interest_rate": .03,
                "loan_period_interest_rate": .0075, "gamma": .99,
            },
            "source_sha256": {"frozen_model": "fixture-only"},
        }
        fleet, credit = 2, 100000.
        cash, remaining, principal = 0., credit, 0.
        own, rival, total_interest = 0., 0., 0.
        rows = []
        for quarter in range(1, 13):
            lease = 54000. if quarter == 1 else 43200.
            lease_draw = max(lease - cash, 0.)
            interest = (principal + lease_draw) * .0075
            before_interest = 100000. - lease
            profit = before_interest - interest
            operating_draw = max(-(cash + lease_draw + profit), 0.)
            draw = lease_draw + operating_draw
            row = {
                "stage": quarter, "fleet": fleet,
                "budget_before": cash + remaining,
                "cash_before": cash, "remaining_credit_before": remaining,
                "outstanding_principal_before": principal,
                "total_lease_cost": lease, "lease_draw": lease_draw,
                "cash_after_lease": cash + lease_draw - lease,
                "interest_paid": interest, "profit_before_interest": before_interest,
                "operating_profit_before_lease": 100000., "current_profit": profit,
                "operating_draw": operating_draw, "credit_draw": draw,
                "r_new": fleet if quarter == 1 else 0,
                "r_cont": 0 if quarter == 1 else fleet,
                "wom_pre": own, "wom_o_pre": rival,
            }
            cash += draw + profit
            remaining -= draw
            principal += draw
            total_interest += interest
            own += .3
            rival += .1
            row.update({
                "cash_after": cash, "remaining_credit_after": remaining,
                "outstanding_principal_after": principal,
                "wom_post": own, "wom_o_post": rival,
            })
            rows.append(row)
        summary = {
            **candidate(fleet, sum(row["current_profit"] for row in rows)),
            "p_o": 10., "credit_limit": credit, "provenance": copy.deepcopy(expected),
            "discounted_profit": sum(.99 ** i * row["current_profit"] for i, row in enumerate(rows)),
            "stage_metrics": rows,
            "funding": {
                "total_draw": principal, "outstanding_principal": principal,
                "total_interest": total_interest, "final_cash": cash,
                "final_remaining_credit": remaining,
            },
        }
        return summary, expected

    def test_complete_twelve_quarter_cash_interest_ledger_is_accepted_without_solver(self):
        summary, expected = self.fixture()
        self.assertTrue(common.verify_candidate_summary(summary, expected, fleet=2, credit_limit=100000.))

    def test_missing_repeated_or_unordered_quarters_are_rejected(self):
        for alteration in ("missing", "repeated", "unordered"):
            with self.subTest(alteration=alteration):
                summary, expected = self.fixture()
                if alteration == "missing":
                    summary["stage_metrics"].pop()
                elif alteration == "repeated":
                    summary["stage_metrics"][2]["stage"] = 2
                else:
                    summary["stage_metrics"][1:3] = reversed(summary["stage_metrics"][1:3])
                with self.assertRaises(ValueError):
                    common.verify_candidate_summary(summary, expected)

    def test_cross_credit_price_fleet_and_source_are_rejected(self):
        summary, expected = self.fixture()
        for change in ("credit", "price", "fleet", "source"):
            with self.subTest(change=change):
                altered = copy.deepcopy(summary)
                if change == "credit":
                    altered["credit_limit"] += 1
                elif change == "price":
                    altered["p_o"] = 12
                elif change == "fleet":
                    altered["fixed_fleet"] = 3
                else:
                    altered["provenance"]["source_sha256"]["frozen_model"] = "different"
                with self.assertRaises(ValueError):
                    common.verify_candidate_summary(altered, expected, fleet=2, credit_limit=100000.)

    def test_partial_and_unresolved_candidates_cannot_pass_complete_validation(self):
        for tag in ("unresolved", "error", "budget_precheck_infeasible", "interrupted"):
            with self.subTest(tag=tag):
                summary, expected = self.fixture()
                summary["status_tag"] = tag
                with self.assertRaises(ValueError):
                    common.verify_candidate_summary(summary, expected)

    def test_tampered_cash_draw_interest_and_total_profit_are_rejected(self):
        for field in ("cash_before", "lease_draw", "interest_paid", "cash_after", "credit_draw"):
            with self.subTest(field=field):
                summary, expected = self.fixture()
                summary["stage_metrics"][5][field] += 1
                with self.assertRaises(ValueError):
                    common.verify_candidate_summary(summary, expected)
        for target, field in (("summary", "three_year_profit"), ("funding", "total_interest")):
            with self.subTest(target=target, field=field):
                summary, expected = self.fixture()
                (summary if target == "summary" else summary["funding"])[field] += 1
                with self.assertRaises(ValueError):
                    common.verify_candidate_summary(summary, expected)

    def test_nonfinite_profit_or_funding_cannot_enter_a_valid_summary(self):
        for field in ("three_year_profit", "discounted_profit"):
            with self.subTest(field=field):
                summary, expected = self.fixture()
                summary[field] = math.nan
                with self.assertRaises(ValueError):
                    common.verify_candidate_summary(summary, expected)
        summary, expected = self.fixture()
        summary["funding"]["total_draw"] = math.inf
        with self.assertRaises(ValueError):
            common.verify_candidate_summary(summary, expected)

    def test_both_WOM_state_transitions_are_reconciled(self):
        for field in ("wom_pre", "wom_o_pre"):
            with self.subTest(field=field):
                summary, expected = self.fixture()
                summary["stage_metrics"][7][field] += .01
                with self.assertRaises(ValueError):
                    common.verify_candidate_summary(summary, expected)


class AuthenticatedSearchRowsTests(unittest.TestCase):
    def fixture(self):
        summary, expected = CandidateFinancialValidationTests().fixture()
        directory = Path.cwd() / ".test_tmp_fixed_capital" / "resume_case_fixture"
        manifest = {
            "scenario": {"credit_limit": 100000., "initial_upper_bound": 3},
            "expected": expected,
        }
        old = {
            **candidate(2, 999999999.),
            "candidate_dir": str(directory / "candidates" / "F0002"),
            "discounted_profit": 999999999., "n_stages": 12, "phase": "coarse",
        }
        saved = {"evaluated_candidates": [old]}
        return directory, manifest, saved, summary

    def test_rank_scores_are_rebuilt_from_authenticated_summary_not_old_flat_values(self):
        directory, manifest, saved, summary = self.fixture()
        unchanged = copy.deepcopy(saved)
        with patch.object(experiment, "read_json", return_value=summary), patch(
            "fixed_capital_worker.load_committed_prefix", return_value=summary["stage_metrics"]
        ) as prefix:
            rows = experiment.authenticated_search_rows(directory, manifest, saved)
        self.assertEqual(saved, unchanged)
        self.assertEqual(rows[0]["three_year_profit"], summary["three_year_profit"])
        self.assertEqual(rows[0]["discounted_profit"], summary["discounted_profit"])
        self.assertEqual(rows[0]["n_stages"], 12)
        self.assertIs(rows[0]["feasible"], True)
        prefix.assert_called_once_with(directory / "candidates" / "F0002", manifest["expected"], 2, 100000.)

    def test_previously_completed_summary_cannot_be_missing_or_changed_to_partial(self):
        for alteration in ("missing", "partial"):
            with self.subTest(alteration=alteration):
                directory, manifest, saved, summary = self.fixture()
                if alteration == "missing":
                    summary = None
                else:
                    summary["status_tag"] = "unresolved"
                    summary["feasible"] = None
                with patch.object(experiment, "read_json", return_value=summary), patch(
                    "fixed_capital_worker.load_committed_prefix",
                    return_value=[] if summary is None else summary["stage_metrics"],
                ), self.assertRaises(ValueError):
                    experiment.authenticated_search_rows(directory, manifest, saved)

    def test_duplicate_fleets_and_fleets_outside_financial_bound_are_rejected(self):
        for alteration in ("duplicate", "zero", "overbound"):
            with self.subTest(alteration=alteration):
                directory, manifest, saved, summary = self.fixture()
                if alteration == "duplicate":
                    saved["evaluated_candidates"].append(copy.deepcopy(saved["evaluated_candidates"][0]))
                else:
                    saved["evaluated_candidates"][0]["fixed_fleet"] = 0 if alteration == "zero" else 4
                with patch.object(experiment, "read_json", return_value=summary), patch(
                    "fixed_capital_worker.load_committed_prefix", return_value=summary["stage_metrics"]
                ), self.assertRaises(ValueError):
                    experiment.authenticated_search_rows(directory, manifest, saved)

    def test_candidate_cannot_point_into_another_scenario_directory(self):
        directory, manifest, saved, summary = self.fixture()
        saved["evaluated_candidates"][0]["candidate_dir"] = str(directory.parent / "another_credit" / "F0002")
        with self.assertRaises(ValueError):
            experiment.authenticated_search_rows(directory, manifest, saved)

    def test_changed_provenance_and_quarter_commits_are_rejected(self):
        for alteration in ("provenance", "quarter"):
            with self.subTest(alteration=alteration):
                directory, manifest, saved, summary = self.fixture()
                prefix_rows = copy.deepcopy(summary["stage_metrics"])
                if alteration == "provenance":
                    summary["provenance"]["p_o"] = 12.
                else:
                    prefix_rows[4]["current_profit"] += 1.
                with patch.object(experiment, "read_json", return_value=summary), patch(
                    "fixed_capital_worker.load_committed_prefix", return_value=prefix_rows
                ), self.assertRaises(ValueError):
                    experiment.authenticated_search_rows(directory, manifest, saved)

    def test_capsule_integrity_error_propagates_instead_of_using_flat_cache(self):
        directory, manifest, saved, summary = self.fixture()
        with patch.object(experiment, "read_json", return_value=summary), patch(
            "fixed_capital_worker.load_committed_prefix", side_effect=ValueError("capsule fingerprint mismatch")
        ), self.assertRaises(ValueError):
            experiment.authenticated_search_rows(directory, manifest, saved)

    def test_unresolved_candidate_keeps_no_rankable_profit(self):
        directory, manifest, saved, summary = self.fixture()
        saved["evaluated_candidates"][0].update(status_tag="unresolved", feasible=None)
        summary.update(status_tag="unresolved", feasible=None)
        with patch.object(experiment, "read_json", return_value=summary), patch(
            "fixed_capital_worker.load_committed_prefix", return_value=summary["stage_metrics"]
        ):
            rows = experiment.authenticated_search_rows(directory, manifest, saved)
        self.assertEqual(rows[0]["status_tag"], "unresolved")
        self.assertIsNone(rows[0]["three_year_profit"])
        self.assertIsNone(rows[0]["discounted_profit"])
        self.assertIsNone(experiment.select_best(rows))

    def test_error_with_partial_running_summary_cannot_become_successful_search(self):
        directory, manifest, saved, summary = self.fixture()
        saved["evaluated_candidates"][0].update(status_tag="error", feasible=False)
        summary.update(status_tag="running", feasible=None, three_year_profit=None, discounted_profit=None)
        summary["stage_metrics"] = summary["stage_metrics"][:1]
        with patch.object(experiment, "read_json", return_value=summary), patch(
            "fixed_capital_worker.load_committed_prefix", return_value=summary["stage_metrics"]
        ):
            rows = experiment.authenticated_search_rows(directory, manifest, saved)
        # It may be queued for continuation (omitted), or remain explicitly unresolved.
        for row in rows:
            self.assertIn(row["status_tag"], ("error", "unresolved"))
            self.assertIsNone(row["three_year_profit"])
            self.assertIsNone(row["discounted_profit"])
        self.assertIsNone(experiment.select_best(rows))


if __name__ == "__main__":
    unittest.main()
