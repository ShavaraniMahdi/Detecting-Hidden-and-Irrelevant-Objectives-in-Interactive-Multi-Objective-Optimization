"""Run from the repository root with python -m unittest discover -s tests."""

import unittest

from examples.planner_choices import Plan, compare, survey


class PlannerTests(unittest.TestCase):
    def test_single_attribute_changes(self):
        self.assertEqual(survey(), {"cost": "left", "stockouts": "left", "trips": "tie"})

    def test_avoiding_two_stockouts_justifies_15_extra(self):
        self.assertEqual(compare(Plan(100, 2, 4), Plan(115, 0, 4)), "right")

    def test_exact_cost_tradeoff(self):
        self.assertEqual(compare(Plan(100, 2, 4), Plan(150, 0, 4)), "tie")

    def test_cost_matters_when_stockouts_are_equal(self):
        self.assertEqual(compare(Plan(100, 0, 5), Plan(115, 0, 4)), "left")
