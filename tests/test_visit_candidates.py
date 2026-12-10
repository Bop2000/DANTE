"""Deterministic checks for the most-visited part of an acquisition batch."""
import unittest
from unittest.mock import Mock

import numpy as np

from dante.tree_exploration import (
    InsufficientVisitCandidatesError,
    OptTask,
    TreeExploration,
)


class TestVisitCandidates(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((1, 2))
        self.root = OptTask((0.0, 0.0), 0.0, False)
        self.other = OptTask((1.0, 1.0), 1.0, False)
        self.tree = TreeExploration(rollout_round=2, model=Mock())
        self.tree.children[self.root] = set()
        self.tree.N[self.root] = 100

    def test_no_eligible_nodes(self):
        with self.assertRaisesRegex(InsufficientVisitCandidatesError, "requested 2.*but 0 of 1"):
            self.tree.most_visit_node(self.x, 2)

    def test_too_few_nodes(self):
        self.tree.children[self.other] = set()
        self.tree.N[self.other] = 3
        with self.assertRaisesRegex(InsufficientVisitCandidatesError, "requested 2.*but 1 of 2"):
            self.tree.most_visit_node(self.x, 2)

    def test_sufficient_nodes_keep_partition_order(self):
        points = np.array([[1, 1], [2, 2], [3, 3]])
        visits = [5, 2, 7]
        for point, count in zip(points, visits):
            node = OptTask(tuple(point), 1.0, False)
            self.tree.children[node] = set()
            self.tree.N[node] = count
        for k in (1, 2, 3):
            expected = points[np.argpartition(visits, -k)[-k:]]
            np.testing.assert_array_equal(self.tree.most_visit_node(self.x, k), expected)

    def test_rollout_reports_movement_even_when_no_new_node_was_expanded(self):
        self.tree.do_rollout = Mock()
        for final, count in ((self.root, 0), (self.other, 1)):
            self.tree.choose = Mock(side_effect=[(self.root, []), (final, [])])
            with self.assertRaises(InsufficientVisitCandidatesError) as error:
                self.tree.single_rollout(self.x, self.root, [18, 2, 0])
            message = str(error.exception)
            self.assertIn(f"{count}/2 steps", message)
            self.assertIn("surrogate hyperparameters", message)
            self.assertIn("Report retries separately", message)
            self.tree.model.predict.assert_not_called()
