import unittest
from training.trajectory_diagnostics import repetition_runs

class TrajectoryDiagnosticTests(unittest.TestCase):
    def rows(self, deltas, gaps=None):
        return [[d+127,g,24,8] for d,g in zip(deltas,gaps or [0]*len(deltas))]
    def test_no_prefix_transition_is_counted(self):
        self.assertEqual(repetition_runs(self.rows([0]))['same_pitch'],1)
        self.assertEqual(repetition_runs([])['same_pitch'],0)
    def test_rest_breaks_same_pitch_attacks(self):
        self.assertEqual(repetition_runs(self.rows([0]*8,[0,0,0,1,0,0,0,0]))['same_pitch'],5)
    def test_alternation_requires_two_distinct_pitches_and_touching_events(self):
        self.assertEqual(repetition_runs(self.rows([0,2,-2,2,-2,2]))['alternating_pitch'],6)
        self.assertEqual(repetition_runs(self.rows([0,2,2,2,2]))['alternating_pitch'],2)
        self.assertEqual(repetition_runs(self.rows([0]*8))['alternating_pitch'],1)
        self.assertEqual(repetition_runs(self.rows([0,2,-2,2,-2,2],[0,0,0,1,0,0]))['alternating_pitch'],3)
    def test_held_duration_does_not_create_attacks_or_modify_input(self):
        rows=[[127,0,768,8]];before=[r[:] for r in rows]
        self.assertEqual(repetition_runs(rows)['same_pitch'],1)
        self.assertEqual(rows,before)
