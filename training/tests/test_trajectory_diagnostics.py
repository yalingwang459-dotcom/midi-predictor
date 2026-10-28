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

class AcrossRestPatternTests(unittest.TestCase):
    def test_staccato_same_notes_remain_visible_without_claiming_touching(self):
        from training.trajectory_diagnostics import trajectory_pattern_summary
        labels=[[127,2,4,8] for _ in range(24)];before=[r[:] for r in labels]
        r=trajectory_pattern_summary(labels)
        self.assertEqual(r['touching']['same_pitch'],1)
        self.assertEqual(r['attack_order']['same_pitch'],24)
        self.assertEqual(r['identical_interval_gap_duration_transition_run'],23)
        self.assertEqual(r['maximum_gap_ticks'],2)
        self.assertEqual(labels,before)
    def test_alternation_with_rests_and_long_gap_metadata(self):
        from training.trajectory_diagnostics import trajectory_pattern_summary
        labels=[[127,0,12,8]]+[[127+(2 if i%2 else -2),3,12,8] for i in range(1,8)]
        r=trajectory_pattern_summary(labels)
        self.assertEqual(r['attack_order']['alternating_pitch'],8)
        self.assertEqual(r['touching']['alternating_pitch'],1)
        labels[4][1]=200;r=trajectory_pattern_summary(labels)
        self.assertEqual(r['maximum_gap_ticks'],200)
        self.assertEqual(r['attack_order']['alternating_pitch'],8)
    def test_held_note_and_empty_are_not_multiple_attacks(self):
        from training.trajectory_diagnostics import trajectory_pattern_summary
        self.assertEqual(trajectory_pattern_summary([[127,0,768,8]])['attack_order']['same_pitch'],1)
        self.assertEqual(trajectory_pattern_summary([])['attack_order']['same_pitch'],0)
        self.assertEqual(trajectory_pattern_summary([])['identical_interval_gap_duration_transition_run'],0)
