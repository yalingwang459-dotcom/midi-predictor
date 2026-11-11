import copy
import unittest
from training.observed_pitch_intervention import scaffold_features

class ObservedPitchInterventionTests(unittest.TestCase):
    def setUp(self):
        self.row={'source_previous_event_index':4,'observed':[
            dict(role='note',pitch=60,written_duration_quarters='1'),
            dict(role='rest',pitch=None,written_duration_quarters='1/2'),
            dict(role='note',pitch=62,written_duration_quarters='1/2')]}
        self.clock=[[0,1,0.25,0.25,1.6],[1,0,0.25,0.25,1.6],[0,-1,0.25,0.25,1.6]]
    def test_replaces_only_past_and_recomputes_interval_across_rest(self):
        before=copy.deepcopy(self.row);features,anchor=scaffold_features(self.row,self.clock,{2:65,4:64})
        self.assertEqual(anchor,64);self.assertEqual(features[-1][0],126)
        self.assertEqual(features[1][0],255)
        self.assertEqual([f[3:8] for f in features],self.clock)
        self.assertEqual(self.row,before)
    def test_rejects_future_silence_and_invalid_pitches(self):
        for mapping in [{5:60},{3:60},{4:128},{4:60.5}]:
            with self.assertRaises(ValueError):scaffold_features(self.row,self.clock,mapping)
    def test_empty_intervention_preserves_observed_anchor_and_register(self):
        features,anchor=scaffold_features(self.row,self.clock,{})
        self.assertEqual(anchor,62);self.assertEqual(features[-1][0],129)
        self.assertEqual(features[-1][-1],62/127.)
        self.assertEqual(features[1][-1],0.)
