import unittest
from training.cross_style_data import make_rows

class UncappedMiningTests(unittest.TestCase):
 def test_default_cap_retained_and_uncapped_path_keeps_clean_targets(self):
  notes=[dict(pitch=60+i%4,start_beat=i/4,duration_beats=.25,velocity=80) for i in range(200)]
  timing=lambda t:[14,round(t*24)%96]
  default,_=make_rows(notes,timing,[],'train-work');full,_=make_rows(notes,timing,[],'train-work',maximum=None)
  self.assertEqual(len(default),128);self.assertEqual(len(full),199)
  self.assertEqual({r['source_target_start'] for r in full},set(i/4 for i in range(1,200)))
  self.assertTrue(all(r['source_context_onsets'][-1]<r['source_target_start'] for r in full))
