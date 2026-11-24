import unittest,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
a=runpy.run_path(str(ROOT/'scripts/prepare-studio-clarinet-v249.py'))
b=runpy.run_path(str(ROOT/'scripts/complete-studio-clarinet-v250.py'))
def notes(p):return [dict(pitch=q,start_beat=i*.5,duration_beats=.5,velocity=80) for i,q in enumerate(p)]
class SoloCoverageTest(unittest.TestCase):
 def test_four_equal_then_exit_is_real_successor(self):
  r=a['coverage'](notes([60]*4+[62]));self.assertEqual((r['repeat_exit'],r['repeat_continue']),(1,0));self.assertEqual(r['maximum_identical_pitch_run'],4)
 def test_longer_repeat_retains_legitimate_continuations(self):
  ns=notes([60]*6+[62]);r=a['coverage'](ns);self.assertEqual((r['repeat_exit'],r['repeat_continue']),(1,2));self.assertEqual(b['repeat_counts'](ns)['4'],dict(exit=1,continue_=2))
 def test_terminal_repeat_has_no_invented_next_note(self):
  r=a['coverage'](notes([60]*4));self.assertEqual((r['repeat_exit'],r['repeat_continue']),(0,0))
 def test_pieces_are_not_joined_to_create_repeated_contexts(self):
  counts=[a['coverage'](notes(p)) for p in ([60,60,60],[60,62])];self.assertEqual(sum(x['repeat_exit']+x['repeat_continue'] for x in counts),0)
 def test_short_repeat_is_not_relabelled_as_four(self):
  ns=notes([60,60,62]);r=b['repeat_counts'](ns);self.assertEqual(r['2']['exit'],1);self.assertEqual(r['4']['exit'],0)
if __name__=='__main__':unittest.main()
