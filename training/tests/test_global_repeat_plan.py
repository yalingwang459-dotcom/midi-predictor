import unittest
from training.global_repeat_plan import global_repeat_plan
class GlobalRepeatTests(unittest.TestCase):
 def test_two_sections(self):
  p=global_repeat_plan('g = { \\time 2/2 \\repeat "volta" 2 { \\partial 16 s16 s1*11 s16*15 } \\repeat volta 2 { s1*12 } }','g')
  self.assertEqual((p['source_length'],p['performed_length']),('96','192'))
 def test_alternatives(self):
  p=global_repeat_plan('g = { \\repeat volta 2 { s4 } \\alternative { { s8 } { s2 } } }','g')
  self.assertEqual([(s['source_start'],s['source_end']) for s in p['spans']],[('0','1'),('1','3/2'),('0','1'),('3/2','7/2')]);self.assertEqual(p['performed_length'],'9/2')
 def test_unknown_music_rejected(self):
  for body in ['c4','\\repeat volta 3 { s4 }','\\fine','\\repeat volta 2 { s4 } \\alternative { { s4 } }']:
   with self.assertRaises(ValueError):global_repeat_plan('g = { '+body+' }','g')
 def test_comments_and_fraction(self):
  p=global_repeat_plan('g = { % c4\n s8.*3/2 }','g');self.assertEqual(p['source_length'],'9/8')
