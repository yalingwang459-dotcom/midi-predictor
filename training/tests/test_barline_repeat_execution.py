import unittest
from training.barline_repeat_execution import execute_two_section_bars
class BarlineExecutionTests(unittest.TestCase):
 def test_only_wraps_complete_literal_source_sections(self):
  s='music = \\relative c\' { c4 d \\bar ":..:" e f \\bar ":|." }';out,e=execute_two_section_bars(s,'music');self.assertIn('c4 d \\bar ":..:"',out);self.assertIn('e f \\bar ":|."',out);self.assertEqual(out.count('\\repeat volta 2'),2);self.assertEqual(e['execution'],['section1','section1','section2','section2'])
 def test_complex_or_text_returns_and_uncovered_music_are_rejected(self):
  for body in ['c4 \\bar "||" d4 \\bar ":|"','c4 \\bar ":..:" d4 \\bar ":|" e4','c4 \\bar ":..:" d4 \\bar ":|" \\mark "Da Capo."']:
   with self.assertRaises(ValueError):execute_two_section_bars('music = \\relative c\' { '+body+' }','music')
 def test_staff_container_and_grace_braces_are_preserved(self):
  s='music = \\new Staff { \\time 4/4 \\relative c\' { \\partial 8 c8 \\appoggiatura { d16 e } f4 \\bar ":|:" g4 \\bar ":|" } }';out,e=execute_two_section_bars(s,'music');self.assertIn('\\time 4/4',out);self.assertIn('\\appoggiatura { d16 e }',out)
