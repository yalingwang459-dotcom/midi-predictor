import unittest
from training.source_repeat_markers import instrument_repeats
class RepeatMarkers(unittest.TestCase):
 def test_nested_music_comments_and_quotes(self):
  text='upperVoice = \\relative c { % fake {\n \\repeat volta 2 { c4 ^"} fake" \\tuplet 3/2 { d8 e f } %{ } %{ { %} %} } }\nlowerVoice={c1}'
  out,sections=instrument_repeats(text)
  self.assertEqual(len(sections),1)
  self.assertEqual(out.count('form-write ctx 1'),2)
  self.assertTrue(out.endswith('lowerVoice={c1}'))
  self.assertEqual(out.replace('\n\\applyContext #(lambda (ctx) (form-write ctx 1 "start"))\n','').replace('\n\\applyContext #(lambda (ctx) (form-write ctx 1 "end"))\n',''),text)
 def test_reject_nested_repeat(self):
  with self.assertRaises(ValueError):instrument_repeats('upperVoice={\\repeat volta 2 {\\repeat volta 2 {c1}}}')
 def test_reject_ambiguous(self):
  with self.assertRaises(ValueError):instrument_repeats('upperVoice={c1}\nupperVoice={d1}')
 def test_two_repeats_and_coda(self):
  out,sections=instrument_repeats('upperVoice={\\repeat volta 2 {c1} \\repeat volta 2 {d1} e1}')
  self.assertEqual(len(sections),2);self.assertTrue(out.endswith(' e1}'))
if __name__=='__main__':unittest.main()
