import unittest,subprocess,tempfile
from pathlib import Path
from training.source_repeat_execution import unfold_scores
try:
 import lilypond
except ImportError:lilypond=None
class RepeatExecutionTests(unittest.TestCase):
 def test_score_music_is_not_rewritten(self):
  text='% \\score { fake }\n\\score { \\new Staff { c4 } \\midi {} }\n\\score { << { d4 } >> \\layout {} }';out,n=unfold_scores(text);self.assertEqual(n,2);self.assertEqual(out.replace(' \\unfoldRepeats ',''),text)
 def test_unsupported_score_prefix_is_not_guessed(self):
  for text in ['', '\\score { \\header { title="x" } c4 }']:
   with self.assertRaises(ValueError):unfold_scores(text)
 @unittest.skipIf(lilypond is None,'Optional score compiler absent')
 def test_compiler_selects_first_and_second_endings(self):
  from training.score_reference import read_monophonic_midi
  text='\\version "2.24.3"\n\\score { \\new Staff { \\repeat volta 2 { c\'4 } \\alternative { { d\'4 } { e\'4 } } } \\midi {} }';expanded,n=unfold_scores(text)
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp);(p/'test.ly').write_text(expanded);r=subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str(p/'out'),str(p/'test.ly')],capture_output=True);self.assertEqual(r.returncode,0,r.stderr.decode());notes=read_monophonic_midi(p/'out.midi')['notes'];self.assertEqual([x['pitch'] for x in notes],[60,62,60,64])
