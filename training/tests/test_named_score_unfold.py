import tempfile,unittest,subprocess
from pathlib import Path
from training.named_score_unfold import unfold_named_score
try:import lilypond
except ImportError:lilypond=None
class NamedUnfoldTests(unittest.TestCase):
 def test_only_wrapper_added_without_music_edits(self):
  text='% \\score { fake }\npart = { c4 d4 }\n\\score { \\part \\midi {} }';out=unfold_named_score(text,'part');self.assertEqual(out.replace(' \\unfoldRepeats ',''),text)
 def test_ambiguous_staff_or_score_is_not_guessed(self):
  for text,name in [('\\score { \\other }','part'),('\\score { \\part }\\score { \\part }','part'),('\\score { \\particular }','part'),('\\score { \\part }','../part')]:
   with self.assertRaises(ValueError):unfold_named_score(text,name)
 @unittest.skipIf(lilypond is None,'Optional compiler absent')
 def test_named_compiler_repeat_and_alternatives(self):
  from training.score_reference import read_monophonic_midi
  text='\\version "2.24.3"\npart=\\new Staff { \\repeat volta 2 { c\'4 } \\alternative { { d\'4 } { e\'4 } } }\n\\score { \\part \\midi {} }'
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp);(p/'score.ly').write_text(unfold_named_score(text,'part'));r=subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str(p/'score'),str(p/'score.ly')],capture_output=True);self.assertEqual(r.returncode,0,r.stderr.decode());self.assertEqual([n['pitch'] for n in read_monophonic_midi(p/'score.midi')['notes']],[60,62,60,64])
