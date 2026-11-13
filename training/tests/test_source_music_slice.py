import subprocess,tempfile,unittest
from pathlib import Path
from training.source_music_slice import scheme_slicer,sliced_voice_expression
try:import lilypond
except ImportError:lilypond=None
class SourceSliceTests(unittest.TestCase):
 def test_input_validation(self):
  for variable,spans in [('bad/name',[dict(source_start='0',source_end='1')]),('part',[dict(source_start='1',source_end='0')])]:
   with self.assertRaises(ValueError):sliced_voice_expression(variable,spans)
 @unittest.skipIf(lilypond is None,'Compiler unavailable')
 def test_preserves_chords_rests_and_ties(self):
  from training.pitched_event_groups import read_pitched_event_groups
  source='\\version "2.24.3"\n'+scheme_slicer()+"\npart = { <c' e'>4 r4 d'4~ d'4 }\n"
  expression=sliced_voice_expression('part',[dict(source_start='2',source_end='4'),dict(source_start='0',source_end='2')]);source+='\\score { \\new Staff '+expression+' \\midi {} }'
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'s.ly').write_text(source);r=subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str(p/'s'),str(p/'s.ly')],capture_output=True);self.assertEqual(r.returncode,0,r.stderr.decode());m=read_pitched_event_groups(p/'s.midi');self.assertEqual([(n['pitch'],n['onset_tick']/m['ticks_per_quarter'],n['duration_tick']/m['ticks_per_quarter']) for n in m['notes']],[(62,0,2),(60,2,1),(64,2,1)])
 @unittest.skipIf(lilypond is None,'Compiler unavailable')
 def test_refuses_boundary_inside_note(self):
  text='\\version "2.24.3"\n'+scheme_slicer()+"\npart = { c'1 }\n\\score { \\new Staff "+sliced_voice_expression('part',[dict(source_start='1',source_end='3')])+' \\midi {} }'
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'s.ly').write_text(text);r=subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str(p/'s'),str(p/'s.ly')],capture_output=True);self.assertNotEqual(r.returncode,0);self.assertIn('Unsupported source boundary',r.stderr.decode())
