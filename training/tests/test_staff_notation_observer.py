import subprocess,tempfile,unittest
from pathlib import Path
from training.staff_notation_observer import staff_observer_source,read_staff_export
try:import lilypond
except ImportError:lilypond=None
class StaffObserverTests(unittest.TestCase):
 @unittest.skipIf(lilypond is None,'Compiler unavailable')
 def test_named_staff_identity_and_clock_without_midi_change(self):
  import mido
  text='\\version "2.24.3"\n\\score { \\new StaffGroup << \\new Staff = "principal" \\new Voice = "A" { \\time 2/2 \\partial 16 c\'16 d\'4 e\'4 f\'4 g\'4 } \\new Staff = "accomp" \\new Voice = "A" { \\time 2/2 \\partial 16 c\'\'\'16 c\'\'\'1 } >> \\layout {} \\midi {} }'
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);texts={'base':text,'observed':text.replace('\\score',staff_observer_source(p/'trace.tsv')+'\n\\score',1)}
   for name,source in texts.items():
    (p/(name+'.ly')).write_text(source);result=subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str(p/name),str(p/(name+'.ly'))],capture_output=True);self.assertEqual(result.returncode,0,result.stderr.decode())
   def messages(path):return [[m.dict() for m in t] for t in mido.MidiFile(path).tracks]
   self.assertEqual(messages(p/'base.midi'),messages(p/'observed.midi'));streams,ids,_=read_staff_export(p/'trace.tsv');self.assertEqual({v['voice_id'] for v in ids.values()},{'A'});self.assertEqual({v['staff_id'] for v in ids.values()},{'principal','accomp'});notes=[e for k,es in streams.items() if ids[k]['staff_id']=='principal' for e in es if e['kind']=='note'];self.assertEqual([e['pitch_midi'] for e in notes],[60,62,64,65,67]);self.assertEqual(notes[0]['meter'],[2,2]);self.assertEqual(notes[0]['bar_position_quarters'],'-1/4')
 def test_changing_source_context_identity_is_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'trace';p.write_text('0\tnote\t0\t0\t1\t0\t0\t60\t1\t4\t4\t\tA\tprincipal\n0\tnote\t1\t0\t1\t1\t0\t62\t1\t4\t4\t\tA\taccomp\n')
   with self.assertRaises(ValueError):read_staff_export(p)
