import importlib.util,subprocess,tempfile,unittest
from pathlib import Path
from training.notation_events import engraver_source,parse_export,source_sections
from training.grace_notation import encode_written_events,next_attack_rows
class SilenceEvents(unittest.TestCase):
 @unittest.skipUnless(importlib.util.find_spec('lilypond'),'Optional compiler')
 def test_exact_skip_multirest_and_no_midi_change(self):
  import lilypond,mido
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);music=r'\score { \new Staff { \time 4/4 c\'4 s4 r2 R1*2 d\'1 \bar ":|" } \layout {} \midi {} }'.replace("\\'","'")
   for name in ['baseline','extended']:
    observer=engraver_source(p/'events.tsv',include_silence=True) if name=='extended' else ''
    (p/(name+'.ly')).write_text('\\version "2.24.3"\n'+observer+'\n'+music)
    r=subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str(p/name),str(p/(name+'.ly'))],capture_output=True,text=True);self.assertEqual(r.returncode,0,r.stderr)
   before=mido.MidiFile(p/'baseline.midi');after=mido.MidiFile(p/'extended.midi');self.assertEqual([[m.dict() for m in t] for t in before.tracks],[[m.dict() for m in t] for t in after.tracks])
   ev=parse_export((p/'events.tsv').read_text())[0];timing=[e for e in ev if e['kind'] in ('skip','multirest')]
   self.assertEqual([(e['kind'],e['onset_quarters'],e['duration_quarters']) for e in timing],[('skip','1','1'),('multirest','4','8')])
   self.assertEqual(source_sections(ev)[0]['end_quarters'],'16')
   rows,tokens,_=next_attack_rows(ev,'w','l',include_silence=True)
   self.assertEqual([t['role'] for t in tokens],['note','skip','rest','multirest','note'])
   self.assertEqual(len(rows),1);self.assertEqual(len(rows[0]['observed']),1)
   self.assertEqual([t['role'] for t in rows[0]['target_intervening_timing']],['skip','rest','multirest'])
   with self.assertRaises(ValueError):encode_written_events(ev)
 def test_overlay_skip_not_misread_as_sequential_rest(self):
  base=dict(is_grace=False,onset_quarters='0',grace_offset_quarters='0',duration_quarters='1')
  events=[dict(base,kind='note',pitch_midi=60),dict(base,kind='skip',pitch_midi=None,duration_quarters='1/4')]
  with self.assertRaises(ValueError):encode_written_events(events,include_silence=True)
 def test_nonpositive_spacing_duration_rejected(self):
  with self.assertRaises(ValueError):parse_export('0\tskip\t0\t0\t1\t0\t0\t-1\t0\t4\t4\t')
 def test_default_exporter_unchanged(self):
  self.assertNotIn('skip-event',engraver_source('/tmp/a'))
  self.assertIn('skip-event',engraver_source('/tmp/a',include_silence=True))
if __name__=='__main__':unittest.main()
