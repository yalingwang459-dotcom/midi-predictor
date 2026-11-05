import unittest,tempfile,subprocess,importlib.util
from pathlib import Path
from fractions import Fraction
from training.notation_events import parse_export,source_sections,engraver_source

def row(kind,main,grace='0',pitch=72,duration='1',mark='',bar=1,phase='0'):
 return '\t'.join(map(str,[0,kind,main,grace,bar,phase,grace,pitch,duration,3,4,mark]))
class NotationEventsTest(unittest.TestCase):
 def test_rational_clock_and_grace_role_are_not_midi_offsets(self):
  e=parse_export(row('note','0','-1/4',74,'1/4')+'\n'+row('note','7/3','0',76,'1/3'))[0];self.assertTrue(e[0]['is_grace']);self.assertEqual(Fraction(e[0]['grace_offset_quarters']),Fraction(-1,4));self.assertEqual(Fraction(e[1]['onset_quarters']),Fraction(7,3));self.assertEqual(Fraction(e[1]['duration_quarters']),Fraction(1,3))
 def test_grace_before_section_start_is_grouped_with_that_section(self):
  text='\n'.join([row('note','0',duration='3'),row('bar','3',pitch=-1,duration='0',mark=':|:'),row('note','3','-1/4',74,'1/4'),row('note','3',pitch=76,duration='3'),row('bar','6',pitch=-1,duration='0',mark=':|')]);s=source_sections(parse_export(text)[0]);self.assertEqual([x['grace_notes'] for x in s],[0,1]);self.assertEqual([x['duration_quarters'] for x in s],['3','3'])
 def test_crossing_main_note_is_rejected_without_trimming(self):
  events=parse_export(row('note','0',duration='4')+'\n'+row('bar','3',pitch=-1,duration='0',mark=':|'))[0]
  with self.assertRaises(ValueError):source_sections(events)
 def test_no_silent_loss_after_final_boundary(self):
  events=parse_export('\n'.join([row('note','0',duration='3'),row('bar','3',pitch=-1,duration='0',mark=':|'),row('note','3')]))[0]
  with self.assertRaises(ValueError):source_sections(events)
 def test_malformed_and_unknown_events_rejected(self):
  with self.assertRaises(ValueError):parse_export('0\tnote')
  with self.assertRaises(ValueError):parse_export(row('invented','0'))
 @unittest.skipUnless(importlib.util.find_spec('lilypond'),'Optional score compiler not installed')
 def test_official_parser_exports_grace_tie_rest_and_tuplet(self):
  import lilypond
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);events=p/'events.tsv';source='\\version "2.24.3"\n'+engraver_source(events)+'\n'+r'\score { \new Staff { \time 3/4 \appoggiatura d\'\'16 c\'\'4~ c\'\'8 r8 \times 2/3 { d\'\'8 e\'\'8 f\'\'8 } \bar ":|" } \layout {} }'
   source=source.replace("\\'","'");(p/'fixture.ly').write_text(source)
   result=subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str(p/'fixture'),str(p/'fixture.ly')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
   self.assertEqual(result.returncode,0,result.stdout);parsed=parse_export(events.read_text())[0];notes=[e for e in parsed if e['kind']=='note'];self.assertEqual(notes[0]['grace_offset_quarters'],'-1/4');self.assertEqual([e['pitch_midi'] for e in notes],[74,72,72,74,76,77]);self.assertEqual([e['duration_quarters'] for e in notes[-3:]],['1/3']*3);self.assertEqual(sum(e['kind']=='tie' for e in parsed),1);self.assertEqual(sum(e['kind']=='rest' for e in parsed),1);self.assertEqual(source_sections(parsed)[0]['end_quarters'],'3')
if __name__=='__main__':unittest.main()
