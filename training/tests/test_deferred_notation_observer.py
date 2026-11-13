import importlib.util,re,subprocess,tempfile,unittest
from pathlib import Path
from training.deferred_notation_observer import deferred_observer_source
try:import lilypond
except ImportError:lilypond=None
@unittest.skipIf(lilypond is None,'Optional compiler absent')
class DeferredObserverTests(unittest.TestCase):
 def test_same_time_pickup_meter_and_notes_unchanged(self):
  root=Path(__file__).resolve().parents[2];s=importlib.util.spec_from_file_location('witness_helper_test150',root/'scripts/prepare-fresh-evaluation-v112.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
  text='\\version "2.24.3"\n\\score { \\new Staff << \\new Voice="notes" { c\'16 d\'4 e\'4 f\'4 g\'4 } \\new Voice="clock" { \\time 2/2 \\partial 16 s16 s1 } >> \\layout {} \\midi {} }'
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp);m.compile_source(text,p/'base.ly',p/'base',p);m.compile_source(text,p/'old.ly',p/'old',p,p/'old.tsv');end=re.search(r'\\version\s+"[^"]+"',text).end();wrapped=text[:end]+'\n'+deferred_observer_source(p/'new.tsv')+text[end:];m.compile_source(wrapped,p/'new.ly',p/'new',p);self.assertTrue(m.equal_midi(p/'base.midi',p/'new.midi'));old,_,_=m.export(p/'old.tsv');new,_,_=m.export(p/'new.tsv');a=[e for v in old.values() for e in v if e['kind']=='note'];b=[e for v in new.values() for e in v if e['kind']=='note'];self.assertEqual([(e['onset_quarters'],e['pitch_midi'],e['duration_quarters']) for e in a],[(e['onset_quarters'],e['pitch_midi'],e['duration_quarters']) for e in b]);self.assertEqual(a[0]['meter'],[4,4]);self.assertEqual(b[0]['meter'],[2,2]);self.assertEqual(b[0]['bar_position_quarters'],'-1/4')
 def test_grace_onsets_remain_current_timestep(self):
  root=Path(__file__).resolve().parents[2];s=importlib.util.spec_from_file_location('grace_helper_test150',root/'scripts/prepare-fresh-evaluation-v112.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);text='\\version "2.24.3"\n\\score { \\new Staff { \\time 4/4 c\'4 \\grace { d\'16 e\'16 } f\'4 g\'2 } \\layout {} \\midi {} }'
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp);m.compile_source(text,p/'old.ly',p/'old',p,p/'old.tsv');end=re.search(r'\\version\s+"[^"]+"',text).end();m.compile_source(text[:end]+'\n'+deferred_observer_source(p/'new.tsv')+text[end:],p/'new.ly',p/'new',p);a,_,_=m.export(p/'old.tsv');b,_,_=m.export(p/'new.tsv');self.assertTrue(m.equal_midi(p/'old.midi',p/'new.midi'));sig=lambda streams:[(e['kind'],e['onset_quarters'],e['grace_offset_quarters'],e['pitch_midi'],e['duration_quarters']) for v in streams.values() for e in v];self.assertEqual(sig(a),sig(b))
