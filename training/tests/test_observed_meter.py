import unittest,torch,importlib.util,subprocess,tempfile
from pathlib import Path
from training.notation_events import engraver_source,parse_export
from training.grace_notation import encode_written_events
from training.observed_meter import timing_trace,advance,vector
from training.meter_written_attack import MeterWrittenModel

def token(role='note',d='1'):return dict(role=role,pitch=60 if role in ('note','grace') else None,written_duration_quarters=d)
def trace(phase,offset='0',meter=None):return dict(meter=meter or [4,4],bar_position_quarters=str(phase),grace_offset_quarters=str(offset))
class ObservedMeter(unittest.TestCase):
 def test_grace_offsets_do_not_affect_meter_input(self):
  tokens=[token(),token('grace','1/8'),token()];a=[trace(0),trace(1,'-1/8'),trace(1)];b=[trace(0),trace(1,'-9/8'),trace(1)];self.assertEqual(timing_trace(tokens,a),timing_trace(tokens,b))
 def test_future_phase_change_cannot_change_prefix(self):
  tokens=[token(),token(),token()];a=[trace(0),trace(1),trace(2)];b=[trace(0),trace(1),trace(3)]
  self.assertEqual(timing_trace(tokens,a)[0][:2],timing_trace(tokens,b)[0][:2])
 def test_pickup_and_observed_partial_reset(self):
  tokens=[token(d='1/2'),token(),token()];events=[trace('-1/2',meter=[6,8]),trace(0,meter=[6,8]),trace(0,meter=[6,8])];vectors,states,resets=timing_trace(tokens,events)
  self.assertEqual(states[0]['phase_quarters'],'5/2');self.assertEqual(len(resets),1)
 def test_grace_skip_and_multirest_advance(self):
  self.assertEqual(advance([4,4],1,token('grace','1/2')),1)
  self.assertEqual(advance([4,4],1,token('skip','1/2')),1.5)
  self.assertEqual(advance([4,4],1,token('multirest','8')),1)
 def test_padding_not_used(self):
  torch.manual_seed(1);m=MeterWrittenModel(3,3).eval();x=torch.zeros(1,3,8);x[:,:,1]=5;x[0,0,:3]=torch.tensor([127.,0.,1.]);before=m(x,torch.tensor([1]));x[0,2,3:]=1e6;after=m(x,torch.tensor([1]));self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,after)))
 @unittest.skipUnless(importlib.util.find_spec('lilypond'),'Optional compiler')
 def test_real_future_grace_length_changes_offset_not_observed_beat(self):
  import lilypond
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);results=[]
   for i,duration in enumerate(['16','8']):
    path=root/str(i);path.mkdir();music="\\score { \\new Staff { \\time 4/4 c'4 \\grace { d'16 e'"+duration+" } f'4 g'2 } \\layout {} }"
    source='\\version "2.24.3"\n'+engraver_source(path/'events.tsv')+'\n'+music;(path/'fixture.ly').write_text(source)
    result=subprocess.run([str(lilypond.executable()),'-dno-print-pages','-o',str(path/'fixture'),str(path/'fixture.ly')],capture_output=True,text=True);self.assertEqual(result.returncode,0,result.stderr)
    events=parse_export((path/'events.tsv').read_text())[0];tokens,trace=encode_written_events(events);results.append((tokens,trace,timing_trace(tokens,trace)[0]))
   self.assertNotEqual(results[0][1][1]['grace_offset_quarters'],results[1][1][1]['grace_offset_quarters'])
   self.assertEqual(results[0][2][:2],results[1][2][:2])
if __name__=='__main__':unittest.main()
