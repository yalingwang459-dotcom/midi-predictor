import unittest
from collections import defaultdict
import torch
from training.cross_style_data import make_rows
from training.interval_note_model import unpack
from training.temporal_note_model import dataset
from training.native_note_records import recover_history,batch
class NativeHistoryRecordsTest(unittest.TestCase):
 def fixture(self):
  source=[dict(pitch=60+i%7,start_beat=i,duration_beats=1,velocity=80) for i in range(70)];rows,_=make_rows(source,lambda t:[14,int(t*24)%96],[],'fixture',maximum=None);pred=defaultdict(set);timing={}
  for r in rows:
   ns,_=unpack(r);keys=[(round(t,8),n[2]) for t,n in zip(r['source_context_onsets'],ns)]
   for k,p in zip(keys,r['observed_timing']):timing[k]=p
   for a,b in zip(keys,keys[1:]):pred[b].add(a)
  lookup={(float(n['start_beat']),n['pitch']):n for n in source}
  return rows[-1],lookup,pred,timing
 def test_extends_beyond_pos_span_without_changing_target(self):
  row,lookup,pred,timing=self.fixture();native=recover_history(row,lookup,pred,timing);oldx,oldy,*_=dataset([row],64);x,y=batch([native]);self.assertEqual(native['context_notes'],64);self.assertLess(row['context_notes'],32);self.assertTrue(torch.equal(y,oldy));self.assertGreater(native['note_target'][0],768)
  n=row['context_notes'];self.assertTrue(torch.equal(x[0,64-n+1:64],oldx[0,1:n]));self.assertNotIn('tokens',native)
 def test_ambiguous_or_unknown_phase_stops_extension(self):
  row,lookup,pred,timing=self.fixture();ns,_=unpack(row);key=(round(row['source_context_onsets'][0],8),ns[0][2]);pred[key].add((-100.,60));native=recover_history(row,lookup,pred,timing);self.assertEqual(native['context_notes'],row['context_notes']);self.assertTrue(torch.equal(batch([native])[0],dataset([row],64)[0]))
  row,lookup,pred,timing=self.fixture();timing[key]=None;native=recover_history(row,lookup,pred,timing);self.assertEqual(native['context_notes'],row['context_notes'])
