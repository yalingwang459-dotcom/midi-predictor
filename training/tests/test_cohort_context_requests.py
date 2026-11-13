import unittest
from collections import Counter
from training.cohort_context_requests import balanced_cohort_requests
from training.genuine_context_suffix import half_short_requests
class CohortContextRequestTests(unittest.TestCase):
 def test_every_cohort_has_half_full_and_half_short(self):
  base=half_short_requests(([1,2,4,8,16,32]*11)[:64]);before=list(base);out=balanced_cohort_requests(base)
  self.assertEqual(base,before);self.assertEqual(Counter(base),Counter(out));self.assertEqual([i for i in range(128) if base[i]!=out[i]],list(range(72,88)))
  for a,b in [(0,32),(32,64),(64,80),(80,96),(96,112),(112,128)]:self.assertEqual(out[a:b].count(64),(b-a)//2)
 def test_all_other_requests_preserved(self):
  base=half_short_requests([4]*64);out=balanced_cohort_requests(base)
  self.assertEqual(out[:72],base[:72]);self.assertEqual(out[88:],base[88:]);self.assertEqual(out[72:80],[4]*8);self.assertEqual(out[80:88],[64]*8)
 def test_wrong_layout_and_second_application_rejected(self):
  for base in [[64]*128,[4]*128,[64]*127]:
   with self.assertRaises(ValueError):balanced_cohort_requests(base)
  base=half_short_requests([4]*64)
  with self.assertRaises(ValueError):balanced_cohort_requests(balanced_cohort_requests(base))
 def test_cropping_preserves_source_targets_and_current_clock(self):
  import torch
  from training.adjacent_written_attack import adjacent_features
  from training.observed_meter import vector
  from training.genuine_context_suffix import suffix_batch
  rows=[];views=[]
  for i in range(128):
   tokens=[dict(role='note',pitch=60+i%12+j%3,written_duration_quarters='1/2') for j in range(64)];rows.append(dict(observed=tokens,target=dict(role='note',pitch=tokens[-1]['pitch']+2,written_duration_quarters='1/2'),target_intervening_timing=[]));views.append([a+vector((4,4),str(j/2))+[t['pitch']/127] for j,(a,t) in enumerate(zip(adjacent_features(tokens),tokens))])
  base=half_short_requests([4]*64);new=balanced_cohort_requests(base);dv={'UNKNOWN':0,'1/2':1};wv={'UNKNOWN':0,'0':1};a,n,y,anchor=suffix_batch(rows,list(range(128)),views,base,dv,wv);b,m,z,other=suffix_batch(rows,list(range(128)),views,new,dv,wv);self.assertTrue(torch.equal(y,z));self.assertTrue(torch.equal(anchor,other));self.assertEqual(int(m[72]),4);self.assertEqual(int(m[80]),64);self.assertEqual(float(b[72,0,0]),255);torch.testing.assert_close(a[72,n[72]-1,3:8],b[72,m[72]-1,3:8],rtol=0,atol=0)
 def test_standalone_import_from_other_working_directory(self):
  import subprocess,sys,tempfile
  from pathlib import Path
  script=Path(__file__).resolve().parents[2]/'scripts/train-cohort-context-v160.py'
  with tempfile.TemporaryDirectory() as directory:
   result=subprocess.run([sys.executable,'-c',f'import runpy; runpy.run_path({str(script)!r})'],cwd=directory,capture_output=True,text=True)
  self.assertEqual(result.returncode,0,result.stderr)
