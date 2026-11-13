import contextlib,hashlib,importlib.util,io,json,random,tempfile,unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('continuation_test',ROOT/'scripts/train-budget-continuation-v159.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
class BudgetContinuationTests(unittest.TestCase):
 def cohorts(self):return dict(old=list(range(97)),horn=list(range(100,201)),complete=list(range(300,371)),repeat=list(range(13)),purcell=list(range(400,417)),added=list(range(500,583)))
 def draw(self,ids,seed,n):
  rng=random.Random(seed);q=deque();out=[]
  for _ in range(512):
   while len(q)<n:order=list(ids);rng.shuffle(order);q.extend(order)
   out.append([q.popleft() for _ in range(n)])
  return out
 def test_extended_draws_and_boundary_match_independent_deques(self):
  co=self.cohorts();actual=runner.schedules(co,17);streams=[self.draw(co[name],17+o,n) for name,o,n in [('old',0,32),('horn',100000,32),('complete',200000,16),('added',500000,16),('repeat',300000,16),('purcell',400000,16)]]
  for step in [0,255,256,257,383,384,511]:self.assertEqual(actual[step]['ids'],sum((s[step] for s in streams),[]))
  self.assertEqual(actual[:256],runner.schedules(co,17,256))
 def test_inherited_cohort_context_allocation_is_explicit(self):
  r=runner.schedules(self.cohorts(),17,1)[0];self.assertEqual(len(r['ids']),128);self.assertEqual(r['requests'][64:80],[64]*16);self.assertTrue(all(v in [1,2,4,8,16,32] for v in r['requests'][80:96]));self.assertEqual(r['requests'].count(64),64)
 def test_completed_invocation_does_not_prepare_or_train(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);reports=root/'training/reports';reports.mkdir(parents=True);protocol=reports/'budget-continuation-v159-protocol.json';protocol.write_text('{}');weight=root/'weight';weight.write_bytes(b'unchanged');point=dict(weight_path='weight',weight_sha256=hashlib.sha256(weight.read_bytes()).hexdigest());data=dict(complete=True,protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),results=[dict(frame=f,seed=s,checkpoints=[point]) for f in ['wide256','octave12'] for s in [17,29]]);path=reports/'budget-continuation-v159-training.json';path.write_text(json.dumps(data));before=path.read_bytes()
   with patch.object(runner,'ROOT',root),patch.object(runner,'prepare',side_effect=AssertionError('No data preparation after completion')),contextlib.redirect_stdout(io.StringIO()):runner.main()
   self.assertEqual(path.read_bytes(),before);self.assertEqual(weight.read_bytes(),b'unchanged')
