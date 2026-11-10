import unittest
import torch
from training.future_attack_auxiliary import targets,FutureAttackModel
from training.register_written_attack import RegisterWrittenModel
class FutureTests(unittest.TestCase):
 def rows(self):
  return [dict(canonical_work='w',source_line='l',split_group='g',source_previous_event_index=i*2,source_target_event_index=(i+1)*2,observed=[dict(pitch=60+i)],target=dict(pitch=61+i)) for i in range(10)]
 def test_exact_future_and_missing_training_link(self):
  r=self.rows();t=targets(r,list(range(10)));self.assertEqual(t[0],[129,131,135]);self.assertEqual(t[9],[-100]*3);self.assertEqual(targets(r,[0,2,3])[0],[-100]*3)
 def test_no_other_work_or_line_link(self):
  r=self.rows();r[1]['source_line']='other';self.assertEqual(targets(r,list(range(10)))[0],[-100]*3)
 def test_core_export_identical(self):
  m=FutureAttackModel(3,4).eval();core=RegisterWrittenModel(3,4).eval();core.load_state_dict(m.inference_state());x=torch.zeros(2,3,9);x[:,:,0]=127;x[:,:,8]=.5;n=torch.tensor([3,2]);a=m(x,n);b=core(x,n);self.assertTrue(all(torch.equal(u,v) for u,v in zip(a,b)));self.assertEqual(len(m.future_logits(torch.tensor([60,70]))),3)
