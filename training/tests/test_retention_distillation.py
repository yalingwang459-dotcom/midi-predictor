import unittest
import torch
from training.retention_distillation import classical_pools,rehearsal_batch,cache_parent,retention_loss
from training.exposure_note_model import ExposureNoteModel

class RetentionTests(unittest.TestCase):
    def test_domain_balance_and_missing_domain(self):
        rows=[{'domain':'classical_piano'}]*3+[{'domain':'classical_quartet'}]*2
        idx=rehearsal_batch(classical_pools(rows),torch.Generator().manual_seed(42))
        self.assertEqual(int((idx<3).sum()),24);self.assertEqual(int((idx>=3).sum()),24)
        with self.assertRaises(ValueError):classical_pools(rows[:3])
    def test_teacher_detached_student_gradients(self):
        student=torch.randn(4,255,requires_grad=True);teacher=torch.randn(4,128,requires_grad=True)
        loss=retention_loss(student,torch.tensor([0,60,80,127]),teacher);loss.backward()
        self.assertIsNone(teacher.grad);self.assertGreater(float(student.grad.abs().sum()),0)
    def test_cached_logits_equal_parent_and_no_grad(self):
        model=ExposureNoteModel();x=torch.zeros(3,64,7,dtype=torch.long);x[:,0]=torch.tensor([60,127,12,0,10,14,0]);last=torch.tensor([60]*3)
        cached=cache_parent(model,x,last,batch_size=2)
        self.assertEqual(tuple(cached.shape),(3,128));self.assertFalse(cached.requires_grad);self.assertFalse(model.training)
        from training.pitch_distillation import absolute_pitch_logits
        with torch.no_grad():expected=absolute_pitch_logits(model(x)[0],last)
        torch.testing.assert_close(cached,expected,atol=1e-6,rtol=1e-5)
    def test_identical_distribution_has_zero_kl(self):
        from training.pitch_distillation import absolute_pitch_logits
        logits=torch.randn(4,255);last=torch.tensor([0,50,80,127])
        self.assertLess(abs(float(retention_loss(logits,last,absolute_pitch_logits(logits,last)))),1e-6)
