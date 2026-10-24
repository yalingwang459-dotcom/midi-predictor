import unittest
import torch
from training.repeat_unlikelihood import repeated_context,repeat_unlikelihood

class RepeatUnlikelihoodTests(unittest.TestCase):
    def inputs(self):
        x=torch.zeros(3,64,7,dtype=torch.long);x[:,:2,2]=12;x[:,:2,0]=60;x[1,1,0]=62;x[2,1]=0
        return x
    def test_only_repeated_observed_context(self):self.assertEqual(repeated_context(self.inputs()).tolist(),[True,False,False])
    def test_actual_repetition_never_penalized(self):
        z=torch.randn(3,255,requires_grad=True);y=torch.full((3,4),127)
        loss=repeat_unlikelihood(z,self.inputs(),y);self.assertEqual(float(loss.detach()),0);loss.backward();self.assertEqual(float(z.grad.abs().sum()),0)
    def test_wrong_repeat_downweighted_only_eligible(self):
        z=torch.zeros(3,255,requires_grad=True);y=torch.zeros(3,4,dtype=torch.long)
        repeat_unlikelihood(z,self.inputs(),y).backward()
        self.assertGreater(float(z.grad[0,127]),0);self.assertEqual(float(z.grad[1:].abs().sum()),0)
    def test_extreme_confidence_finite(self):
        z=torch.full((3,255),-1000.);z[:,127]=1000.;z.requires_grad_()
        loss=repeat_unlikelihood(z,self.inputs(),torch.zeros(3,4,dtype=torch.long));self.assertTrue(torch.isfinite(loss));loss.backward();self.assertTrue(torch.isfinite(z.grad).all());self.assertGreater(float(z.grad[0,127]),0)
