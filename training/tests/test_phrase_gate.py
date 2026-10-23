import importlib.util
from pathlib import Path
import unittest
import torch
spec=importlib.util.spec_from_file_location('phrase_gate',Path(__file__).resolve().parents[2]/'scripts/calibrate-phrase-end-gate.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class PhraseGateTests(unittest.TestCase):
    def test_tied_scores_cannot_be_cherry_picked(self):
        scores=torch.ones(20);truth=torch.tensor([True]*10+[False]*10)
        threshold=m.select_threshold(scores,truth)
        result=m.assess(scores,truth,threshold)
        self.assertEqual(result['predicted_endings'],20);self.assertEqual(result['precision'],.5)
    def test_insufficient_validation_precision_abstains(self):
        scores=torch.arange(20,dtype=torch.float).flip(0);truth=torch.tensor([True]*3+[False]*17)
        self.assertIsNone(m.select_threshold(scores,truth))
        result=m.assess(scores,truth,None)
        self.assertIsNone(result['precision']);self.assertEqual(result['recall'],0.)
    def test_threshold_selected_from_validation_not_test(self):
        scores=torch.arange(20,dtype=torch.float).flip(0);truth=torch.tensor([True]*10+[False]*10)
        threshold=m.select_threshold(scores,truth,min_precision=.9)
        self.assertEqual(threshold,10.)
        test=m.assess(scores,~truth,threshold)
        self.assertEqual(test['precision'],0.) # test labels do not modify the selected gate
