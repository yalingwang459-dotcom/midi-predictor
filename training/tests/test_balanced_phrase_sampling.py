import importlib.util
from pathlib import Path
import unittest
import torch
from training.balanced_phrase_sampling import class_pools,balanced_indices
spec=importlib.util.spec_from_file_location('melody_audit',Path(__file__).resolve().parents[2]/'scripts/audit-melody-candidates.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

class BalancedPhraseTests(unittest.TestCase):
    def test_exact_class_balance_unknowns_excluded(self):
        labels=torch.tensor([-100,0,1,1,2,2,2,3,3,3,3])
        indices=balanced_indices(class_pools(labels),16,torch.Generator().manual_seed(42))
        self.assertEqual(torch.bincount(labels[indices],minlength=4).tolist(),[16]*4)
        self.assertFalse((indices==0).any())
    def test_reproducible_and_does_not_consume_main_rng(self):
        pools=class_pools(torch.tensor([0,1,2,3]*4))
        global_before=torch.get_rng_state().clone()
        a=balanced_indices(pools,16,torch.Generator().manual_seed(42))
        b=balanced_indices(pools,16,torch.Generator().manual_seed(42))
        self.assertTrue(a.equal(b));self.assertTrue(global_before.equal(torch.get_rng_state()))
    def test_missing_or_invalid_classes_rejected(self):
        with self.assertRaises(ValueError):class_pools(torch.tensor([0,1,3]))
        with self.assertRaises(ValueError):class_pools(torch.tensor([0,1,2,3,4]))
    def test_source_chord_components_include_long_note_blockers(self):
        def row(start,pitch,duration):return dict(staff='1',voice='1',quarterbeats=str(start),duration_qb=str(duration),midi=str(pitch))
        bad,total=audit.source_chord_members([row(0,60,8),row(0,64,1),row(2,67,1),row(8,69,1)])
        self.assertEqual(total,4);self.assertEqual(bad,{(0.,60),(0.,64),(2.,67)})
    def test_simple_monophonic_source_passes(self):
        rows=[dict(staff='1',voice='1',quarterbeats=str(i),duration_qb='1',midi='60') for i in range(4)]
        bad,total=audit.source_chord_members(rows);self.assertEqual(bad,set());self.assertEqual(total,4)
    def test_majority_collapse_is_not_good_macro_or_ending_detection(self):
        spec=importlib.util.spec_from_file_location('merge',Path(__file__).resolve().parents[2]/'scripts/merge-phrase-distance-runs.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        confusion=torch.tensor([[0,0,0,1],[0,0,0,2],[0,0,0,3],[0,0,0,94]])
        metrics=module.confusion_metrics(confusion)
        self.assertEqual(metrics['macro_recall'],.25)
        self.assertEqual(metrics['f1_by_class'][0],0.)
