import unittest
import torch
from training.harmony_note_model import HarmonyNoteModel,auxiliary_labels
from training.interval_note_model import features

class HarmonyNoteModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def test_secondary_dominant_root_not_confused_with_global_tonic(self):
        labels=auxiliary_labels([{'auxiliary_target':{'key':'C major','roman':'V7/V'}}])
        self.assertEqual(labels.tolist(),[[0,0,2,0]])
    def test_minor_and_missing_targets(self):
        labels=auxiliary_labels([{'auxiliary_target':{'key':'B- minor','roman':'i'}},{'auxiliary_target':None}])
        self.assertEqual(labels.tolist(),[[10,1,10,1],[-100]*4])
    def test_auxiliary_output_option_does_not_change_prediction(self):
        model=HarmonyNoteModel().eval();x=torch.tensor([features([(0,0,60,12,80)])])
        with torch.inference_mode():
            ordinary=model(x);outputs,aux=model(x,return_auxiliary=True)
        self.assertTrue(all(a.equal(b) for a,b in zip(ordinary,outputs)))
        self.assertEqual([z.shape[-1] for z in aux],[12,2,12,5])
        actual=x[:,-1,0:1]+torch.arange(255)[None,:]-127
        self.assertTrue((ordinary[0][(actual<0)|(actual>127)]==-1e9).all())
