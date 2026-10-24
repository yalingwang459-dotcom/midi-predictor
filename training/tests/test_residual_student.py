import unittest
import torch
from training.exposure_note_model import ExposureNoteModel
from training.residual_note_student import ResidualNoteStudent
from training.temporal_note_model import features

class ResidualStudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def sample(self):return torch.tensor([features([(0,0,60,12,80),(12,0,64,12,80)],[[14,0],[14,12]])])
    def test_zero_initialized_heads_preserve_base_prediction(self):
        base=ExposureNoteModel().eval();x=self.sample()
        for width in (128,256):
            model=ResidualNoteStudent(base.state_dict(),width).eval()
            with torch.inference_mode():a=base(x);b=model(x)
            self.assertTrue(all(p.equal(q) for p,q in zip(a,b)))
    def test_training_keeps_base_frozen_and_in_eval_mode(self):
        base=ExposureNoteModel();model=ResidualNoteStudent(base.state_dict(),128);before={k:v.clone() for k,v in model.base.state_dict().items()}
        model.train();self.assertFalse(model.base.training);self.assertFalse(model.base.rnn.training);self.assertTrue(model.adapter.training)
        optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001)
        loss=sum(z.square().mean() for z in model(self.sample())[1:]);loss.backward();optimizer.step()
        self.assertTrue(all(v.equal(model.base.state_dict()[k]) for k,v in before.items()))
        self.assertFalse(any(p.grad is not None for p in model.base.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.residual_heads.parameters()))
    def test_residual_cannot_unmask_invalid_midi_pitches(self):
        model=ResidualNoteStudent(ExposureNoteModel().state_dict(),128).eval()
        with torch.no_grad():model.residual_heads[0].bias.fill_(100)
        x=self.sample()
        with torch.inference_mode():output=model(x)[0]
        actual=64+torch.arange(255)-127
        self.assertTrue((output[0,(actual<0)|(actual>127)]==-1e9).all())
    def test_unreviewed_size_rejected(self):
        with self.assertRaises(ValueError):ResidualNoteStudent(ExposureNoteModel().state_dict(),1024)
