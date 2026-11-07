import unittest
import torch
from training.meter_written_attack import MeterWrittenModel
from training.register_written_attack import restore, features, RegisterWrittenModel


def token(pitch): return dict(role='note', pitch=pitch, written_duration_quarters='1')


class RegisterRestore(unittest.TestCase):
    def checkpoint(self):
        torch.manual_seed(17)
        m = MeterWrittenModel(3, 3)
        opt = torch.optim.AdamW(m.parameters(), lr=.001)
        x = torch.zeros(2, 3, 8); x[:, :, 0] = 127
        loss = sum(z.square().sum() for z in m(x, torch.tensor([3, 3])))
        loss.backward(); opt.step()
        return m, dict(model=m.state_dict(), optimizer=opt.state_dict()), x

    def test_exact_zero_column_and_moment_preservation(self):
        old, ck, x = self.checkpoint()
        m, opt = restore(ck, 3, 3)
        self.assertEqual(sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in old.parameters()), 144)
        self.assertTrue(torch.equal(m.rnn.weight_ih_l0[:, :30], old.rnn.weight_ih_l0))
        self.assertEqual(float(m.rnn.weight_ih_l0[:, 30].detach().abs().sum()), 0.)
        for a, b in zip(old(x, torch.tensor([3, 3])), m(torch.cat([x, torch.ones(2, 3, 1)], -1), torch.tensor([3, 3]))):
            self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-6))
        for p, state in opt.state.items():
            self.assertEqual(int(state['step']), 1)
            if p is m.rnn.weight_ih_l0:
                self.assertEqual(float(state['exp_avg'][:, 30].abs().sum()), 0.)
                self.assertEqual(state['exp_avg'].shape, p.shape)

    def test_restores_do_not_share_mutable_state(self):
        _, ck, x = self.checkpoint()
        a, oa = restore(ck, 3, 3); b, ob = restore(ck, 3, 3)
        oa.zero_grad(); sum(h.sum() for h in a(torch.cat([x, torch.ones(2, 3, 1)], -1), torch.tensor([3, 3]))).backward(); oa.step()
        self.assertTrue(all(int(v['step']) == 1 for v in ob.state.values()))
        self.assertTrue(all(int(v['step']) == 1 for v in ck['optimizer']['state'].values()))
        self.assertTrue(torch.equal(b.rnn.weight_ih_l0[:, :30], ck['model']['rnn.weight_ih_l0']))

    def test_observed_register_and_zero_control(self):
        a = features([token(60), token(64)], True)
        b = features([token(72), token(76)], True)
        self.assertEqual([x[:3] for x in a], [x[:3] for x in b])
        self.assertNotEqual(a, b)
        self.assertEqual(features([token(60), token(64)], False), features([token(72), token(76)], False))


if __name__ == '__main__': unittest.main()
