import unittest
import torch
from training.register_written_attack import RegisterWrittenModel
from training.expanded_timing_heads import expand_model


class ExpandedTiming(unittest.TestCase):
    def test_semantic_mapping_preserves_all_original_logits(self):
        torch.manual_seed(7)
        old = RegisterWrittenModel(3, 3)
        a = ['UNKNOWN', '1/4', '1']; b = ['UNKNOWN', '0', '1']
        na = ['UNKNOWN', '1/6', '1/4', '1']; nb = ['UNKNOWN', '0', '1/6', '1', '2']
        new = expand_model(old.state_dict(), a, b, na, nb)
        x = torch.zeros(2, 3, 9); x[:, :, 0] = 127
        before, after = old(x, torch.tensor([3, 3])), new(x, torch.tensor([3, 3]))
        for j, labels, expanded in [(2, a, na), (3, b, nb)]:
            mapped = [expanded.index(v) for v in labels]
            # Output shape can select a different float32 GEMM kernel. The
            # copied semantic rows must be bit-exact; logits may round by1ULP.
            self.assertTrue(torch.equal(old.heads[j].weight, new.heads[j].weight[mapped]))
            self.assertTrue(torch.equal(old.heads[j].bias, new.heads[j].bias[mapped]))
            torch.testing.assert_close(before[j], after[j][:, mapped], rtol=0, atol=1e-7)
        self.assertTrue(torch.equal(before[0], after[0]))
        self.assertTrue(torch.equal(before[1], after[1]))
        self.assertEqual(int(torch.count_nonzero(new.heads[2].weight[1])), 0)
        self.assertEqual(float(new.heads[2].bias[1].detach()), 0.)

    def test_independent_copies_and_invalid_vocab(self):
        old = RegisterWrittenModel(2, 2); vocab = ['UNKNOWN', '1']
        a = expand_model(old.state_dict(), vocab, vocab, vocab, vocab)
        b = expand_model(old.state_dict(), vocab, vocab, vocab, vocab)
        with torch.no_grad(): a.rnn.weight_ih_l0.fill_(123)
        self.assertTrue(torch.equal(old.rnn.weight_ih_l0, b.rnn.weight_ih_l0))
        with self.assertRaises(ValueError): expand_model(old.state_dict(), vocab, vocab, ['UNKNOWN'], vocab)


if __name__ == '__main__': unittest.main()
