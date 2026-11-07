import copy
import unittest
from training.adjacent_written_attack import adjacent_features, features_for


def note(pitch, role='note'):
    return dict(role=role, pitch=pitch, written_duration_quarters='1')


class AdjacentAttackFeatures(unittest.TestCase):
    def test_signed_melodic_motion(self):
        self.assertEqual([x[0] for x in adjacent_features([note(60), note(64), note(62), note(62)])],
                         [255, 131, 125, 127])

    def test_transposition_invariant_and_no_mutation(self):
        original = [note(60), note(64), note(62)]
        saved = copy.deepcopy(original)
        self.assertEqual(adjacent_features(original), adjacent_features([note(65), note(69), note(67)]))
        self.assertEqual(original, saved)

    def test_rests_and_graces_preserve_attack_order(self):
        x = adjacent_features([note(60), note(None, 'rest'), note(61, 'grace'), note(64)])
        self.assertEqual([v[0] for v in x], [255, 255, 128, 130])
        self.assertNotEqual(x[0][1], x[1][1])

    def test_boundary_not_fabricated_repeat_and_outside_window_not_read(self):
        prefix = [note(11)] + [note(60)] * 64
        a = adjacent_features(prefix)
        prefix[0] = note(120)
        self.assertEqual(a, adjacent_features(prefix))
        self.assertEqual(a[0][0], 255)
        self.assertEqual(a[-1][0], 127)

    def test_silence_and_midi_limits(self):
        self.assertEqual(adjacent_features([note(0), note(127), note(0)])[-1][0], 0)
        self.assertEqual(adjacent_features([note(0), note(127)])[1][0], 254)
        for bad in ([], [note(60), note(None, 'rest')], [note(128)]):
            with self.assertRaises(ValueError): adjacent_features(bad)

    def test_prefix_is_causal(self):
        prefix = [note(60), note(64)]
        a = adjacent_features(prefix)
        b = adjacent_features(prefix + [note(62)])
        self.assertEqual(a, b[:2])
        self.assertEqual(features_for(prefix, 'anchor')[-1][0], 127)
        self.assertEqual(features_for(prefix, 'adjacent')[-1][0], 131)


if __name__ == '__main__': unittest.main()
