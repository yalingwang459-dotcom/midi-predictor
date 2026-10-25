import unittest,torch
from training.pitch_transposition import transpose_examples,augment_batch

class TranspositionTests(unittest.TestCase):
 def fixture(self):
  x=torch.zeros(2,64,7,dtype=torch.long);x[:,:4,0]=60;x[:,:4,1]=127;x[:,:4,2]=12;x[:,:4,5]=14;y=torch.tensor([[130,0,12,10],[125,0,12,10]]);return x,y
 def test_whole_melody_and_absolute_target_shift_equally(self):
  x,y=self.fixture();a,b,valid=transpose_examples(x,y,5);self.assertTrue(valid.all());self.assertTrue((a[:,:4,0]==65).all());torch.testing.assert_close(a[:,:,1:],x[:,:,1:]);torch.testing.assert_close(a[:,4:,0],x[:,4:,0]);torch.testing.assert_close(y,b)
  self.assertEqual(int(a[0,3,0]+b[0,0]-127),68);self.assertEqual(int(x[0,3,0]),60)
 def test_invalid_range_not_clipped(self):
  x,y=self.fixture();x[0,:4,0]=126;a,b,valid=transpose_examples(x,y,5);self.assertEqual(valid.tolist(),[False,True]);self.assertEqual(len(a),1)
 def test_deterministic_augmentation_and_zero_probability(self):
  x,y=self.fixture();a,c=augment_batch(x,y,torch.Generator().manual_seed(4),1.);b,d=augment_batch(x,y,torch.Generator().manual_seed(4),1.);torch.testing.assert_close(a,b);self.assertEqual(c,d);self.assertEqual(c['changed'],2)
  a,c=augment_batch(x,y,torch.Generator().manual_seed(4),0.);torch.testing.assert_close(a,x);self.assertEqual(c['changed'],0)
 def test_empty_and_invalid_shift_rejected(self):
  x,y=self.fixture()
  with self.assertRaises(ValueError):transpose_examples(x,y,13)
  with self.assertRaises(ValueError):transpose_examples(torch.zeros_like(x),y,2)
