import random,unittest
from collections import Counter
from training.native_context_sampling import pools,sample,bucket
class NativeContextTest(unittest.TestCase):
 def test_only_real_lengths_and_equal_strata(self):
  class Fixture:
   meta=[('classical','work'+str(i),n,'x','x') for i,n in enumerate((1,2,4,5,16,17,64))];pools={'classical':{}}
  p=pools(Fixture);ids=sample(p,'classical',16,random.Random(7));self.assertEqual(Counter(bucket(Fixture.meta[i][2]) for i in ids),{'1':4,'2-4':4,'5-16':4,'17-64':4});self.assertTrue(all(i in range(7) for i in ids))
 def test_missing_native_stratum_fails(self):
  class Fixture:meta=[('classical','a',64,'x','x')];pools={'classical':{}}
  with self.assertRaises(ValueError):pools(Fixture)
