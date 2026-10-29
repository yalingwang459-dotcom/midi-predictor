import importlib.util,unittest
from pathlib import Path

def module(name):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[2]/'scripts'/name);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
class CollectionTest(unittest.TestCase):
 def test_overlap_detects_transposition_but_retains_rhythm(self):
  m=module('audit-repertoire-collection.py');a=[(i*24,0,60+i%7,12,80) for i in range(32)]
  b=[(t+100,0,p+5,d,100) for t,_,p,d,_ in a]
  self.assertEqual(m.window_keys(a),m.window_keys(b));b[-1]=(b[-1][0],0,b[-1][2],13,100)
  self.assertFalse(m.window_keys(a)&m.window_keys(b))
 def test_group_split_is_reproducible(self):
  m=module('collect-repertoire.py');self.assertEqual([m.partition('work:'+str(i)) for i in range(100)],[m.partition('work:'+str(i)) for i in range(100)])
  self.assertEqual(set(m.partition(str(i)) for i in range(100)),{'train','validation','test'})
