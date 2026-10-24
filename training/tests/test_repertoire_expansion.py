import copy,unittest
from training.repertoire_expansion import validate_expansion

class ExpansionTests(unittest.TestCase):
    def fixture(self):
        rows={'train':[{'composition_id':'old'}],'validation':[{'composition_id':'v'}],'test':[{'composition_id':'t'}]}
        old={'files':{'validation.jsonl':'v','test.jsonl':'t'},'works':[{'composition_id':'old','melody_fingerprint':'oldfp'},{'composition_id':'v','melody_fingerprint':'vfp'}]}
        new=copy.deepcopy(old);new.update(parent_manifest_sha256='parent',expansion={'new_works':[{'composition_id':'new','melody_fingerprint':'newfp','split':'train'}]})
        added=copy.deepcopy(rows);added['train'].append({'composition_id':'new'})
        return old,new,rows,added
    def test_training_only_accepted(self):validate_expansion(*self.fixture(),'parent')
    def test_future_partition_and_prefix_mutation_rejected(self):
        for split in ('validation','test','train'):
            a,b,c,d=self.fixture();d[split][0]['composition_id']='changed'
            with self.assertRaises(ValueError):validate_expansion(a,b,c,d,'parent')
    def test_transposed_duplicate_or_heldout_group_rejected(self):
        for field,value in (('composition_id','v'),('melody_fingerprint','vfp'),('split','test')):
            a,b,c,d=self.fixture();b['expansion']['new_works'][0][field]=value
            with self.assertRaises(ValueError):validate_expansion(a,b,c,d,'parent')
    def test_unrostered_sample_rejected(self):
        a,b,c,d=self.fixture();d['train'].append({'composition_id':'unlisted'})
        with self.assertRaises(ValueError):validate_expansion(a,b,c,d,'parent')
