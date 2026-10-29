import hashlib,json,random,tempfile,unittest
from pathlib import Path
import torch
from training.indexed_note_data import IndexedNotes
from training.temporal_note_model import dataset
from training.cross_style_data import make_rows

class IndexedNoteTests(unittest.TestCase):
 def fixture(self):
  notes=[dict(pitch=60+i%5,start_beat=i,duration_beats=1,velocity=80) for i in range(6)];rows,_=make_rows(notes,lambda t:[14,int(t*24)%96],[],'test',maximum=None)
  for r in rows:r.update(style='classical',composition_id='one',domain='fixture',song_id='test')
  return rows
 def test_random_access_matches_eager_and_exclusion(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'rows.jsonl';rows=self.fixture();p.write_text(''.join(json.dumps(r)+'\n' for r in rows));sha=hashlib.sha256(p.read_bytes()).hexdigest();index=IndexedNotes(p,sha)
   self.assertEqual(index.row(2),rows[2]);actual=index.batch([2,0]);expected=dataset([rows[2],rows[0]],64)
   self.assertTrue(torch.equal(actual[0],expected[0]));self.assertTrue(torch.equal(actual[1],expected[1]));self.assertEqual(set(index.sample('classical',20,random.Random(1)))<=set(range(len(rows))),True);index.close()
   excluded=IndexedNotes(p,sha,['one']);self.assertEqual(len(excluded),0);excluded.close()
 def test_checksum_mismatch_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'rows.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in self.fixture()))
   with self.assertRaisesRegex(ValueError,'checksum'):IndexedNotes(p,'incorrect')
