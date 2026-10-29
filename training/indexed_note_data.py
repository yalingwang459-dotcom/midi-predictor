"""Bounded row decoding for larger next-note JSONL research corpora."""
import hashlib,json,random
from pathlib import Path
from .temporal_note_model import dataset
STYLES=('classical','pop_song','traditional_tune')

class IndexedNotes:
 def __init__(self,path,expected_sha256,exclude=()):
  self.path=Path(path);self.offsets=[];self.meta=[];self.pools={s:{} for s in STYLES};exclude=set(exclude);sha=hashlib.sha256()
  with self.path.open('rb') as f:
   while True:
    offset=f.tell();line=f.readline()
    if not line:break
    sha.update(line);r=json.loads(line)
    if r['composition_id'] in exclude:continue
    i=len(self.offsets);self.offsets.append(offset);self.meta.append((r['style'],r['composition_id'],r['context_notes'],r['domain'],r['song_id']))
    self.pools[r['style']].setdefault(r['composition_id'],[]).append(i)
  if sha.hexdigest()!=expected_sha256:raise ValueError('Dataset checksum changed')
  self.groups={s:sorted(v) for s,v in self.pools.items()};self.handle=self.path.open('rb')
 def row(self,i):
  self.handle.seek(self.offsets[i]);return json.loads(self.handle.readline())
 def batch(self,ids):return dataset([self.row(i) for i in ids],64)
 def sample(self,style,n,rng):
  groups=self.groups[style]
  if not groups:raise ValueError('Missing repertoire')
  return [rng.choice(self.pools[style][rng.choice(groups)]) for _ in range(n)]
 def close(self):self.handle.close()
 def __len__(self):return len(self.offsets)
