"""Offline source resemblance audit, never a generator filter or plagiarism verdict."""
class SuffixIndex:
 def __init__(self):
  self.next=[{}];self.link=[-1];self.length=[0];self.first=[-1];self.last=0;self.positions=[];self.separator=object()
 def _add(self,token,position):
  cur=len(self.next);self.next.append({});self.length.append(self.length[self.last]+1);self.link.append(0);self.first.append(position);p=self.last
  while p>=0 and token not in self.next[p]:self.next[p][token]=cur;p=self.link[p]
  if p>=0:
   q=self.next[p][token]
   if self.length[p]+1==self.length[q]:self.link[cur]=q
   else:
    clone=len(self.next);self.next.append(self.next[q].copy());self.length.append(self.length[p]+1);self.link.append(self.link[q]);self.first.append(self.first[q])
    while p>=0 and self.next[p].get(token)==q:self.next[p][token]=clone;p=self.link[p]
    self.link[q]=self.link[cur]=clone
  self.last=cur
 def add_document(self,document_id,tokens):
  for local,token in enumerate(tokens):
   pos=len(self.positions);self.positions.append((document_id,local));self._add(token,pos)
  pos=len(self.positions);self.positions.append(None);self._add(self.separator,pos)
 def longest(self,tokens):
  state=length=best=0;best_state=0;best_end=-1
  for i,token in enumerate(tokens):
   while state and token not in self.next[state]:state=self.link[state];length=min(length,self.length[state])
   if token in self.next[state]:state=self.next[state][token];length+=1
   else:state=length=0
   if length>best:best=length;best_state=state;best_end=i
  if not best:return dict(matched_transitions=0,matched_notes=0)
  end=self.first[best_state];source=self.positions[end];start_source=self.positions[end-best+1]
  assert source is not None and start_source is not None and source[0]==start_source[0]
  return dict(matched_transitions=best,matched_notes=best+1,document_id=source[0],source_start_edge=source[1]-best+1,query_start_edge=best_end-best+1)

def melody_tokens(notes,mode='exact'):
 if mode not in ('exact','interval'):raise ValueError('Unknown overlap representation')
 tokens=[]
 for a,b in zip(notes,notes[1:]):
  gap=b[0]-a[0]-a[3]
  if gap<0:raise ValueError('Overlapping melody is not an admitted source')
  tokens.append((b[2]-a[2],a[3],b[3],gap) if mode=='exact' else b[2]-a[2])
 return tokens

def join_source_windows(rows):
 """Join only the exact boundary IDs and note values from verified disjoint windows."""
 groups={}
 for row in rows:groups.setdefault(row['composition_id'],[]).append(row)
 documents=[]
 for work,windows in sorted(groups.items()):
  starts={};incoming={}
  for i,r in enumerate(windows):
   k=tuple(r['source_first_key'])
   if k in starts:raise ValueError('Ambiguous source window start')
   starts[k]=i;end=tuple(r['source_target_key']);incoming[end]=incoming.get(end,0)+1
  visited=set()
  for i in sorted(range(len(windows)),key=lambda i:windows[i]['source_first_key']):
   if i in visited:continue
   start_key=tuple(windows[i]['source_first_key'])
   if incoming.get(start_key)==1:continue
   current=i;events=[];source_start=windows[i]['source_first_key'];last=None
   while current not in visited:
    visited.add(current);r=windows[current];chunk=[tuple(n) for n in r['note_context']]+[tuple(r['note_target'])]
    if not events:events=chunk
    else:
     if events[-1][1:]!=chunk[0][1:]:raise ValueError('Boundary note differs; refusing source stitching')
     shift=events[-1][0];events.extend((n[0]+shift,*n[1:]) for n in chunk[1:])
    last=r['source_target_key'];nxt=starts.get(tuple(last))
    if nxt is None or incoming.get(tuple(last))!=1:break
    current=nxt
   documents.append(dict(work=work,style=windows[i]['style'],source_start_key=source_start,source_end_key=last,notes=events))
  if len(visited)!=len(windows):raise ValueError('Source window graph has an unhandled cycle or ambiguity')
 return documents

def audit_match(index,documents,notes,mode):
 result=index.longest(melody_tokens(notes,mode))
 if not result['matched_transitions']:return result
 doc=documents[result['document_id']];start=result['source_start_edge'];qstart=result['query_start_edge'];count=result['matched_notes'];source=doc['notes'][start:start+count];query=notes[qstart:qstart+count]
 assert melody_tokens(source,mode)==melody_tokens(query,mode)
 result.update(source_work=doc['work'],source_style=doc['style'],source_document_start=doc['source_start_key'],uniform_pitch_shift=query[0][2]-source[0][2],maximum_duration_difference_ticks=max(abs(a[3]-b[3]) for a,b in zip(source,query)),maximum_gap_difference_ticks=max(abs((b[0]-a[0]-a[3])-(d[0]-c[0]-c[3])) for a,b,c,d in zip(source,source[1:],query,query[1:])),witness='One matching occurrence; not exhaustive provenance attribution.')
 return result
