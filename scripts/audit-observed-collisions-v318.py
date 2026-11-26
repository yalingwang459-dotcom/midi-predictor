"""TRAIN-only identical-observed-input label ambiguity; no predictor or training."""
import collections,gzip,hashlib,json,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def observed(row,length):
 end=row['target_event_index'];events=[dict(e) for e in row['events'][max(0,end-2*length):end]];events[0]['time']=0.;return events

def main():
 paths={'old':ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz','new':ROOT/'training/research-archives/instrument-adaptation-v297/source-rows.json.gz'};rows=[]
 for domain,path in paths.items():
  raw=json.loads(gzip.decompress(path.read_bytes()))
  for i,row in enumerate(raw):
   if row.get('domain',row.get('split'))==('train' if domain=='old' else 'train_Torinesi'):rows.append((domain,i,row))
 assert len(rows)==9315;protocol=dict(date='2026-11-26',optimizer_updates=0,new_sampled_notes=0,source_sha256={k:sha(p) for k,p in paths.items()},lengths=[1,2,3,4,8,16],encoding='ExactobservedcompletedI/P/time/vel;firstonset0;time/velcanonicalfloat32asmodelinput;lastvelocitycueisdeterministicfromobservedinput. Nofuturefieldsinkey.',score='UniformTRAINsource-position deterministic label-memorization upper bound, not musicality nor actual balanced-domain sampled training distribution. No gold lookup deployed.',implementation_sha256=sha(Path(__file__)))
 pp=ROOT/'training/reports/observed-collisions-v318-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 summaries=[]
 for length in protocol['lengths']:
  groups=collections.defaultdict(collections.Counter);tuplegroups=collections.defaultdict(collections.Counter);items=[]
  for domain,index,row in rows:
   ev=observed(row,length);key=b''.join(struct.pack('<iiff',int(e['inst']),int(e['pitch']),float(e['time']),float(e['vel'])) for e in ev);target=row['events'][row['target_event_index']]['pitch'];groups[key][target]+=1;items.append((key,row['kind']))
   alt=tuple((e['inst'],e['pitch'],struct.unpack('<f',struct.pack('<f',float(e['time'])))[0],struct.unpack('<f',struct.pack('<f',float(e['vel'])))[0]) for e in ev);tuplegroups[alt][target]+=1
  ceiling=sum(max(c.values()) for c in groups.values());alternate=sum(max(c.values()) for c in tuplegroups.values());assert ceiling==alternate and len(groups)==len(tuplegroups);ambiguous={k for k,c in groups.items() if len(c)>1};cohorts={}
  for kind in ('background','repeat_continue','repeat_exit'):
   ids=[k for k,c in items if c==kind];cohorts[kind]=dict(n=len(ids),queries_with_multiple_gold_labels_for_identical_input=sum(k in ambiguous for k in ids))
  summaries.append(dict(length=length,queries=len(rows),unique_inputs=len(groups),ambiguous_input_groups=len(ambiguous),queries_in_ambiguous_groups=sum(sum(groups[k].values()) for k in ambiguous),deterministic_exact_label_ceiling_correct=ceiling,deterministic_exact_label_ceiling_fraction=ceiling/len(rows),cohorts=cohorts))
 out=dict(complete=True,optimizer_updates=0,new_sampled_notes=0,TRAIN_positions=9315,development_positions_used=0,independent_tuple_vs_byte_grouping_all_lengths_agree=True,summaries=summaries,interpretation='Ambiguousprefixesmaylegitimatelyhavedifferentmusicalcontinuations. Uniquenessdoesnotguaranteereadoutcapacity/optimizationorunseenquality. Thisdoesnotexplainallloopsorjustifyhardrepeatcaps. No lookup predictor or source phrase copying.')
 (ROOT/'training/reports/observed-collisions-v318-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
