"""Audited note-level source data only; no model, optimizer or output repairs."""
import collections,functools,gzip,hashlib,json
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];LENGTHS=[1,2,3,4,8,16]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@functools.lru_cache(None)
def quarters(seconds):
 original=Fraction(str(float(seconds)))*Fraction(4,3);value=original.limit_denominator(15360);assert abs(original-value)<Fraction(1,10**8);return str(value)
def encode(events):
 assert len(events)%2==0 and events;notes=[];previous=None
 for on,off in zip(events[::2],events[1::2]):
  assert on['inst']==off['inst']==1 and on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and on['time']>=0 and off['time']>0
  notes.append(dict(pitch=on['pitch'],velocity=on['vel'],wait_seconds=on['time'],duration_seconds=off['time'],wait_quarters=quarters(on['time']),duration_quarters=quarters(off['time']),interval_from_previous=None if previous is None else on['pitch']-previous));previous=on['pitch']
 return notes

def decode(notes):
 events=[]
 for note in notes:events.extend([dict(inst=1,pitch=note['pitch'],vel=note['velocity'],time=note['wait_seconds']),dict(inst=1,pitch=note['pitch'],vel=0,time=note['duration_seconds'])])
 return events

def main():
 paths={'old':ROOT/'training/research-archives/notochord-v286/prospective-adaptation-rows.json.gz','new':ROOT/'training/research-archives/instrument-adaptation-v297/source-rows.json.gz'};rows={d:json.loads(gzip.decompress(p.read_bytes())) for d,p in paths.items()};records=[];train_groups=set();dev_groups=set();duration_vocab=set();wait_vocab=set();positions=collections.Counter();maxbeaterror=0.
 for domain,items in rows.items():
  for index,row in enumerate(items):
   split='train' if row.get('domain',row.get('split')) in ('train','train_Torinesi') else 'development';group=row['group'];(train_groups if split=='train' else dev_groups).add(group);positions[split]+=1;end=row['target_event_index'];target=encode(row['events'][end:end+2])[0];target['interval_from_previous']=target['pitch']-row['events'][end-2]['pitch']
   if split=='train':duration_vocab.add(target['duration_quarters']);wait_vocab.add(target['wait_quarters'])
   for length in LENGTHS:
    past=[dict(e) for e in row['events'][max(0,end-2*length):end]];past[0]['time']=0.;notes=encode(past);assert decode(notes)==past;assert decode([target])==row['events'][end:end+2]
    rec=dict(id=f'{domain}:{index}:L{length}',metadata=dict(domain=domain,source_row=index,split=split,work_group=group,source_fullhistory_kind=row['kind'],requested_length=length),input=dict(notes=notes),target=target);records.append(rec)
    for note in notes+[target]:
     for stem in ('wait','duration'):maxbeaterror=max(maxbeaterror,abs(float(Fraction(note[stem+'_quarters']))-note[stem+'_seconds']*4/3))
 assert positions==dict(train=9315,development=1767) and not train_groups.intersection(dev_groups);assert len(records)==66492 and all(Fraction(x)>0 for x in duration_vocab) and all(Fraction(x)>=0 for x in wait_vocab)
 # A target alteration cannot enter the separately encoded past notes.
 perturb_checks=0
 for rec in records[::997]:
  original=rows[rec['metadata']['domain']][rec['metadata']['source_row']];changed=json.loads(json.dumps(original));end=changed['target_event_index'];changed['events'][end].update(pitch=(changed['events'][end]['pitch']+7)%128,time=99.,vel=1);changed['events'][end+1]['time']=47.;past=[dict(e) for e in changed['events'][max(0,end-2*rec['metadata']['requested_length']):end]];past[0]['time']=0.;assert encode(past)==rec['input']['notes'];perturb_checks+=1
 oov={split:{stem:sum(rec['target'][stem+'_quarters'] not in vocab for rec in records if rec['metadata']['split']==split) for stem,vocab in [('duration',duration_vocab),('wait',wait_vocab)]} for split in ('train','development')}
 protocol=dict(date='2026-11-26',schema='macro_note_v1',optimizer_updates=0,new_model_weights=0,units='Originalsecondsretainedexactly;quarterbeatrationalatfixed80BPMnormalization,maxden15360,tolerance1e-8quarter. No retiming.',features='Onlycompletedpastnote pitch/velocity/wait/duration/observedinterval. Firstwait0,firstintervalNone. Target/class/work/splitmetadataNEVERinputfeatures.',targets='NextcompleteNoteOn/Offexpressedasonepitch+positive_duration+nonnegative_wait+interval. Originaltargetvelocitystored,notclaimedlearned. PositiveTRAINdurationvocab,nozeroOffclass.',sources={d:sha(p) for d,p in paths.items()},lengths=LENGTHS,limits='Sameadmittedworks/splits,notnewcorpusorfreshholdout. Sourcefirsttwotargetpositionsnotadded. No globalkey/barphaseinvented. No model/inferencechange.',implementation_sha256=sha(Path(__file__)))
 pp=ROOT/'training/reports/macro-notes-v323-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 dest=ROOT/'training/research-archives/macro-notes-v323';dest.mkdir(exist_ok=True);data=dest/'rows.json.gz';data.write_bytes(gzip.compress(json.dumps(records,separators=(',',':'),ensure_ascii=False).encode(),mtime=0));assert json.loads(gzip.decompress(data.read_bytes()))==records
 vocab=dict(duration_quarters=sorted(duration_vocab,key=Fraction),wait_quarters=sorted(wait_vocab,key=Fraction),source='TRAINtargetsonly;DEVunknownsnotmapped/roundedtoTRAINclasses. Originalsecondsremaintruth.')
 (dest/'train-vocabulary.json').write_text(json.dumps(vocab,indent=2)+'\n');out=dict(complete=True,optimizer_updates=0,new_models=0,source_positions=dict(positions),views=len(records),all66492_context_and_target_roundtrips_exact=True,future_perturbation_checks=perturb_checks,source_group_identifiers_disjoint=True,max_quarter_normalization_error=maxbeaterror,train_duration_classes=len(duration_vocab),train_wait_classes=len(wait_vocab),oov_view_counts=oov,dataset_sha256=sha(data),vocabulary_sha256=sha(dest/'train-vocabulary.json'),protocol_sha256=sha(pp),scope='Preparationonly.Nomusicality/latency/validgenerated-noteclaim;noStudiochange.')
 (ROOT/'training/reports/macro-notes-v323-preparation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
