"""All genuine repeat-prefix continuations, without loop filtering or new model labels."""
import collections,gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports';A=ROOT/'training/research-archives/repeat-trajectories-v371'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
 A.mkdir(exist_ok=True);source=ROOT/'training/research-archives/solo-expansion-v339/positions.json.gz';fp=ROOT/'training/research-archives/real-future-v361/rows.json.gz';audit=json.loads((R/'repeat-context-v370-verification.json').read_text());assert audit['complete'];prep=json.loads((R/'real-future-v361-preparation.json').read_text());assert sha(source)==prep['source_sha256'] and sha(fp)==prep['rows_sha256'];protocol=dict(date='2026-11-27',optimizer_updates=0,implementation_sha256=sha(Path(__file__)),source_sha256=sha(source),future_sha256=sha(fp),coverage_verification_sha256=sha(R/'repeat-context-v370-verification.json'),counts_previously_described_v370=True,recipe='Select ALL existingTRAINsourcepositions withverified24realfuture andatleasttwoobservedlastpitchesidentical. Retainbothactualnextpitchcontinuesandactualexit. No negative/model/testpitch/primerselection, no futurepatternfilter, no relabeling. Keep fullsourceinputandreal24future, authenticallowedlengths2/4/8/16. Thisisaderivedsubsetofsamesourceworks, notnewcorpusandnotclaimedadequatediversity. UnconsumedbyNN; later sampler/objective must be prospective. Source/editioncreditsandpersonalresearchlimitsretained.',installed=False);pp=R/'repeat-trajectories-v371-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 positions=json.loads(gzip.decompress(source.read_bytes()));future=json.loads(gzip.decompress(fp.read_bytes()));out=[];counts=collections.defaultdict(collections.Counter)
 for row in future:
  p=positions[row['source_position']];past=p['input']
  if len(past)<2 or past[-1]['pitch']!=past[-2]['pitch']:continue
  kind='repeat_continue' if row['future'][0]['pitch']==past[-1]['pitch'] else 'repeat_exit';item=dict(source_position=row['source_position'],group=p['group'],line=p['line'],target_index=p['target_index'],source_archive=p['source_archive'],license=p['license'],kind=kind,input=past,positive=row['future'],allowed_lengths=[x for x in (2,4,8,16) if len(past)>=x]);out.append(item);counts[p['group']][kind]+=1
 assert len(out)==audit['source_repeat_exits']+audit['source_repeat_continuations'];path=A/'rows.json.gz';path.write_bytes(gzip.compress(json.dumps(out,separators=(',',':')).encode(),mtime=0));write(R/'repeat-trajectories-v371-preparation.json',dict(complete=True,optimizer_updates=0,protocol_sha256=sha(pp),archive=path.name,sha256=sha(path),source_positions=len(out),kinds=dict(collections.Counter(x['kind'] for x in out)),groups={k:dict(v) for k,v in sorted(counts.items())},authentic_views=sum(len(x['allowed_lengths']) for x in out),no_model_has_consumed=True,independent_verification_pending=True,installed=False));print('PREPARED_REAL_REPEAT_PATHS',len(out),flush=True)
if __name__=='__main__':main()
