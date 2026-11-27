"""Independent source-target and summary recount for the read-only repeat fit audit."""
import gzip,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 report=json.loads((R/'repeat-fit-v373-audit.json').read_text());assert report['implementation_sha256']==sha(ROOT/'scripts/audit-repeat-fit-v373.py');assert report['coverage_protocol_sha256']==sha(R/'repeat-coverage-v372-protocol.json');path=ROOT/'training/research-archives/repeat-trajectories-v371/rows.json.gz';assert sha(path)==report['source_data_sha256'];corpus=json.loads(gzip.decompress(path.read_bytes()));expected=[(x,length) for x in corpus for length in x['allowed_lengths']];assert len(expected)==1458;checked=0
 for item in report['results']:
  path=ROOT/'training/research-archives/repeat-fit-v373'/item['archive'];assert sha(path)==item['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));assert len(rows)==item['queries']==1458
  for j,(row,(source,length)) in enumerate(zip(rows,expected)):assert row['view_index']==j and row['target']==source['positive'][0]['pitch'] and row['last']==source['input'][-1]['pitch'] and 0<=row['prediction']<128 and math.isfinite(row['nll']) and row['nll']>=0;checked+=1
  for key,info in item['fit'].items():
   length,kind=key.split('/');length=int(length[1:]);sub=[row for row,(source,l) in zip(rows,expected) if l==length and source['kind']==kind];actual=dict(n=len(sub),exact_pitch=sum(row['prediction']==row['target'] for row in sub),predicts_same=sum(row['prediction']==row['last'] for row in sub),pitch_nll=sum(row['nll'] for row in sub)/len(sub));assert actual==info
 assert checked==report['queries_total']==8748 and report['selected_scalar_queries_independently_checked']==48;out=dict(complete=True,optimizer_updates=0,all_source_targets_and_predictions_checked=checked,all_six_summaries_independently_recounted=True,selected_model_scalar_checks_recorded=48,scope='Independent label/summary validation; notall8748NNqueriesregenerated. TRAINdiagnosticnotmusicorDEVpass.',installed=False);(R/'repeat-fit-v373-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED_REPEAT_FIT',checked)
if __name__=='__main__':main()
