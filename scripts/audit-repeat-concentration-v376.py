"""Read-only provenance concentration in the already admitted supplemental source subset."""
import collections,gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 path=ROOT/'training/research-archives/repeat-trajectories-v371/rows.json.gz';prep=json.loads((R/'repeat-trajectories-v371-preparation.json').read_text());assert sha(path)==prep['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));proto=json.loads((R/'repeat-trajectories-v371-protocol.json').read_text());source=ROOT/'training/research-archives/solo-expansion-v339/positions.json.gz';assert sha(source)==proto['source_sha256'];original=json.loads(gzip.decompress(source.read_bytes()));counts=collections.Counter();lines=collections.Counter()
 for row in rows:
  raw=original[row['source_position']];assert row['group']==raw['group'] and row['line']==raw['line'];actual=raw['target']['pitch']==raw['input'][-1]['pitch'];assert (row['kind']=='repeat_continue')==actual
  if actual:lines[row['line']]+=1;counts[row['line'].split(':')[0] if row['line'].startswith('kopprasch-') else row['line']]+=1
 repeat=[r for r in rows if r['positive'][0]['pitch']==r['input'][-1]['pitch']];forty=[r for r in repeat if r['line'].startswith('kopprasch-40:')];assert len(repeat)==78 and len(forty)==72 and counts['kopprasch-40']==72
 out=dict(complete=True,optimizer_updates=0,date='2026-11-28',implementation_sha256=sha(Path(__file__)),source_subset_sha256=sha(path),all377provenance_and_firstlabels_checked=True,supplemental_repeat_positions=len(repeat),kopprasch40_repeat_positions=len(forty),fraction=72/78,repeat_source_lines=dict(lines),kopprasch_study_proxy_counts=dict(counts),scope='Only377supplementalpositions, notwholetrainingrepeatdistribution. Workproxy merges:span labels onlyfornamedKoppraschstudies. Countsarepositionsnotpieces. Provenanceconcentrationdoesnotprovetie/parsingdefect, datawrongness, copyingorsolecausaloriginofloops. Labels/sampler/modelsnotchangedafteroutcomes;representativenessdiagnostic.',installed=False);(R/'repeat-concentration-v376-audit.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED_SOURCE_CONCENTRATION',len(forty),'of',len(repeat))
if __name__=='__main__':main()
