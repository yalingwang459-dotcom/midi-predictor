#!/usr/bin/env python3
"""Official source conversion and full-score/principal-part compiler witnesses."""
import gzip,hashlib,importlib.util,json,re,subprocess,sys
from collections import Counter
from pathlib import Path
import lilypond,mido
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.staff_notation_observer import staff_observer_source,read_staff_export

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 spec=importlib.util.spec_from_file_location('compiler162',ROOT/'scripts/prepare-fresh-evaluation-v112.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);ip=ROOT/'training/reports/principal-romances-v161-inventory.json';inventory=json.loads(ip.read_text());folder=ROOT/'training/research-archives/principal-execution-v162';folder.mkdir(exist_ok=True)
 protocol=dict(date='2026-11-13',inventory_sha256=sha(ip),source_revision=inventory['revision'],compiler_executable=str(lilypond.executable()),conversion='Official convert-ly from each literal source version into separate copies; originals immutable.',selection='Both whole scores/all20files, explicit principal variable/staff from inventory. Observe all source contexts and independently compile whole named soloist part; no pitch/chord selection.',gates='Source conversion and compiler execution only, separate performed-repeat/clock/grace/tie/role/split/causal-target checks. No training admission or musicality assumption.',models_queried=0,optimizer_updates=0,installed=False)
 pp=ROOT/'training/reports/principal-execution-v162-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 results=[];raw_data=[]
 for work in inventory['works']:
  opus=int(re.search(r'Op(\d+)',work['canonical_candidate_work']).group(1));out=folder/f'op{opus}';converted=out/'converted';converted.mkdir(parents=True,exist_ok=True);files=[]
  for f in work['files']:
   original=ROOT/f['local_path'];assert sha(original)==f['sha256'];text=original.read_text();v=re.search(r'\\version\s+"([^"]+)"',text);assert v;target=converted/original.name;log=out/(original.name+'.conversion.log')
   if not target.exists():
    r=subprocess.run([str(lilypond.executable('convert-ly')),'--from='+v[1],str(original.resolve())],capture_output=True);log.write_bytes(r.stderr)
    if r.returncode:raise ValueError('Official conversion failed: '+str(log))
    target.write_bytes(r.stdout)
   files.append(dict(original_path=f['local_path'],original_sha256=f['sha256'],converted_path=str(target.relative_to(ROOT)),converted_sha256=sha(target)))
  master=converted/f'Romanze_Opus{opus}.ly';texts={'full':master.read_text(),'principal':'\\version "2.24.3"\n\\include "violinoprincipale.ly"\n\\score { \\new Staff = "'+work['score_staff_id']+'" { \\violinoprincipale } \\layout {} \\midi {} }\n'};mode_results=[]
  for mode,text in texts.items():
   base=out/(mode+'-baseline');observed=out/(mode+'-observed');tsv=out/(mode+'.tsv');h.compile_source(text,base.with_suffix('.ly'),base,converted);end=re.search(r'\\version\s+"[^"]+"',text).end();instrumented=text[:end]+'\n'+staff_observer_source(tsv.resolve())+text[end:];h.compile_source(instrumented,observed.with_suffix('.ly'),observed,converted);assert h.equal_midi(base.with_suffix('.midi'),observed.with_suffix('.midi'));streams,identities,anchors=read_staff_export(tsv);selected={k:e for k,e in streams.items() if identities[k]['staff_id']==work['score_staff_id']};assert selected;notes=[e for events in selected.values() for e in events if e['kind']=='note'];raw_data.append(dict(opus=opus,mode=mode,source_contexts=streams,identities=identities,zero_duration_layout_anchors=anchors));midi=mido.MidiFile(base.with_suffix('.midi'));tracks=[]
   for i,t in enumerate(midi.tracks):tracks.append(dict(track=i,names=[msg.name for msg in t if msg.type=='track_name'],played_attacks=sum(msg.type=='note_on' and msg.velocity>0 for msg in t)))
   record=dict(mode=mode,baseline_path=str(base.with_suffix('.midi').relative_to(ROOT)),baseline_sha256=sha(base.with_suffix('.midi')),observer_midi_exact=True,trace_path=str(tsv.relative_to(ROOT)),trace_sha256=sha(tsv),source_contexts=len(streams),principal_context_ids=list(selected),principal_written_notes=len(notes),principal_grace_notes=sum(e['is_grace'] for e in notes),principal_tie_markers=sum(e['kind']=='tie' for events in selected.values() for e in events),midi_tracks=tracks);mode_results.append(record);print(opus,mode,'notes',len(notes),'graces',record['principal_grace_notes'],'ties',record['principal_tie_markers'],flush=True)
  results.append(dict(opus=opus,canonical_candidate_work=work['canonical_candidate_work'],explicit_principal_staff=work['score_staff_id'],files=files,modes=mode_results,training_ready=False))
 raw=folder/'all-source-contexts.json.gz';raw.write_bytes(gzip.compress(json.dumps(raw_data,separators=(',',':')).encode(),mtime=0));report=dict(protocol_sha256=sha(pp),works=results,raw_path=str(raw.relative_to(ROOT)),raw_sha256=sha(raw),original_files_verified=20,models_queried=0,optimizer_updates=0,training_ready=False,installed=False)
 (ROOT/'training/reports/principal-execution-v162.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
