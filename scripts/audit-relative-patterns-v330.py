"""Exploratory raw-rollout pattern audit, no note/model modifications."""
import gzip
import importlib.util
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-relative-readout-v329.py')
t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)

def longest(values,predicate):
    best=current=0;previous=None
    for value in values:
        if predicate(value,previous):current+=1
        else:current=1
        best=max(best,current);previous=value
    return best

def measure(pitches):
    intervals=[b-a for a,b in zip(pitches,pitches[1:])]
    same=max(sum(1 for _ in group) for _,group in __import__('itertools').groupby(pitches))
    best_equal=best_direction=current_equal=current_direction=0
    previous=None
    for value in intervals:
        current_equal=(current_equal+1 if value==previous else 1) if value else 0
        current_direction=(current_direction+1 if previous is not None and value*previous>0 else 1) if value else 0
        best_equal=max(best_equal,current_equal);best_direction=max(best_direction,current_direction);previous=value
    motifs={}
    for period in (3,4):
        starts=[]
        for start in range(len(pitches)-3*period+1):
            pattern=pitches[start:start+period]
            primitive=all(not all(pattern[j]==pattern[j%q] for j in range(period)) for q in range(1,period) if period%q==0)
            if primitive and pitches[start:start+period*3]==pattern*3:starts.append(start)
        motifs[str(period)]=starts
    return dict(longest_same_pitch_notes=same,longest_nonzero_equal_interval_steps=best_equal,
        longest_strict_direction_steps=best_direction,nonzero_equal_interval_7plus=best_equal>=7,
        strict_direction_8plus=best_direction>=8,primitive_pitch_motif_three_repetitions=motifs,
        pitch_span=max(pitches)-min(pitches),unique_pitches=len(set(pitches)))

def main():
    index=json.loads((t.REPORT/'relative-readout-v329-training.json').read_text())
    protocol=dict(date='2026-11-26',scope='Exploratory after v329 training/native evaluation; not a preregistered acceptance metric or musicality verdict. No optimization/output correction. All before/after sampled/greedy outputs included.',
        measurements='Nonzero identical interval >=7 steps (8 notes); strict same-sign direction >=8 steps (9 notes); primitive exact-pitch period3/4 motif repeated3 times. Thresholds flag patterns for inspection; legitimate scales/motifs may qualify.',
        input_reports={item['report']:t.role.sha(t.REPORT/item['report']) for item in index['results']},implementation_sha256=t.role.sha(Path(__file__)),optimizer_updates=0,installed=False)
    t.role.freeze(t.REPORT/'relative-patterns-v330-protocol.json',protocol)
    results=[];trajectories=0
    for item in index['results']:
        report=json.loads((t.REPORT/item['report']).read_text())
        for phase in ('before','after'):
            native=report[phase+'_native'];path=t.ARCHIVE/native['archive'];assert t.role.sha(path)==native['sha256']
            data=json.loads(gzip.decompress(path.read_bytes()))
            for policy,rows in data.items():
                measured=[dict(name=r['name'],suite=r['suite'],**measure([p['on']['pitch'] for p in r['pairs']])) for r in rows]
                summary=dict(n=len(measured),equal_interval_7plus=sum(r['nonzero_equal_interval_7plus'] for r in measured),direction_8plus=sum(r['strict_direction_8plus'] for r in measured),
                    primitive_period3=sum(bool(r['primitive_pitch_motif_three_repetitions']['3']) for r in measured),primitive_period4=sum(bool(r['primitive_pitch_motif_three_repetitions']['4']) for r in measured))
                results.append(dict(label=report['label'],phase=phase,policy=policy,summary=summary,trajectories=measured));trajectories+=len(measured)
                print(report['label'],phase,policy,summary,flush=True)
    assert trajectories==1320
    # Independent window predicates check each threshold against brute-force windows.
    for item in index['results']:
        report=json.loads((t.REPORT/item['report']).read_text())
        for phase in ('before','after'):
            rows=json.loads(gzip.decompress((t.ARCHIVE/report[phase+'_native']['archive']).read_bytes()))
            for trajectories in rows.values():
                for r in trajectories:
                    p=[n['on']['pitch'] for n in r['pairs']];a=measure(p)
                    assert a['nonzero_equal_interval_7plus']==any(len(set(p[j+1]-p[j] for j in range(i,i+7)))==1 and p[i+1]!=p[i] for i in range(len(p)-7))
                    assert a['strict_direction_8plus']==any(all(p[j+1]>p[j] for j in range(i,i+8)) or all(p[j+1]<p[j] for j in range(i,i+8)) for i in range(len(p)-8))
    t.role.write(t.REPORT/'relative-patterns-v330-audit.json',dict(complete=True,optimizer_updates=0,trajectories_checked=1320,independent_window_predicates_verified=True,results=results,installed=False,musicality_verified=False))

if __name__=='__main__':main()
