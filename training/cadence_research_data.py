"""NC-SA personal-research data only. Explicit voice candidate, never chord top notes."""
import csv,hashlib,json,subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path
from .single_note_training import samples
from .tokenizer import tid

REVISION='5337257a5318711e6302cfe85c3f1a6ade3c6271'
CADENCES=('PAC','IAC','HC','DC','EC')
PHRASES=('{','}','}{')

def read(path):return list(csv.DictReader(path.open(),delimiter='\t'))
def number(value):return float(Fraction(value))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def target_labels(labels,mc,onset):
    found=[r for r in labels if r['mc']==mc and abs(number(r['mc_onset'])-onset)<1e-7]
    c={r['cadence'] for r in found if r['cadence']};p={r['phraseend'] for r in found if r['phraseend']}
    return [CADENCES.index(next(iter(c))) if len(c)==1 and next(iter(c)) in CADENCES else -100,
            PHRASES.index(next(iter(p))) if len(p)==1 and next(iter(p)) in PHRASES else -100]


def extract(notes,measures,labels,song):
    bars={r['mc']:r for r in measures};boundaries=set();positions=[];previous_meter=None
    for mc,m in bars.items():
        try:start=number(m['quarterbeats']);end=start+number(m['duration_qb'])
        except ValueError:continue
        n,d=map(int,m['timesig'].split('/'))
        if not 1<=n<=16 or d not in (2,4,8,16):boundaries.update((start,end));continue
        if m['timesig']!=previous_meter:boundaries.add(start);previous_meter=m['timesig']
        if m['repeats'] or m['next'] not in (str(int(mc)+1),''):
            boundaries.update((start,end))
        positions.append((start,end,mc,n,d))
    blocked={r['mc'] for r in notes if r['staff']=='1' and r['voice']=='1' and r.get('tied')}
    for a,b,mc,_,_ in positions:
        if mc in blocked:boundaries.update((a,b))
    source=[];dropped=Counter();locations={}
    for r in notes:
        if r['staff']!='1' or r['voice']!='1':continue
        if r['mc'] in blocked:dropped['measure_with_ties']+=1;continue
        try:start=number(r['quarterbeats']);duration=number(r['duration_qb'])
        except ValueError:dropped['unknown_position']+=1;continue
        if abs(number(bars[r['mc']]['quarterbeats'])+4*number(r['mc_onset'])-start)>1e-5:
            raise ValueError('Source note absolute/local position mismatch')
        if r.get('tied') or r.get('gracenote') or not 0<duration<=4:
            boundaries.update((start,start+max(0,duration)));dropped['tie_grace_or_duration']+=1;continue
        if not any(a<=start+1e-7 and start+duration<=b+1e-7 and mc==r['mc'] for a,b,mc,_,_ in positions):
            boundaries.update((start,start+duration));dropped['cross_measure_or_unsupported']+=1;continue
        source.append(dict(pitch=int(r['midi']),start_beat=start,duration_beats=duration,velocity=80))
        locations[start]=(r['mc'],number(r['mc_onset']),number(r['mn_onset']))
    result=[]
    for row in samples(source,song,program=0,context_notes=64,boundaries=boundaries,trim_context=True):
        observed=[]
        for onset in row['source_context_onsets']:
            mc,within,logical=locations[onset];bar=bars[mc];n,d=map(int,bar['timesig'].split('/'))
            # mn_onset is the logical metric position, whereas mc_onset is encoded-measure position.
            phase=round(logical*96)
            if not 0<=phase<768:raise ValueError('Invalid observed beat phase')
            observed.append([(n-1)*4+(2,4,8,16).index(d)+1,phase])
        row['observed_timing']=observed
        mc,within,_=locations[row['source_target_start']]
        row['cadence_targets']=target_labels(labels,mc,within)
        row['source_mc']=mc
        n,d=map(int,bars[mc]['timesig'].split('/'));row['tokens'][4]=tid(f'METER_{n}_{d}')
        result.append(row)
    return result,dict(dropped)


def prepare(root,out):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    if subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()!=REVISION:raise ValueError('Wrong revision')
    movements=sorted((root/'notes').glob('*.notes.tsv'));groups=sorted({p.name.split('-')[0] for p in movements})
    split={g:'test' if i%6==0 else 'validation' if i%6==1 else 'train' for i,g in enumerate(groups)}
    rows={s:[] for s in ('train','validation','test')};works=[]
    for path in movements:
        name=path.name.removesuffix('.notes.tsv');group=name.split('-')[0];mp=root/'measures'/(name+'.measures.tsv');hp=root/'harmonies'/(name+'.harmonies.tsv')
        items,dropped=extract(read(path),read(mp),read(hp),name);rows[split[group]].extend(items)
        works.append(dict(movement=name,composition=group,split=split[group],samples=len(items),dropped=dropped,
                          notes_sha256=digest(path),measures_sha256=digest(mp),harmonies_sha256=digest(hp)))
    if any(not r for r in rows.values()):raise ValueError('Empty split')
    out.mkdir(parents=True,exist_ok=True);files={}
    for s,items in rows.items():
        p=out/(s+'.jsonl');p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in items));files[p.name]=digest(p)
    report=dict(dataset='mozart-cadence-personal-research-v8',license='CC-BY-NC-SA-4.0',revision=REVISION,
                use_scope='User confirmed temporary personal noncommercial experiment; keep separate from commercial candidates',
                citation='Hentschel, Neuwirth & Rohrmeier (2021), doi:10.5334/tismir.63',
                sample_counts={s:len(r) for s,r in rows.items()},composition_splits=split,files=files,works=works,
                label_counts={s:dict(cadence=sum(r['cadence_targets'][0]!=-100 for r in items),phrase=sum(r['cadence_targets'][1]!=-100 for r in items)) for s,items in rows.items()},
                limitations=['Staff1 voice1 is a candidate, not verified melodic role','Drop entire overlapping chord components, never top-note selection',
                             'Ties/grace/cross-bar sustains excluded; repeat/meter resets; unknown positions excluded',
                             'Only exactly coinciding human annotation positions supervise auxiliary outputs; blanks unknown, not negatives',
                             'No dynamics supervision; no commercial or musical-quality certification'],installed_in_desktop=False)
    (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    r=prepare(a.repository,a.output);print(json.dumps({k:r[k] for k in ('sample_counts','label_counts','composition_splits')},indent=2))
