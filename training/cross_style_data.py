"""Frozen three-repertoire personal-research pilot. No genre labels enter model input."""
import bisect,hashlib,json,re,unicodedata,warnings,zipfile,subprocess
import music21
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from music21 import converter,note,chord,meter,stream,bar,repeat,tempo
from .single_note_training import samples
from .midi_data import read_midi
from .tokenizer import tid

POP_REVISION='d83e6edba6872a704f5d3b8b32f5cb540088dae6'

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def title_key(text):return re.sub(r'\W+','',unicodedata.normalize('NFKC',text).casefold())
def rank(text):return hashlib.sha256(text.encode()).hexdigest()
def cap(rows,maximum=128):
    if len(rows)<=maximum:return rows
    return [rows[round(i*(len(rows)-1)/(maximum-1))] for i in range(maximum)]

def fingerprint(notes):
    ns=sorted(notes,key=lambda n:(n['start_beat'],n['pitch']))
    if not ns:return ''
    origin=ns[0]['start_beat'];pitch=ns[0]['pitch']
    value=[(n['pitch']-pitch,round(n['start_beat']-origin,5),round(n['duration_beats'],5)) for n in ns]
    return rank(json.dumps(value,separators=(',',':')))

def chord_members(notes):
    bad=set();group=[];end=-1
    def flush():
        if len(group)>1:bad.update((n['start_beat'],n['pitch']) for n in group)
    for n in sorted(notes,key=lambda n:(n['start_beat'],n['pitch'])):
        if group and n['start_beat']>=end-1e-5:flush();group=[];end=-1
        group.append(n);end=max(end,n['start_beat']+n['duration_beats'])
    flush();return bad

def make_rows(notes,timing,boundaries,ident,maximum=128,*,reject_quantized_overlap=True):
    bad=chord_members(notes);clean=[];dropped=Counter();boundaries=set(boundaries)
    for n in notes:
        if (n['start_beat'],n['pitch']) in bad or not 0<n['duration_beats']<=4:
            boundaries.update((n['start_beat'],n['start_beat']+n['duration_beats']));dropped['polyphony_or_duration']+=1
        else:clean.append(n)
    rows=[]
    for r in samples(clean,ident,program=0,context_notes=64,boundaries=boundaries,trim_context=True,reject_quantized_overlap=reject_quantized_overlap):
        conditions=[timing(t) for t in r['source_context_onsets']]
        if any(c is None for c in conditions):dropped['unknown_observed_meter']+=1;continue
        r['observed_timing']=conditions
        meter_id=conditions[-1][0];n=(meter_id-1)//4+1;d=(2,4,8,16)[(meter_id-1)%4]
        r['tokens'][4]=tid(f'METER_{n}_{d}')
        rows.append(r)
    return (rows if maximum is None else cap(rows,maximum)),dict(dropped)

def score_material(score,part_index=0,*,strict_metric_bars=True):
    part=score.parts[part_index];bars=[];boundaries=set()
    for m in part.getElementsByClass(stream.Measure):
        ts=m.timeSignature or m.getContextByClass(meter.TimeSignature)
        a=float(m.offset);b=a+float(m.duration.quarterLength)
        if ts is None or ts.numerator>16 or ts.denominator not in (2,4,8,16):
            boundaries.update((a,b));continue
        # ABC split/irregular bars can have neither a complete bar span nor
        # explicit pickup/end padding. Their phase is not established.
        accounted=float(m.duration.quarterLength)+float(m.paddingLeft)+float(m.paddingRight)
        if strict_metric_bars and abs(accounted-float(ts.barDuration.quarterLength))>1e-6:
            boundaries.update((a,b));continue
        bars.append((a,b,ts.numerator,ts.denominator,float(m.paddingLeft)))
        if m.timeSignature is not None:boundaries.add(a)
        if any(isinstance(x,(bar.Repeat,repeat.RepeatExpression,tempo.MetronomeMark)) for x in m.recurse()):boundaries.update((a,b))
    if not bars:raise ValueError('No source meter')
    starts=[b[0] for b in bars]
    def timing(t):
        i=bisect.bisect_right(starts,t)-1
        if i<0:return None
        a,b,n,d,padding=bars[i]
        if t>=b-1e-7:return None
        return [(n-1)*4+(2,4,8,16).index(d)+1,round((t-a+padding)*24)%(n*96//d)]
    notes=[]
    for obj in part.stripTies(inPlace=False).flatten().notes:
        duration=float(obj.duration.quarterLength)
        if obj.duration.isGrace or duration<=0:continue
        pitches=[obj.pitch.midi] if isinstance(obj,note.Note) else [p.midi for p in obj.pitches] if isinstance(obj,chord.Chord) else []
        for pitch in pitches:notes.append(dict(pitch=pitch,start_beat=float(obj.offset),duration_beats=duration,velocity=80))
    return notes,timing,boundaries

def midi_material(path):
    song=read_midi(path);melody=[t for t in song['tracks'] if t['name']=='MELODY' and not t['is_drum']]
    if len(melody)!=1:raise ValueError('Require exactly one explicit MELODY track')
    meters=song['meters'];anchors=[t for t,_ in meters]
    def timing(t):
        i=bisect.bisect_right(anchors,t)-1
        if i<0:return None
        a,(n,d)=meters[i]
        if n>16 or d not in (2,4,8,16):return None
        return [(n-1)*4+(2,4,8,16).index(d)+1,round((t-a)*24)%(n*96//d)]
    return [{**n,'velocity':80} for n in melody[0]['notes']],timing,[t for t,_ in meters[1:]]+[t for t,_ in song['tempos'][1:]]

def pop_index(path):
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as z:
        strings=[]
        if 'xl/sharedStrings.xml' in z.namelist():strings=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        table=[]
        for row in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//s:row',ns):
            values=[]
            for c in row:
                text=c.findtext('s:v',default='',namespaces=ns)
                values.append(strings[int(text)] if c.get('t')=='s' else ''.join(x.text or '' for x in c.findall('.//s:t',ns)) if c.get('t')=='inlineStr' else text)
            table.append(values)
    return [dict(zip(table[0],r)) for r in table[1:]]

def assign_new(candidates):
    ordered=sorted(candidates,key=lambda c:rank(c['composition_id']))
    if len(ordered)<50:raise ValueError('Need50eligible distinct work groups per new repertoire')
    for i,c in enumerate(ordered[:50]):c['split']='test' if i<20 else 'validation' if i<30 else 'train'
    return ordered[:50]

def prepare(pop_root,folk_root,quartets,old_quartets,mozart,out):
    if out.exists() and any(out.iterdir()):raise ValueError('Output not empty')
    if subprocess.check_output(['git','-C',str(pop_root),'rev-parse','HEAD'],text=True).strip()!=POP_REVISION:raise ValueError('Unreviewed POP909 revision')
    if music21.__version__!='9.7.1':raise ValueError('Unreviewed music21 corpus version')
    if not (pop_root/'LICENSE').read_text().startswith('MIT License'):raise ValueError('Unexpected repository license notice')
    corpus=[];rejected=[];seen_fingerprints=set()
    # POP909 canonical arrangement only; all IDs with the same normalized title are reserved together.
    groups={}
    for row in pop_index(pop_root/'POP909/index.xlsx'):
        if row.get('song_id') and row.get('name'):groups.setdefault(title_key(row['name']),[]).append(row)
    eligible=[]
    for name,versions in sorted(groups.items(),key=lambda item:rank('pop:'+item[0])):
        row=sorted(versions,key=lambda r:r['song_id'])[0];ident=str(row['song_id']).zfill(3);path=pop_root/'POP909'/ident/(ident+'.mid')
        try:
            notes,timing,bounds=midi_material(path);fp=fingerprint(notes)
            rs,dropped=make_rows(notes,timing,bounds,'pop:'+ident)
            if len(rs)<16 or fp in seen_fingerprints:raise ValueError('Too few clean samples or duplicate melody')
            seen_fingerprints.add(fp)
            eligible.append(dict(composition_id='pop:'+name,song_id='pop:'+ident,style='pop_song',domain='pop_song',rows=rs,title=row['name'],artist=row.get('artist'),
                                 source=str(path),source_sha256=digest(path),melody_fingerprint=fp,reserved_ids=[r['song_id'] for r in versions],dropped=dropped,
                                 role='Explicit MELODY track',style_evidence='POP909 corpus-level pop-song designation; no R&B subgenre claim'))
        except Exception as exc:rejected.append(dict(source=str(path),reason=f'{type(exc).__name__}: {exc}'))
        if len(eligible)==50:break
    corpus.extend(assign_new(eligible))
    # Only the two declared source ABC books are scanned. Group duplicate tune titles and transpositions.
    eligible=[];titles=set()
    for path in [folk_root/'0001-0050.abc',folk_root/'0051-0100.abc']:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');opus=converter.parse(str(path),format='abc',forceSource=True)
        for score in opus.scores:
            name=score.metadata.title or '';key=title_key(name);ident=str(score.metadata.number)
            if key in titles:continue
            try:
                if len(score.parts)!=1:raise ValueError('Not a single-part source tune')
                notes,timing,bounds=score_material(score);fp=fingerprint(notes)
                rs,dropped=make_rows(notes,timing,bounds,'folk:'+ident)
                if len(rs)<16 or fp in seen_fingerprints:raise ValueError('Too few clean samples or duplicate melody')
                titles.add(key);seen_fingerprints.add(fp)
                eligible.append(dict(composition_id='folk:'+key,song_id='folk:'+ident,style='traditional_tune',domain='traditional_tune',rows=rs,title=name,
                                     source=str(path),source_sha256=digest(path),source_tune_number=ident,melody_fingerprint=fp,dropped=dropped,
                                     role='Only notated part',style_evidence="O'Neill traditional tune collection, not inferred pop/R&B/jazz tags"))
            except Exception as exc:rejected.append(dict(source=str(path),tune=ident,reason=f'{type(exc).__name__}: {exc}'))
    corpus.extend(assign_new(eligible))
    # Preserve the existing entire-sonata Mozart partitions. Do not retrain on old held-out sonatas.
    manifest=json.loads((mozart/'manifest.json').read_text());work_meta={w['movement']:w for w in manifest['works']}
    for split in ('train','validation','test'):
        path=mozart/(split+'.jsonl')
        if digest(path)!=manifest['files'][path.name]:raise ValueError('Mozart data changed')
        pieces={}
        for line in path.open():
            r=json.loads(line);pieces.setdefault(r['song_id'],[]).append(r)
        for ident,rs in pieces.items():
            group=ident.split('-')[0]
            corpus.append(dict(composition_id='mozart:'+group,song_id='mozart:'+ident,style='classical',domain='classical_piano',split=split,rows=cap(rs),title=ident,
                               source='DCMLab/mozart_piano_sonatas',source_sha256=work_meta[ident]['notes_sha256'],role='Staff1voice1 candidate; not verified lead',
                               style_evidence='Mozart sonata corpus; personal NC-SA research only'))
    # Cross-composer classical test excludes every work from original11score training/validation/test corpus.
    excluded={r['work_id'] for r in json.loads((old_quartets/'converted.json').read_text())['scores']}
    info=json.loads((quartets/'converted.json').read_text())
    for entry in info['scores']:
        if entry['work_id'] in excluded:continue
        path=quartets/entry['file']
        if digest(path)!=entry['sha256']:raise ValueError('Quartet score changed')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');score=converter.parse(str(path),forceSource=True)
        if len(score.parts)!=4:raise ValueError('Wrong quartet part count')
        notes,timing,bounds=score_material(score,0);rs,dropped=make_rows(notes,timing,bounds,'quartet:'+entry['id'])
        if len(rs)<16:continue
        corpus.append(dict(composition_id='quartet:'+entry['work_id'],song_id='quartet:'+entry['id'],style='classical',domain='classical_quartet',split='test',rows=rs,title=entry['work_id'],
                           source=str(path),source_sha256=digest(path),role='Violin I staff candidate, not independently verified lead',dropped=dropped,
                           style_evidence='OpenScore string quartet repertoire; these external works were previously inspected, not an untouched benchmark'))
    output_rows={s:[] for s in ('train','validation','test')};works=[];partitions={}
    for c in corpus:
        group=c['composition_id'];split=c['split']
        if group in partitions and partitions[group]!=split:raise ValueError('Composition leakage')
        partitions[group]=split
        for r in c['rows']:
            r.update(song_id=c['song_id'],composition_id=group,style=c['style'],domain=c['domain'])
            r.pop('phrase_distance',None);r.pop('cadence_targets',None)
            output_rows[split].append(r)
        works.append({**{k:v for k,v in c.items() if k!='rows'},'samples':len(c['rows'])})
    if any({r['style'] for r in rs}!={'classical','pop_song','traditional_tune'} for rs in output_rows.values()):raise ValueError('Missing repertoire in a split')
    out.mkdir(parents=True,exist_ok=True);files={}
    for split,rs in output_rows.items():
        path=out/(split+'.jsonl');path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rs));files[path.name]=digest(path)
    report=dict(dataset='cross-style-personal-v11',license='Mixed-source personal noncommercial research; not commercially cleared',
                files=files,sample_counts={s:len(rs) for s,rs in output_rows.items()},
                style_counts={s:dict(Counter(r['style'] for r in rs)) for s,rs in output_rows.items()},works=works,rejected=rejected,
                selection='Frozen before model inference; max128evenly spaced targets per work/movement; title/work groups fixed; POP canonical version only',
                split_scope='Same-sonata movements preserved; new pop/tune groups20test/10validation/20train per repertoire',
                provenance=dict(pop_revision=POP_REVISION,pop_readme_sha256=digest(pop_root/'README.md'),pop_license_sha256=digest(pop_root/'LICENSE'),
                                folk_music21_version='9.7.1',folk_corpus_license_sha256=digest(folk_root.parent/'license.txt'),
                                quartet_revision=info['commit'],mozart_parent_manifest_sha256=digest(mozart/'manifest.json')),
                limitations=['Coarse corpus-level repertoires, not exhaustive genre/subgenre labels','Jazz and R&B not covered',
                             'Prior classical holdouts were inspected in previous research; not an untouched universal benchmark',
                             'POP repository MIT notice covers software; underlying song rights are not automatically commercially cleared',
                             "music21 corpus is distributed with encoder permissions but has per-source restrictions; no blanket commercial clearance",
                             'Title/full-melody fingerprint grouping cannot guarantee all aliases/partial quotations are detected',
                             'Score/MIDI quarter grids and metadata used; no future chord/key/phrase inputs; no performed-beat alignment certification',
                             'No exact style labels are supplied as model input; fixed source validation/test groups stay separate'],
                installed_in_desktop=False,music_quality_verified=False)
    (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pop',type=Path,required=True);p.add_argument('--folk',type=Path,required=True);p.add_argument('--quartets',type=Path,required=True);p.add_argument('--old-quartets',type=Path,required=True);p.add_argument('--mozart',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=prepare(a.pop,a.folk,a.quartets,a.old_quartets,a.mozart,a.out);print(json.dumps(r['style_counts'],indent=2))
