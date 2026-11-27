"""Descriptive proof of model-created24-note runs, not supplied-prefix counts."""
import gzip,hashlib,itertools,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports';A=ROOT/'training/research-archives/added-lengths-v354'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
protocol=R/'macro-native-v325-protocol.json';cases={x['name']:x for x in json.loads(protocol.read_text())['cases']};results=[]
for seed in (17,29):
 reports={arm:json.loads((R/f'added-lengths-v354-{arm}-{seed}.json').read_text()) for arm in ('eight','sparse')};data={}
 for arm,r in reports.items():
  path=A/r['native']['archive'];assert sha(path)==r['native']['sha256'];data[arm]=json.loads(gzip.decompress(path.read_bytes()))
 for arm,policies in data.items():
  for policy,rows in policies.items():
   maximum=0;failures=[]
   for row in rows:
    pitches=[x['on']['pitch'] for x in row['pairs']];assert len(pitches)==24;longest=max(len(list(g)) for _,g in itertools.groupby(pitches));maximum=max(maximum,longest)
    if longest>=24:
     other=next(x for x in data['eight'][policy] if x['name']==row['name']);prefix=[x['pitch'] for x in cases[row['name']]['events'][::2]];failures.append(dict(name=row['name'],suite=row['suite'],prefix_pitches=prefix,generated_pitches=pitches,model_created_same_run=24,combined_same_run=(len(prefix)+24 if all(x==pitches[0] for x in prefix) else 24),same_case_eight_control_generated_pitches=[x['on']['pitch'] for x in other['pairs']]))
   results.append(dict(seed=seed,arm=arm,policy=policy,n=len(rows),native_archive_sha256=reports[arm]['native']['sha256'],max_generated_same=maximum,model_created24_failures=failures))
(R/'retained-base-runs-v355-audit.json').write_text(json.dumps(dict(complete=True,optimizer_updates=0,descriptive_post_training=True,implementation_sha256=sha(Path(__file__)),case_protocol_sha256=sha(protocol),results=results,scope='Exhaustive archived ordinary sample/greedy cases for all4v354models. New model notes counted independently of supplied prefix. No training or revised preregistered gates; any such failure rejects musical qualification.',installed=False),indent=2)+'\n')
print([(r['seed'],r['arm'],r['policy'],r['max_generated_same'],len(r['model_created24_failures'])) for r in results])
