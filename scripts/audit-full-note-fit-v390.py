"""Read-only fitted-model analysis; used TRAIN positions are not fresh held-out music."""
import collections,gzip,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial389',ROOT/'scripts/train-full-melody-v389.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)

def evaluate(model,features,y,rows,seen):
 model.eval();torch.set_num_threads(4);values={key:[] for key in ('pitch','duration_given_true_pitch','gap_given_true_pitch_duration','raw_pitch_duration_gap_exact','full_objective')}
 with torch.inference_mode():
  for start in range(0,len(rows),97):
   f={k:x[start:start+97] for k,x in features.items()};target=y[start:start+97];h=model.encode(**f);last=f['pitch'][torch.arange(len(h)),f['lengths']-1];pitch=model.pitch_logits(h,last);_,dur,gap,interval=model.heads(h,target[:,0],target[:,1]);pred=pitch.argmax(1);pd=dur.argmax(1);pg=gap.argmax(1);joint=(pred==target[:,0])&(pd==target[:,1])&(pg==target[:,2]);c=h+model.next_pitch(pred);free_d=model.duration(c.tanh()).argmax(1);free_w=model.wait((c+model.duration_emb(free_d)).tanh()).argmax(1);assert torch.equal(joint,(pred==target[:,0])&(free_d==target[:,1])&(free_w==target[:,2]))
   def nll(z,t):return torch.logsumexp(z,1)-z.gather(1,t[:,None])[:,0]
   v=dict(pitch=pred==target[:,0],duration_given_true_pitch=pd==target[:,1],gap_given_true_pitch_duration=pg==target[:,2],raw_pitch_duration_gap_exact=joint,full_objective=nll(pitch,target[:,0])+.25*(nll(dur,target[:,1])+nll(gap,target[:,2])+nll(interval,target[:,3])))
   for key,x in v.items():values[key].extend(x.tolist())
 cohorts=dict(all=list(range(len(rows))),longer_than16=[j for j,r in enumerate(rows) if r['observed_note_count']>16],new_branch_exposed=sorted(seen),unexposed_to_new_branch=[j for j in range(len(rows)) if j not in seen])
 for kind in ('background','repeat_exit','repeat_continue'):cohorts[kind]=[j for j,r in enumerate(rows) if r['kind']==kind]
 for group in sorted({r['group'] for r in rows}):cohorts['group/'+group]=[j for j,r in enumerate(rows) if r['group']==group]
 return {cohort:dict(n=len(ids),**{key:(sum(data[j] for j in ids)/len(ids) if key=='full_objective' else sum(data[j] for j in ids)) for key,data in values.items()}) for cohort,ids in cohorts.items()}

def main():
 torch.set_num_threads(4)
 proof=json.loads((n.R/'full-melody-v389-verification.json').read_text());assert proof['complete'];vocab=json.loads((n.p.p.n.e.DATA/'train-vocabulary.json').read_text());data=ROOT/'training/research-archives/instrumental-history-v388/rows.json.gz';protocol=json.loads((n.R/'full-melody-v389-protocol.json').read_text());assert n.sha(data)==protocol['melody_data_sha256'];rows=json.loads(gzip.decompress(data.read_bytes()));bank={};y=None
 for window in (16,64):bank[window],y=n.melody_features(rows,vocab,window)
 baselines={}
 for field,column,classes in [('pitch',0,None),('duration',1,vocab['duration_quarters']),('gap',2,vocab['wait_quarters'])]:
  counts=collections.Counter(y[:,column].tolist());modal,count=counts.most_common(1)[0];baselines[field]=dict(modal_class=modal,modal_value=modal if classes is None else classes[modal],correct_without_context=count,n=len(rows),class_counts={str(k):v for k,v in sorted(counts.items())})
 draws=json.loads(gzip.decompress((n.A/'draws.json.gz').read_bytes()));results=[]
 for seed in (17,29):
  seen={j for batch in draws[str(seed)]['melody'] for j in batch}
  for arm in ('parent','control','long'):
   report=json.loads((n.R/(f'history-window-v383-long-{seed}.json' if arm=='parent' else f'full-melody-v389-{arm}-{seed}.json')).read_text());path=(n.PARENT if arm=='parent' else n.A)/report['archive'];assert n.sha(path)==report['archive_sha256']
   with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
   model=n.make(vocab,state,seed,64);result={str(w):evaluate(model,bank[w],y,rows,seen) for w in (16,64)};results.append(dict(seed=seed,arm=arm,weights_archive_sha256=report['archive_sha256'],by_input_window=result));print('FULL_NOTE_FIT',seed,arm,{w:z['all'] for w,z in result.items()},flush=True)
 n.write(n.R/'full-note-fit-v390-audit.json',dict(complete=True,optimizer_updates=0,implementation_sha256=n.sha(Path(__file__)),training_verification_sha256=n.sha(n.R/'full-melody-v389-verification.json'),source_queries=6*2*19783,majority_class_baselines=baselines,raw_full_note_joint_checked_against_free_argmax=True,results=results,scope='AllusedTRAINsourcepositions,notfreshheldout. Unexposedmeansonlythisnew25-targetbranch;mainshortrehearsal/parentsmayhavealreadyseentheposition. Duration/gapindividualcountsareteacherconditioned;jointexactvalidatedagainstfreefactorizedgreedy,pitch/duration/gaponly,velocitynotmodeled. Sameweights16/64ablationisdiagnosticnotanothertrainedarmoracceptancegate. NoStudio.',installed=False,musicality_verified=False))
if __name__=='__main__':main()
