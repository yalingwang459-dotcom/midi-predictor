"""Independent natural-pair enumeration and native/stepwise prefix influence."""
import json,gzip,sys,hashlib,statistics
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.horn_span_sources import admit_horn
from training.repeat_run_midi_model import RepeatRunMidiModel
from training.midi_observation import runtime_window_notes,midi_note_history
from training.batched_midi_queries import prepare_history

def digest(x,rounded=False):
 a=x.detach().numpy().copy()
 if rounded:a=a.round(6);a[a==0]=0.
 return hashlib.sha256(str(tuple(a.shape)).encode()+a.tobytes()).hexdigest()
def main():
 torch.set_num_threads(1);pp=ROOT/'training/reports/studio-prefix-pairs-v257-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-prefix-pairs-v257.json';r=json.loads(rp.read_text());assert sha(pp)==r['protocol_sha256'];assert sha(ROOT/'training/reports/studio-repeat-run-v255.json')==p['baseline_sha256'];horn=admit_horn(ROOT);v=json.loads((ROOT/'training/reports/studio-repeat-run-v255-protocol.json').read_text())['vocab'];expected=set()
 for a in p['contexts']:
  l=horn[a['source_line_index']];i=a['source_position'];notes,_=runtime_window_notes(l['notes'],i,16,l['meter']);assert notes==a['notes'] and l['meter']==a['meter'] and l['line']==a['line'] and l['study_number']==a['study'];assert i>=15 and len(notes)==16 and len({n['pitch'] for n in notes[-4:]})==1;assert l['targets'][i]['pitch_interval']==a['target_interval'] and a['target_binary']==int(a['target_interval']==0)
 for a in p['contexts']:
  for b in p['contexts']:
   if a['target_binary']!=0 or b['target_binary']!=1 or a['study']!=b['study']:continue
   if a['tail4_input_sha256']==b['tail4_input_sha256'] and a['input_sha256']!=b['input_sha256'] and a['rounded_input_sha256']!=b['rounded_input_sha256']:expected.add((a['index'],b['index']))
 assert expected=={(x['exit_context'],x['continue_context']) for x in p['pairs']};assert len(expected)==r['pairs']==66;context_queries=pairs_verified=0;max_prob_error=0.;max_distance_error=0.
 with torch.inference_mode():
  for run in r['runs']:
   assert sha(ROOT/run['path'])==run['sha256'];assert sha(ROOT/run['trace_path'])==run['trace_sha256'];rows=json.loads(gzip.decompress((ROOT/run['trace_path']).read_bytes()));m=RepeatRunMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),run['arm']=='run_cue');m.load_state_dict(torch.load(ROOT/run['path'],weights_only=False)['model']);m.eval();inputs=[];chains=[];probabilities=[]
   for ctx in p['contexts']:
    h=midi_note_history(ctx['notes'],ctx['meter']);q=prepare_history(h);x=m.embed(q['sequence']).clone();x[-1,31:33]=0;x[-1,33:35]=x.new_tensor(q['visible']);inputs.append(x)
    if run['arm']=='run_cue' and run['seed']==17:assert digest(x)==ctx['input_sha256'] and digest(x,True)==ctx['rounded_input_sha256'] and digest(x[-4:])==ctx['tail4_input_sha256']
    state=x.new_zeros(1,1,m.rnn.hidden_size);chain=[]
    for i,event in enumerate(x):
     _,state=m.rnn(event[None,None],state)
     if i>=11:chain.append(state[-1,0].clone())
    chains.append(chain);_,native=m.cache_init(h);prob=native[0][0].double().softmax(-1);step_prob=m.heads[0](state[-1])[0].double().softmax(-1);error=float((prob-step_prob).abs().max());max_prob_error=max(max_prob_error,error);assert error<2e-5 and int(prob.argmax())==int(step_prob.argmax());probabilities.append(prob);context_queries+=1
   for pair,row in zip(p['pairs'],rows):
    e,c=pair['exit_context'],pair['continue_context'];assert row['pair']==pair['index'] and torch.equal(inputs[e][-4:],inputs[c][-4:]) and not torch.equal(inputs[e][:-4],inputs[c][:-4]);a,b=probabilities[e],probabilities[c];assert abs(float(b[127]-a[127])-row['source_repeat_probability_contrast'])<2e-5;assert row['modal_exit']==int(a.argmax())-127 and row['modal_continue']==int(b.argmax())-127
    target=p['contexts'][e]['target_interval']+127;pref=float(a[target].log()+b[127].log()-b[target].log()-a[127].log());assert abs(pref-row['source_pair_log_preference'])<2e-4
    distances=[float((x-y).norm()) for x,y in zip(chains[e],chains[c])]
    for x,y in zip(distances,row['hidden_distances']):max_distance_error=max(max_distance_error,abs(x-y));assert abs(x-y)<2e-5
    pairs_verified+=1
   s=run['summary'];assert s['pair_count']==len(rows);assert s['positive_source_repeat_contrasts']==sum(x['source_repeat_probability_contrast']>1e-6 for x in rows);assert s['negative_contrasts']==sum(x['source_repeat_probability_contrast'] < -1e-6 for x in rows);assert s['both_source_binary_modes_correct']==sum(x['both_source_binary_modes_correct'] for x in rows);assert s['median_source_repeat_probability_contrast']==statistics.median(x['source_repeat_probability_contrast'] for x in rows)
 out=dict(complete=True,report_sha256=sha(rp),natural_source_contexts_verified=len(p['contexts']),complete_pair_enumeration_verified=len(expected),native_and_stepwise_context_queries=context_queries,pair_effects_reproduced=pairs_verified,maximum_native_stepwise_probability_error=max_prob_error,maximum_hidden_distance_error=max_distance_error,optimizer_updates=0,reserved_model_queries=0,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-prefix-pairs-v257-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
