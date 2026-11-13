#!/usr/bin/env python3
"""Exercise real research candidate batches, without optimizer updates."""
import copy,gzip,hashlib,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.attack_candidate_batch import candidate_batch
from training.typed_attack_model import TypedAttackModel,masked_attack_loss

def fingerprint(model):
 h=hashlib.sha256()
 for key,t in model.state_dict().items():h.update(key.encode());h.update(t.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def main():
 torch.set_num_threads(1);torch.manual_seed(17)
 raw=(ROOT/'training/research-archives/attack-examples-v166/candidates.json.gz').read_bytes();integration=json.loads((ROOT/'training/reports/attack-integration-v167.json').read_text());assert hashlib.sha256(raw).hexdigest()==integration['source_candidate_sha256'];rows=json.loads(gzip.decompress(raw))['rows'];b=candidate_batch(rows,integration['durations'],integration['waits']);model=TypedAttackModel(len(integration['durations']),len(integration['waits']));initial=fingerprint(model);z=model(b)
 for head in z:head.retain_grad()
 loss=masked_attack_loss(z,b);assert torch.isfinite(loss);loss.backward()
 assert torch.count_nonzero(z[3].grad[~b['label_mask'][:,3]])==0
 assert torch.count_nonzero(z[3].grad[b['label_mask'][:,3]])>0
 core_grad=float(model.rnn.weight_ih_l0.grad.norm());assert core_grad>0;assert initial==fingerprint(model)
 continuation_grad=float(model.role.weight.grad[2].norm());assert continuation_grad>0
 # Only visible tensors are read by forward; no gold labels or mask dependency.
 other=copy.deepcopy(b);other['labels'].fill_(0);other['label_mask'].fill_(False)
 with torch.no_grad():
  modified=model(other)
  assert all(torch.equal(a.detach(),c) for a,c in zip(z,modified))
  single_checks=0
  for i in (0,1,30,300,850):
   one=candidate_batch([rows[i]],integration['durations'],integration['waits']);single=model(one)
   assert all(torch.allclose(a[i],c[0],atol=1e-6,rtol=1e-6) for a,c in zip(z,single));single_checks+=1
 assert initial==fingerprint(model)
 report=dict(seed=17,source_candidate_sha256=hashlib.sha256(raw).hexdigest(),model='TypedAttackModel: existing25input48hidden1layerGRU harness,7role embeddings,relative255pitch head',parameters=sum(p.numel() for p in model.parameters()),parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),rows=851,head_shapes=[list(h.shape) for h in z],finite_preflight_loss=float(loss.detach()),core_gradient_norm=core_grad,continuation_embedding_gradient_norm=continuation_grad,unknown_wait_gradient_zero=True,known_wait_gradient_nonzero=True,label_mutation_logits_exact=True,single_vs_padded_batch_checks=single_checks,initial_and_final_state_sha256=initial,weights_unchanged=True,model_forward_calls=7,backward_calls=1,optimizer_updates=0,training_ready=False,installed=False,limits='Randomly initialized interface harness, not trained replacement or matched ablation. No quality/latency claim or source admission. No checkpoint transfer, rollout, causal clock model integration or canonical/split clearance yet.')
 (ROOT/'training/reports/typed-attack-model-v168.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
