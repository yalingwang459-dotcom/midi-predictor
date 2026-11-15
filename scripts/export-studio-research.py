import hashlib,json,sys
from pathlib import Path
import torch
from safetensors.torch import save_file
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from training.observed_attack_progress import ObservedProgressModel
from training.visible_current_note import VisibleCurrentModel
v=json.loads((root/'training/reports/observed-progress-v191-protocol.json').read_text());profiles={}
for seed in (17,29):
 for kind,folder,arm,width in [('control','observed-progress-v191','control',36),('progress','observed-progress-v191','observed_count',36),('aba','aba-replay-v189','aba_replay',35)]:
  key=f'research-{kind}-{seed}';source=root/f'training/research-archives/{folder}/{arm}-{seed}-2304.pt';saved=torch.load(source,weights_only=True)
  model=ObservedProgressModel(len(v['durations']),len(v['waits']),len(v['deltas']),kind=='progress') if width==36 else VisibleCurrentModel(len(v['durations']),len(v['waits']),len(v['deltas']),True)
  model.load_state_dict(saved['model'],strict=True);dest=root/f'training/weights/studio-research/{key}.safetensors';save_file({k:t.contiguous() for k,t in saved['model'].items()},str(dest))
  profiles[key]=dict(file=dest.name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),stage=191 if width==36 else 189,seed=seed,kind=kind,input_width=width,trained_steps=2304,parameters=sum(t.numel() for t in model.parameters()))
manifest=dict(version=1,default='research-control-17',durations=v['durations'],waits=v['waits'],deltas=v['deltas'],profiles=profiles,scope='Four-work research checkpoints for manual inspection; cycling/musicity unresolved. All profiles use raw argmax. Velocity copied from last input, not learned.')
p=root/'training/weights/studio-research/manifest.json';p.write_text(json.dumps(manifest,indent=2)+'\n')
(root/'training/research_model_pins.py').write_text('"""Pinned artifacts for the explicit Studio research inspection bundle."""\nMANIFEST_SHA256='+repr(hashlib.sha256(p.read_bytes()).hexdigest())+'\n')
lines=['#pragma once','// Explicit inspection checkpoints, not quality-certified releases.','namespace studio {','inline bool verifiedResearchModel(const juce::var& m) {','    if(!static_cast<bool>(m["ready"]) || static_cast<int>(m["research_protocol"])!=1 || static_cast<int>(m["trained_steps"])!=2304) return false;','    const auto name=m["model"].toString(), hash=m["sha256"].toString();','    return '+ ' ||\n           '.join(f'(name=="{k}" && hash=="{v["sha256"]}")' for k,v in profiles.items())+';','}', 'inline const char* researchProfile(int id) {','    switch(id) {']
for i,k in enumerate(profiles,3):lines.append(f'        case {i}: return "{k}";')
lines+=['        default: return "";','    }','}','}'];(root/'desktop/src/ResearchModels.h').write_text('\n'.join(lines)+'\n')
print({k:x['sha256'][:8] for k,x in profiles.items()})
