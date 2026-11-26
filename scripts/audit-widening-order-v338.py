"""Concrete old-order counterexample and repaired order-invariance witness."""
import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1]
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-canonical-wide-v338.py')
s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
def main():
    parent,initial=s.initial_state(17);ordered=dict(sorted(initial.items()));reverse=dict(reversed(list(ordered.items())))
    old=s.t.widen(ordered,17);old_reverse=s.t.widen(reverse,17)
    legacy_delta={k:float((v-old_reverse[k]).abs().max()) for k,v in old.items() if not torch.equal(v,old_reverse[k])}
    fixed=s.canonical_widen(ordered,17);fixed_reverse=s.canonical_widen(reverse,17)
    assert legacy_delta and all(torch.equal(v,fixed_reverse[k]) for k,v in fixed.items())
    report=dict(complete=True,seed=17,optimizer_updates=0,parent_archive_sha256=parent['archive_sha256'],legacy_implementation_sha256=s.t.b.t.role.sha(ROOT/'training/wide_note_model_v336.py'),
        corrected_implementation_sha256=s.t.b.t.role.sha(ROOT/'training/canonical_widen_v338.py'),legacy_changes_when_only_map_order_changes=legacy_delta,
        corrected_initial_state_bit_equal_under_reversed_map_order=True,scope='Same parameter names/values and RNG seed; only dict insertion order differs. No claim original unrecorded legacy initialization can be recovered. Original final artifacts are preserved.',installed=False)
    s.t.b.t.role.write(s.R/'wide-notes-v336-initial-order-issue.json',report);print(len(legacy_delta),'legacy parameter tensors change; canonical equal')
if __name__=='__main__':main()
