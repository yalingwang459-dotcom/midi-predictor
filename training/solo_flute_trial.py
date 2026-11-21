"""Hash-verified solo candidate admission; no new holdout or production license claim."""
import gzip,json
from .studio_task_learning import sha

def admit_solo(root):
 folder=root/'training/research-archives/studio-solo-flute-v239';cp=folder/'candidates.json.gz';report=json.loads((root/'training/reports/studio-solo-flute-v239.json').read_text());verification=root/'training/reports/studio-solo-flute-v239-verification.json';v=json.loads(verification.read_text());admission=json.loads((root/'training/reports/studio-solo-flute-v240-admission.json').read_text());assert admission['research_training_admitted'] and sha(cp)==report['candidate_sha256']==admission['candidate_sha256'];assert sha(verification)==admission['verification_sha256'];assert v['adjacent_source_targets_independently_verified']==913 and v['source_raw_ties_absent_in_selected_streams'];rows=json.loads(gzip.decompress(cp.read_bytes()));assert len(rows)==9 and sum(len(l['targets']) for l in rows)==913;assert {l['group'] for l in rows}==set(admission['whole_work_groups']);assert all(l['split']=='train_candidate' and 'ShareAlike' in l['source_edition_license'] for l in rows);return rows
