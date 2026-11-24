"""Verified research-only recovery of previously exposed horn collection."""
import gzip,json
from .studio_task_learning import sha

def admit_horn(root):
 folder=root/'training/research-archives/studio-horn-spans-v251';path=folder/'candidates.json.gz';r=json.loads((root/'training/reports/studio-horn-spans-v251.json').read_text());vp=root/'training/reports/studio-horn-spans-v251-verification.json';v=json.loads(vp.read_text());assert v['complete'] and v['research_training_admitted'];assert sha(path)==r['candidate_sha256']==v['candidate_sha256'];assert sha(root/'training/reports/studio-horn-spans-v251.json')==v['report_sha256'];lines=json.loads(gzip.decompress(path.read_bytes()));assert sum(len(l['targets']) for l in lines)==11304;assert all(l['split']=='train_candidate' and l['source_edition_license']=='CC-BY-SA-3.0' for l in lines);return lines
