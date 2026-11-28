"""TRAIN-only input/label ambiguity before a first-target fit gate is declared."""
import gzip,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.direct_anchor_v374 import initial_views,oracle
R=ROOT/'training/reports'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 path=ROOT/'training/research-archives/repeat-trajectories-v371/rows.json.gz';p=json.loads((R/'repeat-trajectories-v371-preparation.json').read_text());assert sha(path)==p['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));views,f=initial_views(rows);result,unambiguous=oracle(views,f);out=dict(complete=True,optimizer_updates=0,date='2026-11-28',source_sha256=sha(path),helper_sha256=sha(ROOT/'training/direct_anchor_v374.py'),implementation_sha256=sha(Path(__file__)),views=len(views),by_length=result,unambiguous_L16_exit=sum(j in unambiguous and v['length']==16 and v['kind']=='repeat_exit' for j,v in enumerate(views)),unambiguous_L16_continue=sum(j in unambiguous and v['length']==16 and v['kind']=='repeat_continue' for j,v in enumerate(views)),scope='Exact modelinput bytes inclobservedprogress, labelmultisets. Diagnosticceilingnotdeployedlookup. No newlabels/testselection/NNupdates. Shortobservationsmayhaveconflictingactualsuccessors.',installed=False);(R/'anchor-identifiability-v374.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
