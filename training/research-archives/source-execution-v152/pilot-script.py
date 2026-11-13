import sys,importlib.util,json
from pathlib import Path
sys.path.insert(0,'/workspace/midi-predictor')
from training.source_music_slice import scheme_slicer,sliced_voice_expression
R=Path('/workspace/midi-predictor');s=importlib.util.spec_from_file_location('h',R/'scripts/prepare-fresh-evaluation-v112.py');h=importlib.util.module_from_spec(s);s.loader.exec_module(h)
p=json.loads((R/'training/reports/global-traversal-v151.json').read_text());folder=R/'training/research-archives/source-execution-v152';folder.mkdir(exist_ok=True)
for i,roman in [(2,'ii'),(4,'iv'),(6,'vi')]:
 r=p['movements'][i-1];text='\\version "2.24.3"\n'+scheme_slicer()+'\n\\include "'+str(i)+'.ly"\nvoice = '+sliced_voice_expression(roman+'A',r['continuous_traversals'])+'\n\\score { \\new Staff \\voice \\layout {} \\midi {} }\n';h.compile_source(text,folder/f'movement{i}.ly',folder/f'movement{i}',R/'training/source-candidates/form-candidate-v148/original');print(i,flush=True)
