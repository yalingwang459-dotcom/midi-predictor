"""Small listen-first package: no installers, reference recording or model weights."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parent.parent
source=ROOT/'desktop/examples/rnb-preview'
files={'先读说明.txt':source/'README.md','技术记录/render-report.json':source/'render-report.json',
       '技术记录/GENERALUSER-LICENSE.txt':ROOT/'public/soundfonts/GENERALUSER-LICENSE.txt',
       '技术记录/GENERALUSER-SOURCE.json':ROOT/'public/soundfonts/GENERALUSER-SOURCE.json'}
for label,seed in [('A',47),('B',101)]:
    files[f'候选{label}.mp3']=source/f'candidate-{seed}.mp3'
    files[f'可编辑工程/候选{label}.json']=source/f'candidate-{seed}.json'
    files[f'可编辑工程/候选{label}-多轨.mid']=source/f'candidate-{seed}.mid'
    files[f'技术记录/候选{label}-生成记录.json']=source/f'candidate-{seed}-report.json'
output=ROOT/'desktop/updates/rnb-16bars-preview.zip'
with ZipFile(output,'w',ZIP_DEFLATED) as archive:
    for name,path in files.items():archive.write(path,'16小节试听/'+name)
with ZipFile(output) as archive:
    for name,path in files.items():assert archive.read('16小节试听/'+name)==path.read_bytes()
print(output.name,output.stat().st_size,'bytes;',len(files),'files verified')
