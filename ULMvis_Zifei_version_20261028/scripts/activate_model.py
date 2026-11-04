"""Copy a validated result into initial viewer assets; never overwrites existing assets."""
from pathlib import Path
import argparse,json,shutil
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--model',type=Path,required=True);a=p.parse_args()
root=a.root.resolve();model=a.model.resolve()
report=json.loads((model/'reconstruction_report.json').read_text(encoding='utf-8'))
if not all(report['validation'].values()):raise ValueError('模型检查未通过')
target=root/'assets/vessel'
if target.exists():raise FileExistsError('已有初始模型，请保留旧结果，或在界面重建后自动切换')
for name in ('vessel_surface.npz','overlay_segments.npz','reconstruction_report.json'):
    if not (model/name).is_file():raise FileNotFoundError(name)
shutil.copytree(model,target)
print('Initial model ready:',target)
