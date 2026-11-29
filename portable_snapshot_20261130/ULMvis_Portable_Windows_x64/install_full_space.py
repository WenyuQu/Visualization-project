"""Install validated full-space assets without changing viewer controls or styling."""
from pathlib import Path
import argparse
import json
import shutil
import ast

p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); args=p.parse_args()
root=args.root.resolve()
out=root/'outputs/full_space_20um'
assets=out/'assets'
report=json.loads((assets/'reconstruction_report.json').read_text(encoding='utf-8'))
assert all(report['validation'].values())
assert report['source_files']==15 and report['effective_config']['roi_xyz_mm'] is None
view=root/'src/ulmvis/app/reconstruction_view.py'
original=view.read_text(encoding='utf-8')
updated=original.replace("title = QLabel('血管重建 · 分叉 ROI')", "title = QLabel('血管重建 · 完整空间')")
updated=updated.replace("('tracks','原始轨迹抽样（297 条）',self.track_actor,False)", "('tracks',f\"原始轨迹抽样（{self.report['metrics']['display_sample_tracks']} 条）\",self.track_actor,False)")
updated=updated.replace("\\n与原样例区域相差：0 个体素", "")
updated=updated.replace('沿用已保存的体素索引，未从 MAT 重做体素化。当前仅为样例 ROI，未验证解剖准确性，也不是 AI 模型预测。', '使用全部 15 个 MAT 文件的有效轨迹，从原始坐标重做体素化，覆盖完整数据空间。未验证解剖准确性，也不是 AI 模型预测。')
assert updated!=original and '分叉 ROI' not in updated and '297 条' not in updated
ast.parse(updated)
backup=out/'original_backup'
backup.mkdir(exist_ok=True)
if not (backup/'vessel').exists(): shutil.copytree(root/'assets/vessel',backup/'vessel')
if not (backup/'reconstruction_view.py').exists(): shutil.copy2(view,backup/'reconstruction_view.py')
readme=root/'使用说明.txt'
if not (backup/readme.name).exists(): shutil.copy2(readme,backup/readme.name)
for name in ['vessel_surface.npz','overlay_segments.npz','reconstruction_report.json']:
    shutil.copy2(assets/name,root/'assets/vessel'/name)
view.write_text(updated,encoding='utf-8')
text=readme.read_text(encoding='utf-8')
text=text.replace('血管页显示已经计算的分叉 ROI，使用 15 份来源文件的轨迹体素索引。','血管页显示全部 15 个 MAT 文件有效轨迹覆盖范围内的重建结果，已从原始坐标重新体素化；20 μm 网格及原分割参数保持不变。')
text=text.replace('Lee 骨架、EDT、Marching Cubes','Lee 骨架、Marching Cubes')
text=text.replace('血管页没有任意新 MAT 导入或重新建模按钮，不是全脑重建，也不是经过训练的 AI 预测。','血管页没有任意新 MAT 导入或重新建模按钮；结果覆盖数据空间，不代表已经验证的完整解剖结构，也不是经过训练的 AI 预测。')
text=text.replace('这份运行包不包含完整原接口对接包；从头重做血管计算仍需原接口规范与体素索引。','完整计算脚本：rebuild_full_space.py、full_space_core.py。计算记录位于 outputs/full_space_20um；旧局部模型和界面文件保存在该目录的 original_backup。重新使用脚本时必须指定 --root 为本包路径；已有中间结果会被复用，输入发生变化时会拒绝继续。')
readme.write_text(text,encoding='utf-8')
print(json.dumps(dict(installed=True,backup=str(backup),metrics=report['metrics']),ensure_ascii=False))
