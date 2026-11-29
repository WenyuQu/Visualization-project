"""Verify isolated imports, local scientific assets and first/last playback frames."""
from bootstrap import ROOT, DEPENDENCIES
import sys
import json
import importlib
import importlib.metadata as metadata
from pathlib import Path
import numpy as np
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

def main():
    installed={canonicalize_name(d.metadata['Name']):d for d in metadata.distributions(path=[str(DEPENDENCIES)])}
    missing=[]
    for name,dist in installed.items():
        for spec in dist.requires or []:
            req=Requirement(spec)
            if req.marker and not req.marker.evaluate({'extra':''}):continue
            key=canonicalize_name(req.name)
            if key not in installed or not req.specifier.contains(installed[key].version):
                missing.append(f'{name}: {req}')
    assert not missing, missing
    imports={}
    for name in ['numpy','scipy','skimage','plotly','PySide6','pyvista','pyvistaqt','vtk','ulmvis.app.viewer','ulmvis.app.reconstruction_view']:
        module=importlib.import_module(name)
        path=Path(module.__file__).resolve()
        assert path.is_relative_to(ROOT),f'External import: {name}: {path}'
        imports[name]=str(path.relative_to(ROOT))
    assert Path(sys.executable).resolve().is_relative_to(ROOT/'runtime')
    assert all(Path(p).resolve().is_relative_to(ROOT) for p in sys.path if p), sys.path
    from ulmvis.data.scene_assets import SceneAssets
    assets=SceneAssets(ROOT/'outputs/ulmvis/scene', root=ROOT)
    try:
        frame_count=len(assets.cache.records)
        first=assets.cache.get_frame(0)
        last=assets.cache.get_frame(frame_count-1)
        assert frame_count==450
        assert first.frame.positions_mm.shape[1]==3
        assert last.frame.t_sim_s>first.frame.t_sim_s
    finally:
        assets.close()
    with np.load(ROOT/'assets/vessel/vessel_surface.npz',allow_pickle=False) as data:
        v,f=data['vertices_xyz_mm'],data['triangles']
        assert np.isfinite(v).all() and f.min()>=0 and f.max()<len(v)
        mesh_vertices=len(v)
    mats=sorted((ROOT/'tracks').glob('tracks_*.mat'))
    assert len(mats)==15
    result={'passed':True,'isolated_python':True,'imports':imports,'missing_dependencies':missing,
            'playback_frames':frame_count,'mesh_vertices':mesh_vertices,'mat_files':len(mats),
            'runtime_executable':str(sys.executable),'tested_root':str(ROOT),
            'cross_machine_gui_tested':False}
    (ROOT/'package_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
