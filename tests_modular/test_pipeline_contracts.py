"""Lossless storage, invalid-gap boundaries and portable configuration contracts."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from ulmvis.app.config import preset,validate,load_config,PRESETS
from ulmvis.data.mat_reader import parse_cells
from ulmvis.data.normalize import normalize_track
from ulmvis.data.quality import validate_track
from ulmvis.data.dataset import save_dataset,load_dataset
from ulmvis.flow.build_paths import build_paths
from ulmvis.analysis.support import support_scores,partitions,DEFAULT
from ulmvis.common.io import write_json


def test_dataset_retains_mixed_precision_empty_invalid_and_all_source_ids(tmp_path,cells,source):
    cells[0,0][1,0]=np.nan
    raw=parse_cells(cells,source,max_tracks=4,max_points=100,strategy="first",seed=1)
    tracks=tuple(validate_track(normalize_track(t),max_time_gap_s=.01)[0] for t in raw.tracks)
    write_json(tmp_path/"config.json",preset())
    write_json(tmp_path/"audit.json",{})
    save_dataset(tmp_path,tracks,provenance={"fixture":True})
    restored=load_dataset(tmp_path)
    for a,b in zip(tracks,restored,strict=True):
        for f in fields(a):
            x,y=getattr(a,f.name),getattr(b,f.name)
            if isinstance(x,np.ndarray):
                assert x.dtype==y.dtype
                np.testing.assert_array_equal(x,y)
                assert not y.flags.writeable
            else:assert x==y
    with (tmp_path/"tracks.npz").open("ab") as stream:stream.write(b"changed")
    with pytest.raises(ValueError,match="checksum"):load_dataset(tmp_path)


def test_path_builder_keeps_gap_and_display_jump_disconnected(source):
    cell=np.empty((1,1),object)
    # raw z,x,y,ms; one invalid time gap and one explicit display jump
    cell[0,0]=np.array([[0,0,0,0],[0,.01,0,1],[0,.02,0,100],[0,.03,0,101],[0,1,0,102],[0,1.01,0,103]])
    raw=parse_cells(cell,source,max_tracks=1,max_points=100,strategy="first",seed=0).tracks[0]
    track=validate_track(normalize_track(raw),max_time_gap_s=.01)[0]
    bank,records,rejections=build_paths((track,),max_edge_length_mm=.15)
    assert bank.offsets.tolist()==[0,2,4,6]
    assert len(rejections["cut_edges"])==1
    assert [(r["row_first_zero_based"],r["row_last_zero_based"]) for r in records]==[(0,1),(2,3),(4,5)]
    np.testing.assert_allclose(bank.V_total_representative,10,atol=1e-12)


def test_support_counts_distinct_tracks_not_duplicate_samples():
    rng=np.random.default_rng(3)
    xyz=rng.normal(0,.005,(80,3));before=xyz.copy()
    one,meta=support_scores(xyz,np.ones(80,int),np.ones(80),np.zeros(80,bool),DEFAULT)
    many,_=support_scores(xyz,np.arange(80),np.ones(80),np.zeros(80,bool),DEFAULT)
    assert meta["neighbor_cap_fraction"]==1
    assert np.all(one["radius_neighbor_count"]==80)
    assert np.all(one["unique_track_count_lower_bound"]==1)
    assert np.all(many["unique_track_count_lower_bound"]==64)
    assert np.all(one["support_score"]<many["support_score"])
    assert not partitions(one,DEFAULT).any()
    np.testing.assert_array_equal(xyz,before)


@pytest.mark.parametrize("name",PRESETS)
def test_complete_presets_validate_and_roundtrip_from_different_cwd(tmp_path,monkeypatch,name):
    config=preset(name)
    validate(config)
    path=tmp_path/"preset.json"
    write_json(path,config)
    elsewhere=tmp_path/"elsewhere";elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    actual=load_config("preset.json",root=tmp_path)
    assert actual.values==config
    assert actual.path("scene")==tmp_path/"outputs/ulmvis/scene"


@pytest.mark.parametrize("section,key,value",[("data","max_tracks",True),("flow","fps",0),
    ("flow","fade_fraction",.8),("flow","tail_samples",9),("viewer","view","unknown"),
    ("export","frame_count",-1),("paths","scene","../outside"),("paths","scene","C:/private/place")])
def test_invalid_config_fails_before_processing(section,key,value):
    cfg=preset();cfg[section][key]=value
    with pytest.raises((ValueError,TypeError)):validate(cfg)


@pytest.mark.parametrize("tool",["preprocess","analyse","flow","viewer","export"])
def test_each_tool_help_is_independent_and_headless(tool):
    code=f"from ulmvis.app.cli import run; import sys\ntry: run('{tool}', ['--help'])\nexcept SystemExit as e: assert e.code==0\nassert not any(m.startswith(('PySide6','pyvista','vtk','scipy')) for m in sys.modules)"
    result=subprocess.run([sys.executable,"-B","-c",code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_public_core_imports_no_graphics_or_legacy():
    code="import ulmvis.data.dataset,ulmvis.analysis.support,ulmvis.flow.simulation,ulmvis.spatial.controller,ulmvis.app.config; import sys; assert not any(m.startswith(('PySide6','pyvista','vtk','experiments','ulm_viz')) for m in sys.modules)"
    result=subprocess.run([sys.executable,"-B","-c",code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
