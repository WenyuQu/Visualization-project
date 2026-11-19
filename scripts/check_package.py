"""Check acyclic imports, optional dependencies, shipped configs and local links."""
from __future__ import annotations
import ast
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from release_policy import candidates

ROOT=Path(__file__).resolve().parents[1]


def check()->dict:
    from ulmvis.app.config import validate,PRESETS,preset
    graph={};external=set()
    for path in (ROOT/"src/ulmvis").rglob("*.py"):
        relative=path.relative_to(ROOT/"src").with_suffix("").parts
        name=".".join(relative[:-1] if relative[-1]=="__init__" else relative)
        package=name if path.name=="__init__.py" else name.rsplit(".",1)[0]
        edges=set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            modules=[]
            if isinstance(node,ast.Import):modules=[n.name for n in node.names]
            if isinstance(node,ast.ImportFrom):
                modules=[importlib.util.resolve_name("."*node.level+(node.module or ""),package) if node.level else node.module or ""]
            for module in modules:
                assert not module.startswith(("experiments","ulm_viz")),(name,module)
                if module.startswith("ulmvis."):
                    edges.add(module)
                    if name.split(".")[1] in ("data","analysis","flow","spatial","common","fittedflow"):
                        assert module.split(".")[1] not in ("app","rendering","export"),(name,module)
                else:
                    external.add(module.split(".")[0])
                    if name.split(".")[1:2] and name.split(".")[1] in ("data","analysis","flow","spatial","common","fittedflow"):
                        assert not module.startswith(("pyvista","vtk","PySide6","PyQt","PIL")),(name,module)
        graph[name]=edges
    for path in (ROOT/"tests_modular").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            modules=[]
            if isinstance(node,ast.Import):modules=[n.name for n in node.names]
            if isinstance(node,ast.ImportFrom):modules=[node.module or ""]
            for module in modules:
                assert not module.startswith(("experiments","ulm_viz")),(str(path.relative_to(ROOT)),module)
    done=set()
    def visit(name,stack):
        assert name not in stack,f"Import cycle: {stack+[name]}"
        if name in done:return
        for edge in graph.get(name,()):visit(edge,stack+[name])
        done.add(name)
    for name in graph:visit(name,[])
    for name in PRESETS:
        value=json.loads((ROOT/"configs/ulmvis"/(name+".json")).read_text(encoding="utf-8"))
        validate(value)
        assert value==preset(name),f"Source/installed preset mismatch: {name}"
    candidate_set={p.resolve() for p in candidates(ROOT)}
    links=0
    for path in candidates(ROOT):
        if path.suffix==".md":
            text=path.read_text(encoding="utf-8-sig")
            for destination in re.findall(r"\]\(([^)]+)\)",text):
                if destination.startswith(("https://","http://","#","mailto:")):continue
                target=(path.parent/destination.split("#")[0]).resolve()
                assert target.is_file(),f"Broken link in {path.relative_to(ROOT)}: {destination}"
                assert target in candidate_set,f"Link to excluded workspace content: {path.relative_to(ROOT)} -> {destination}"
                links+=1
    print(json.dumps({"modules":len(graph),"acyclic":True,"headless_boundaries":True,"presets":len(PRESETS),"local_links":links,"external_import_roots":sorted(external)}))
    return {"modules":len(graph),"local_links":links}


if __name__=="__main__":check()
