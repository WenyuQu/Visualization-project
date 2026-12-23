"""Explicit source handoff policy shared by audit, packaging and CI checks."""
from pathlib import Path

ROOT_FILES={"README.md","CONTRIBUTING.md","pyproject.toml",".gitignore","MANIFEST.in"}
TREES=("src/ulmvis/","configs/ulmvis/","tests_modular/",".github/","requirements/")
JERMAN_DIR = "reconstruction/jerman_vesselvio"
JERMAN_FILES = {
    ".gitattributes", "README.md", "SOURCES.md", "SHA256SUMS.txt", "requirements.txt",
    "reconstruct.py", "examples/make_demo.py", "third_party/VesselVio/LICENSE",
}
DOCS={"architecture.md","developer_guide.md","dataset_guide.md","rendering_guide.md","scientific_scope.md",
      "licensing.md","codebase_inventory.md","codebase_inventory.json","legacy_experiments.md","regression_results.md",
      "github_handoff.md","github_file_audit.md","assets/ATTRIBUTION.md","assets/stable_global.png","assets/stable_closeup.png"}
# 中文说明：仅加入可共享的 macOS 文档；机器路径、日志及媒体仍由原排除规则保留在本地。
DOCS.update({"macos_guide.md", "macos_validation.md"})
DOCS.update({"fittedflow_guide.md", "app_guide.md"})
SCRIPTS={"assemble_desktop.py","audit_release.py","check_package.py","release_policy.py","validate_modular_gui.py","validate_modular_regression.py"}
DENIED_SUFFIXES={".pyc",".pyo",".npz",".npy",".mat",".zip",".mp4",".h5",".hdf5",".vtu",".vtp",".log",".crdownload",".pem",".key",".pfx"}


RAT_BRAIN_DIR = Path("rendering/rat_brain_viewer")
RAT_BRAIN_ENTRIES = {".gitignore", "README.md", "START_VIEWER.cmd", "START_CLOSEUP.cmd", "README.txt", "build_windows.py", "requirements-win-py314.txt"}
RAT_BRAIN_TESTS = {"test_selection.py", "test_bead_gpu.py", "test_layer_gpu.py"}
RAT_BRAIN_SOURCE_SUFFIXES = {".py", ".cpp", ".h", ".hlsl"}


# The Windows app is a versioned source snapshot. Runtime libraries ship only as release assets.
WINDOWS_APP = Path("apps/ULM_App2.2")
WINDOWS_APP_FILES = {
    "AUTO_TOUR.md",
    "DIRECTION_MAPS.md",
    "MEASUREMENT.md",
    "PLANAR.md",
    "reconstruction/plugins/README.md",
    "VERSION.txt",
    "rendering/rat_brain_viewer/app/build_studio.cmd",
    "rendering/rat_brain_viewer/app/build_styles.cmd",
    ".gitattributes",
    "README.md",
    "README.txt",
    "START_ULM_APP.cmd",
    "pyproject.toml",
    "run_tests.py",
    "reconstruction/jerman_vesselvio/.gitattributes",
    "reconstruction/jerman_vesselvio/README.md",
    "reconstruction/jerman_vesselvio/SHA256SUMS.txt",
    "reconstruction/jerman_vesselvio/SOURCES.md",
    "reconstruction/jerman_vesselvio/requirements.txt",
    "reconstruction/jerman_vesselvio/third_party/VesselVio/LICENSE",
    "rendering/rat_brain_viewer/app/dataset_spec.json",
    "rendering/refrence_v1/COMPARE_REFERENCE_V1.cmd",
    "rendering/refrence_v1/EXPORT_REFERENCE_V1.cmd",
    "rendering/refrence_v1/README_REFERENCE_V1.md",
    "src/ulmvis/fittedflow/resources/appearance.json",
    "src/ulmvis/fittedflow/resources/houdini_camera.json",
    "src/ulmvis/fittedflow/resources/reference_recipe.json",
    "src/ulmvis/presets/depth.json",
    "src/ulmvis/presets/export.json",
    "src/ulmvis/presets/flow.json",
    "src/ulmvis/presets/presentation.json",
    "src/ulmvis/presets/scientific.json",
    "src/ulmvis/presets/stable.json",
}


def windows_app_source(path: Path) -> bool:
    relative = path.relative_to(WINDOWS_APP)
    if relative.parts[:1] == ("tests",):
        return len(relative.parts) == 2 and relative.name.startswith("test_") and relative.suffix == ".py"
    if relative.as_posix() in WINDOWS_APP_FILES:
        return True
    if any(part.startswith(".") or part in {"runtime", "workspace", "cache", "build"} for part in relative.parts):
        return False
    return relative.parts[:1] in {("src",), ("rendering",), ("reconstruction",)} and relative.suffix in RAT_BRAIN_SOURCE_SUFFIXES


def candidate(relative:str)->bool:
    p=Path(relative)
    if p.suffix.lower() in DENIED_SUFFIXES or "__pycache__" in p.parts or any(part.endswith(".egg-info") for part in p.parts):return False
    if p.is_relative_to(WINDOWS_APP):
        return windows_app_source(p)
    if relative.startswith(JERMAN_DIR + "/"):
        name = relative[len(JERMAN_DIR) + 1:]
        return name in JERMAN_FILES or (
            p.suffix == ".py" and name.rpartition("/")[0] in {"core", "third_party/VesselVio/library"}
        )
    if p.parent == RAT_BRAIN_DIR:
        return p.name in RAT_BRAIN_ENTRIES
    if p.parent == RAT_BRAIN_DIR / "tests":
        return p.name in RAT_BRAIN_TESTS
    if p.parent == RAT_BRAIN_DIR / "app":
        return p.name == "dataset_spec.json" or p.suffix in RAT_BRAIN_SOURCE_SUFFIXES
    if relative in ROOT_FILES:return True
    if relative.startswith(TREES):return True
    if relative.startswith("docs/") and relative[5:] in DOCS:return True
    return relative.startswith("scripts/") and relative[8:] in SCRIPTS


def candidates(root:Path)->list[Path]:
    paths=[root/name for name in ROOT_FILES if (root/name).is_file()]
    for tree in ("src/ulmvis","configs/ulmvis","tests_modular",".github","requirements","docs","scripts",JERMAN_DIR):
        paths.extend(p for p in (root/tree).rglob("*") if p.is_file() and candidate(p.relative_to(root).as_posix()))
    paths.extend(p for p in (root / WINDOWS_APP).rglob("*") if p.is_file() and candidate(p.relative_to(root).as_posix()))
    viewer = root / RAT_BRAIN_DIR
    paths.extend(viewer / name for name in RAT_BRAIN_ENTRIES if (viewer / name).is_file())
    paths.extend(p for p in (viewer / "app").glob("*") if p.is_file() and candidate(p.relative_to(root).as_posix()))
    paths.extend(viewer / "tests" / name for name in RAT_BRAIN_TESTS if (viewer / "tests" / name).is_file())
    return sorted(set(paths))
