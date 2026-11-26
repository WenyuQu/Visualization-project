# Vessel reconstruction (Rongxi's version, 4 Nov 2026)

Builds a vessel model from tracked microbubbles in three stages:
MAT tracks → density segmentation (`full-space`) → connected network (`continuous`)
→ tubular model with no scaling and no radius cap (`tubular`).
The scripts are unchanged from Rongxi's version; see `README_zh.md` for his full
notes in Chinese.

The [Jerman (Wenyu) reconstruction](jerman_vesselvio/README.md) accepts 3D microbubble tracks and exports a segmented lumen, centerlines, a vascular graph, and apparent branch diameters. Its installation instructions use a dedicated Python 3.12 environment.

## Install

From the repository root, in the project's Python 3.14 environment:

```bash
pip install -c requirements/windows-py314.lock -e ".[reconstruction,dev]"
```

The scripts read MAT files with the main `ulmvis` package (`src/ulmvis/data`),
so the project must be installed first (the `-e .` above).

## Run

Put 1 to 16 track files in `<workspace>/tracks/` (at least 4 for the default
seed settings), then:

```bash
python reconstruction/run_reconstruction.py --root <workspace>
python reconstruction/run_reconstruction.py --root <workspace> --stage full-space   # one stage only
```

Outputs go to `<workspace>/outputs/full_space_20um/` and
`<workspace>/outputs/no_scale_no_cap/assets/` (`vessels.vtp`, `tubular_vessels.vtp`, `.stl`).
Each run needs a new workspace or empty output folders; existing results are not overwritten.

## Tests

`tests_modular/test_reconstruction_core.py`, `test_continuity.py` and `test_tubular.py`
(run with `python -m pytest` from the repository root).
