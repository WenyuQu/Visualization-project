# Merge notes (8 Nov 2026)

The team's separate parts were combined into one project layout so they can be
installed and tested together. For reconstruction, only Rongxi's version is used.

## New layout

```
src/ulmvis/            the main ulmvis package (unchanged)
reconstruction/        Rongxi's reconstruction scripts (4 Nov version, unchanged)
tests_modular/         main package tests + Rongxi's reconstruction tests
bubble-flow-viewer/    Lily's viewer (latest version, with flow cloud)
```

Removed:
- `ULMvis_Zifei_version_20261028/` (not used)
- `ULMvis_Reconstruction_NoScale_NoCap_20261104/` (moved to `reconstruction/`)
- `ULMvis_Reconstruction_Rongxi_version_NoCap_20261104.zip` (a copy of that folder)
- `web/` (an older copy of Lily's viewer, without the flow cloud)

## Changes

1. **One `ulmvis` package.** Rongxi's folder had its own `src/ulmvis/data`, which
   clashed with the main package's name. Its code was identical to the main
   package's data modules (only comments differed), so it was dropped. His scripts
   now use the main package.
2. **Reconstruction in `reconstruction/`**, with an English `README.md`. The scripts
   themselves are byte-for-byte Rongxi's.
3. **Dependencies.** New extra `reconstruction` (scikit-image, pyvista, vtk) in
   `pyproject.toml`. scikit-image 0.26 has Python 3.14 wheels, so the whole
   project can use Python 3.14. Lily's `requirements.txt` and README now use the same
   versions and Python as `requirements/windows-py314.lock`.
4. **Tests and CI.** Rongxi's tests moved to `tests_modular/` (paths updated). CI
   also runs Lily's data tests. Result: 160 passed (main package 149 + reconstruction 11),
   plus Lily's 18 data tests.
5. **Checked together:** the `full-space` stage ran end to end on small synthetic
   track files using the main package's MAT reader and produced a vessel surface.
   The `continuous` and `tubular` stages and all Qt windows were not run (no PyVista
   or display in the test environment).
6. `/assets/` added to `.gitignore`.

## Still to do

- Rongxi: rerun `run_reconstruction.py` on Python 3.14 and compare with his
  `reference_run/` numbers (his were verified on Python 3.12).
- Everyone: install with the Windows lock on Python 3.14 and open both apps once.
- The reconstruction output (`vessels.vtp`, `tubular_vessels.vtp`) is not shown in any
  app yet. Lily's viewer could load it as the vessel layer.
- There are still two separate desktop apps (`ulm-viewer` and `python -m viewer`).
  Decide whether to keep both.
