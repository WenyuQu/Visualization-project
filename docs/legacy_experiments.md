# Historical experiment index

Original directories, source/configuration, caches, reports and media remain in the maintainer workspace. They are excluded from the stable wheel and default GitHub candidate files. The raw source baseline and old README/architecture are recoverable in the D9-P baseline backup. These entries are a reproducibility index, not claims that all historical scientific objectives were achieved.

| Stage / local directory | Purpose and dependencies | Configuration / entry | Status |
|---|---|---|---|
| A–F, D6/D7: `src/ulm_viz` | Original data, measured replay, local velocity-field augmentation and cached Viewer; NumPy/SciPy/YAML, optional VTK/Qt/video | `configs/*.yaml`; `python -m ulm_viz --help` | Preserved implementation and regression. Ordinary legacy Viewer still AugOff. D7 visual target unmet. |
| D7-H: `experiments/d7h` | Frozen geometry/guard ablation; old numerical model and held-out Tracks | local config/README; `python experiments/d7h_run.py` | Protocol and partial experimental results retained; required original A/B/C suite was incomplete. |
| D8-P: `experiments/d8p` | Path-constrained time-dependent field PoC; original source/model caches | local config/README; `python experiments/d8p_run.py` | Implementation validated; real mode had no complete supported paths. Not a stable production flow mode. |
| D8-V: `experiments/d8v` | Track-supported time-independent representative flow | `experiments/d8v/config.json`; `python experiments/d8v_run.py --help` | Stable path/allocation/motion extracted; original data/render/report scripts retained. |
| D8-R: `experiments/d8r` | Point rendering and effects comparisons | run-frozen config; `python experiments/d8r_run.py --help` | Research renderer and ablations retained; native transparency limitations remain. |
| B/C Viewer: `experiments/d8r_viewer` | Full 450-frame read-only cached playback | run `viewer_config.json`; `python experiments/d8r_viewer_run.py --help` | Original cache schema supported explicitly by new adapter; worker/playback logic reused. |
| D8-R2: `experiments/d8r2` | Support-aware decluttering, colour and layer comparisons | run `d8r2_config.json`; `python experiments/d8r2_run.py --help` | Stable E/F layer appearance/support extracted; original experiments retained. |
| D8-R3: `experiments/d8r3` | Depth A/B/C/D and spatial controls | run `d8r3_config.json`; `python experiments/d8r3_run.py --help` | Independent baseline; same-environment new/old pixel and scientific regression recorded. |

Some legacy preparation/report scripts bind historical output paths and require the complete maintainer workspace. Their source/tests remain runnable there; they are not advertised as portable standalone developer commands. The new `ulm-*` tools are the supported independent interfaces. Existing run directories must be supplied explicitly; missing assets produce errors, not silent regeneration.

No legacy algorithm/config/cache was deleted or silently rewritten. Original scientific limitations and negative results remain in their original reports. See the [inventory](codebase_inventory.md) and [regression results](regression_results.md) for exact extraction and current validation scope.
