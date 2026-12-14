# Visualization-project · ULMvis

用于三维超声定位显微成像（ULM）轨迹分析、代表流动画和交互式深度可视化的 Python 项目。桌面窗口支持旋转、缩放、时间轴播放、深度切片、焦点区域，以及 PNG / MP4 导出。

**科学范围：动画由真实轨迹生成，但不是同步实测的 4D 生理血流回放。** 以下提供中文快速启动步骤；后文保留完整英文功能与开发说明。

**三维微泡查看器（Windows x64，Python 3.14.10）** 英文界面可勾选一个或多个轨迹 MAT。五种渲染风格按所选数据生成亮度网格和参考框。Microbubble close-up、Vessel focus 和 Crisp 支持 GPU 加速。[下载 Windows 便携包](https://github.com/WenyuQu/Visualization-project/releases/tag/microbubble-viewer-2026.11.29-gpu-py314) · [当前源码和运行说明](rendering/rat_brain_viewer/README.md) · [早期大鼠脑专版](https://github.com/WenyuQu/Visualization-project/releases/tag/rat-brain-viewer-2026.11.28-py314)

## 网页演示 · Browser demo

[项目演示与离线下载 / Demo and download](https://ulmvis.pages.dev/) · [直接打开 / Open explorer](https://ulmvis.pages.dev/explorer)

无需安装。打开 4D Flow，暂停后点选微泡，再选择 Replay track。网页版内置一组数据。导入自己的 MAT 文件请使用上方的桌面版。

The browser demo includes 58,188 tracks from one rat-brain dataset. Switch to **3D Tracks** to see whole paths or **4D Flow** to follow a single bubble. For offline use, choose **Download offline** on the demo page and open the saved HTML file in a browser.

From a fresh checkout, open `web/explorer/index.html`. With the development dependencies installed, run `python -m pytest tests_modular/test_web_explorer.py` from the repository root. See `web/explorer/README.md` for the data source, conversion steps and rendering tests.

## 中文快速启动

项目需要 **Python 3.14.x**。Windows 11 AMD64 和 macOS 15.7.3 / Apple M4 / 16 GB / 原生 ARM64 Python 3.14.6 已有验证记录。M2 及其他硬件尚未单独实测，不能直接套用 M4 的帧率结果。

在本地目录中克隆项目；代码、数据、文档和输出均放在 iCloud 同步目录之外：

```bash
# 中文说明：克隆仓库后，进入包含 pyproject.toml 的项目根目录。
git clone https://github.com/WenyuQu/Visualization-project.git
cd Visualization-project
```

### macOS

先安装原生 ARM64 Python 3.14，再在仓库根目录执行：

```bash
# 中文说明：确认解释器为 Python 3.14.x、arm64，并创建独立环境。
python3.14 -c 'import platform; print(platform.python_version(), platform.machine())'
python3.14 -m venv .venv-macos
.venv-macos/bin/python -m pip install -c requirements/macos-py314.lock -e ".[viewer,video,dev]"
.venv-macos/bin/python -m pip check
```

从[官方数据集页面](https://zenodo.org/records/10204813)获取 `tracks.zip`，解压后使仓库内存在 `tracks/tracks_001.mat`。原始数据不随仓库提供，也不会自动下载。首次运行推荐使用小规模示例：

```bash
# 中文说明：首次运行依次生成数据、分析结果和动画缓存。
.venv-macos/bin/ulm-preprocess --config configs/ulmvis/macos.example.json
.venv-macos/bin/ulm-analyse --config configs/ulmvis/macos.example.json
.venv-macos/bin/ulm-flow --config configs/ulmvis/macos.example.json

# 中文说明：打开交互窗口；以后使用已有缓存时，直接重复这一条即可。
.venv-macos/bin/ulm-viewer --config configs/ulmvis/macos.example.json --frame 0 --mode C
```

示例选取 5,000 条轨迹，生成最多 100,000 个历史 LOD 点、5,000 个代表流槽位和 90 帧缓存。默认显示仍会进行支持度过滤，实际可见点数可能更少。轨迹限额在完整 MATLAB cell 变量载入后生效。

窗口打开后，点击「播放」或拖动时间轴；可旋转视角，并调整深度模式、焦点与厚度。关闭窗口后，在同一终端导出：

```bash
# 中文说明：图片导出一帧，视频导出已有的 90 帧；自动创建唯一输出目录。
.venv-macos/bin/ulm-export --config configs/ulmvis/macos.example.json --kind png --frame 0 --frames 1 --mode C
.venv-macos/bin/ulm-export --config configs/ulmvis/macos.example.json --kind mp4 --frame 0 --frames 90 --mode C
```

预处理、分析和缓存生成拒绝覆盖已有输出。需要重新生成时，应在本地配置中为各阶段设置新的输出路径。已有数据位于仓库外时，按 [macOS 详细指南](docs/macos_guide.md)使用共同工作区的 `--root`，无需复制原始数据。

### Windows

在仓库根目录的 PowerShell 中运行，并将官方 `tracks.zip` 放在仓库根目录：

```powershell
# 中文说明：创建 Python 3.14 环境，安装 Windows 已验证依赖。
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements/windows-py314.lock -e ".[viewer,video,dev]"
.\.venv\Scripts\python.exe -m pip check

# 中文说明：前三步只需在首次准备场景时执行；以后直接运行 Viewer。
.\.venv\Scripts\ulm-preprocess.exe
.\.venv\Scripts\ulm-analyse.exe
.\.venv\Scripts\ulm-flow.exe
.\.venv\Scripts\ulm-viewer.exe
```

Windows 默认 `stable` 流程只处理 `tracks/tracks_001.mat`，生成 450 帧缓存，需要预留数 GB 本地磁盘空间。[Windows 开发指南](docs/developer_guide.md)提供完整说明。

### 验证与文件范围

macOS 本机已完成 149 项非图形测试、1 项渲染测试、Qt 自动交互、10 万 / 100 万历史点静态绘制及 PNG / MP4 导出，详见 [macOS 验证记录](docs/macos_validation.md)。图形窗口需要已登录的桌面会话；不需要 CUDA 或 NVIDIA 显卡。

本仓库包含源码、配置、测试、依赖约束、文档和带来源说明的效果图。原始 MAT、虚拟环境、缓存、视频及个人配置保留在本地。软件许可证状态与科学限制见本文末尾及[许可说明](docs/licensing.md)。

## English overview

Modular Python tools for 3D ultrasound localisation microscopy trajectories, deterministic representative-flow animation and interactive depth-aware point rendering. The stable preset preserves the validated D8-R3 appearance and motion.

![Stable depth slab](docs/assets/stable_global.png)

Historical positions and synthetic representative-flow particles from Chavignon et al.'s rat-brain dataset; **not synchronized measured 4D flow**. [Image attribution](docs/assets/ATTRIBUTION.md).

## Capabilities

- Audited MATLAB cell loading with source IDs, units and invalid-gap preservation.
- Guide paths, arc length, trajectory-derived speeds and support-aware layers.
- Deterministic particles with separate simulation/display time and instance-safe tails.
- Four persistent Gaussian layers, fixed physical colours, Depth Slab and Focus + Context.
- PySide6/PyVistaQt Viewer with bounded read-only caching, camera and timeline controls.
- Streaming PNG/MP4 export with configuration, camera and reproducibility manifests.

## Install

Validated on **Windows 11 AMD64 with CPython 3.14.0** and **macOS 15.7.3 ARM64 (Apple M4) with CPython 3.14.6**, using NumPy 2.5.3, SciPy 1.18.1, PyVista 0.49.0, VTK 9.7.1 and PySide6 Essentials 6.12.0. Other platform/hardware combinations are not yet validated. Exact version pins are in `requirements/`.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip install -e ".[viewer,video,dev]"
.\.venv\Scripts\python.exe -m pytest tests_modular
```

Core installation needs only NumPy/SciPy. Rendering, Qt, video and tests are optional extras. See the [Windows developer guide](docs/developer_guide.md) or [macOS guide](docs/macos_guide.md) for pinned installation and workspace usage.

On macOS, run from the local checkout with a native ARM64 Python 3.14 interpreter:

```bash
# 中文说明：新建项目专用虚拟环境，使用本机验证过的依赖版本。
python3.14 -m venv .venv-macos
.venv-macos/bin/python -m pip install -c requirements/macos-py314.lock -e ".[viewer,video,dev]"
.venv-macos/bin/python -m pip check
```

The [macOS guide](docs/macos_guide.md) includes a real-data example for an existing local `tracks/` directory. The [macOS validation record](docs/macos_validation.md) covers 150 tests, native Qt interaction, 100,000/1,000,000-point static rendering and PNG/MP4 export on the tested M4 machine. This is local validation; CI remains Windows-only.

## Quick start and demo

**Start window (all steps in one app).** Install with the reconstruction extra too
(`pip install -e ".[viewer,video,reconstruction,dev]"`) and set up Wenyu's `.venv314` once
(see the [app guide](docs/app_guide.md)), then run `ulm-app`. Pick 1–168 track files and press
**Reconstruct and render**. Progress bars show each stage. When it finishes, the viewer opens with
Wenyu's reconstructed vessels around the measured bubbles, played with the rat-brain viewer's method. Runs are saved in `<workspace>/runs/` and can be reopened or continued from
**Previous runs**. See the [app guide](docs/app_guide.md).

The individual commands below do the same steps one at a time.


Obtain `tracks.zip` from the [official dataset page](https://zenodo.org/records/10204813) and place it in the project root. No data is bundled or downloaded automatically. The stable pipeline processes **only `tracks/tracks_001.mat`**, loading the complete MATLAB cell variable before applying parsing limits. Allow several GB of disk space for the 450-frame cache.

```powershell
.\.venv\Scripts\ulm-preprocess.exe
.\.venv\Scripts\ulm-analyse.exe
.\.venv\Scripts\ulm-flow.exe
.\.venv\Scripts\ulm-viewer.exe
.\.venv\Scripts\ulm-export.exe --frame 225 --mode C --output outputs/still
.\.venv\Scripts\ulm-export.exe --preset export --output outputs/movie
```

The first three commands prepare data offline. Viewer/export read verified existing snapshots. Existing outputs are never silently overwritten. Wheel installations require `--root <workspace>`; editable installations infer the checkout root. Paths do not depend on the shell's current directory. Every command provides independent `--help` and `--save-config`.

| Command | Function | Modules |
|---|---|---|
| `ulm-app` | Start window: select tracks → reconstruct → bubbles → viewer, with progress | `app` + `reconstruction/jerman_vesselvio/` + `rendering/rat_brain_viewer/` |
| `ulm-preprocess` | Load, normalize and flag original trajectories | `data` |
| `ulm-analyse` | Guide paths, support layers, speed statistics | `analysis`, `flow` |
| `ulm-flow` | Stream deterministic scientific snapshots | `flow` |
| `ulm-viewer` | Interact with prepared data | `app`, `rendering`, `spatial` |
| `ulm-export` | PNG or verified MP4 | `export` |
| `ulm-fittedflow` | Fitted-flow microbubble animation (section speed): inputs, cache, view, MP4 | `fittedflow`, `rendering`, `export` |

`python -m ulmvis <command>` is also supported. Presets in `configs/ulmvis/` cover stable, scientific display, presentation, flow, depth and export. “Scientific” selects the R2 display reference; it does not upgrade the animation's scientific validity.

## Architecture and development

```text
src/ulmvis/
  common/      hashes, manifests, workspace-safe IO
  data/        measured tracks, normalized storage, immutable display cache
  analysis/    valid segments, support and statistics
  flow/        paths, allocation, representative motion
  spatial/     camera-depth/ROI mathematics and display controller
  rendering/   owned VTK batches, colours, layers, camera and aids
  fittedflow/  fitted-flow microbubble model, colours and playback cache
  export/      streaming media and reproducibility records
  app/         CLI, configuration, orchestration, playback and Qt controls
  presets/     installed JSON configurations
```

Numerical modules do not depend on Qt/VTK. The renderer never reads MAT or advances motion. Historical experiments and the previous package remain in the maintainer workspace and have a separate index. The developer package contains the stable `ulmvis` implementation.

[Architecture](docs/architecture.md) · [App guide](docs/app_guide.md) · [Fitted flow](docs/fittedflow_guide.md) · [Developer guide](docs/developer_guide.md) · [Dataset](docs/dataset_guide.md) · [Rendering](docs/rendering_guide.md) · [Inventory](docs/codebase_inventory.md) · [Regression results](docs/regression_results.md) · [Experiments](docs/legacy_experiments.md).

[CONTRIBUTING](CONTRIBUTING.md) defines module responsibilities and branch/PR workflow. Windows CI runs core installation, analytical tests and package checks. Actual GPU/GUI validation is opt-in and reported separately. This is a developer package with a working Viewer, not a bundled EXE.

## Scientific scope, citation and licence

Source synchronization remains unknown, including within one file. Samples may include upstream interpolation. Synthetic motion uses time-independent path `length/duration` speeds, not a measured time-varying physiological field. Support is not anatomy or calibrated confidence. Native Gaussian transparency retains order sensitivity. Read the [scientific scope](docs/scientific_scope.md).

Dataset: Chavignon, Heiles, Hingot, Orset, Vivien and Couture (2023), *Deep and complex vascular anatomy in the rat brain described with Ultrasound Localization Microscopy in 3D*, [DOI 10.5281/zenodo.10204813](https://doi.org/10.5281/zenodo.10204813), v1, CC BY 4.0.

**Software licence and publication rights are pending.** No project-wide open-source licence is asserted. Contributor and university/supervisor permissions must be resolved before public release. See [licensing](docs/licensing.md) and the [GitHub handoff](docs/github_handoff.md). Raw data, caches, videos, private configurations and historical workspace records are excluded from candidate GitHub files.

## Use of AI

OpenAI Codex (GPT-6) assisted with the browser demo, data conversion, testing and documentation in `web/explorer/`, the test entry point in `tests_modular/test_web_explorer.py` and the browser instructions in this README. See `web/explorer/README.md` for the scope of generation and validation.
