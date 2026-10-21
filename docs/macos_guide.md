# macOS 安装与真实数据运行

ULMvis 0.2.0 已在 macOS 15.7.3、Apple M4、16 GB 统一内存、原生 CPython 3.14.6 上完成验证。现有科学计算、渲染和 Viewer 代码可直接使用；验证结果见 [macOS 验证记录](macos_validation.md)。本指南使用本地目录，代码、数据和输出均放在 iCloud 同步目录之外。

## 1. 安装到项目虚拟环境

在仓库根目录运行以下命令。`python3.14` 必须指向已安装的原生 ARM64 Python 3.14；验证机器使用 Anaconda 提供的 3.14.6 解释器创建标准 venv。其他 Python 安装来源未单独复测。

```bash
# 中文说明：先确认解释器版本和架构；预期 Python 3.14.x、arm64。
python3.14 -c 'import platform; print(platform.python_version(), platform.machine())'

# 中文说明：新建独立环境；已有该目录时先确认其用途，不覆盖其他项目的环境。
python3.14 -m venv .venv-macos
.venv-macos/bin/python -m pip install -c requirements/macos-py314.lock -e ".[viewer,video,dev]"
.venv-macos/bin/python -m pip check

# 中文说明：数值与播放逻辑测试无需启动桌面窗口。
.venv-macos/bin/python -m pytest tests_modular -m 'not render'
.venv-macos/bin/python scripts/check_package.py
```

[macOS 依赖锁](../requirements/macos-py314.lock) 记录实测环境的依赖版本，供 `pip -c` 约束安装；它不含应用源码路径，也不是带 wheel 哈希的锁。仅需数值处理时可将安装目标改为 `-e .`。此锁面向上述 macOS ARM64 环境；Windows 继续使用原 Windows 锁。

## 2. 使用已有的本地 MAT 文件

下面以此布局为例；仓库目录名称可不同。无需搬动原始数据，只需把 `--root` 设置为代码和数据的共同父目录，并使配置中的相对路径与实际布局一致。

```text
local-workspace/                 # 中文说明：本地工作区，不放在 iCloud 中
  code/
    ulmvis/                     # Git 仓库，包含 pyproject.toml
  tracks/
    tracks_001.mat              # 本示例只处理此文件
  outputs/                     # 程序生成，保留在本地
```

[macOS 示例配置](../configs/ulmvis/macos.example.json) 使用 `tracks/`，明确选择 `tracks/tracks_001.mat`。它是通过 `--config` 加载的完整 JSON，未增加内置 preset。JSON 不支持注释，关键字段的中文说明如下：

| 字段 | 示例值与作用 |
|---|---|
| `data.sources` / `source_file` | `tracks` / `tracks/tracks_001.mat`；相对于 `--root` |
| `data.max_tracks` / `max_input_points` | 5,000 / 600,000；限制选取的轨迹及输入点数 |
| `data.sampling_strategy` / `seed` | `seeded_random` / 20261011；可重复抽样 |
| `flow.static_point_budget` | 100,000 个历史 LOD 点；稳定视图仍应用原支持度过滤 |
| `flow.particle_budget` | 5,000 个代表流槽位，与历史点数含义不同 |
| `flow.duration_display_s` / `fps` | 3 秒 / 30；生成 90 帧科学缓存 |
| `flow.playback_time_scale` | 0.02；保持原模拟时间与显示时间关系 |
| `viewer.initial_frame` / `export.start_frame` | 0；适配短缓存，不引用原 stable 的第 225 帧 |
| `paths.*` | `outputs/ulmvis-macos-example/` 下的独立产物目录 |

轨迹限额在完整 MATLAB cell 变量载入后生效，因此较小预算不代表只从磁盘读取部分 MAT。支持原 Level-5 MAT 输入，HDF5/v7.3 仍不支持。

从上述 `code/ulmvis/` 目录，在同一个终端会话依次执行：

```bash
# 中文说明：记录绝对入口，配置内部仍全部使用工作区相对路径；引号兼容含空格目录。
ULM_REPO="$PWD"
ULM_WORKSPACE="$(cd ../.. && pwd)"
ULM_CONFIG="$ULM_REPO/configs/ulmvis/macos.example.json"
ULM_PYTHON="$ULM_REPO/.venv-macos/bin/python"

# 中文说明：离线准备数据、分析和代表流缓存；每一步使用相同 root/config。
"$ULM_PYTHON" -m ulmvis preprocess --root "$ULM_WORKSPACE" --config "$ULM_CONFIG"
"$ULM_PYTHON" -m ulmvis analyse --root "$ULM_WORKSPACE" --config "$ULM_CONFIG"
"$ULM_PYTHON" -m ulmvis flow --root "$ULM_WORKSPACE" --config "$ULM_CONFIG"

# 中文说明：在已登录的 macOS 桌面中打开 Viewer；关闭窗口后继续导出。
"$ULM_PYTHON" -m ulmvis viewer --root "$ULM_WORKSPACE" --config "$ULM_CONFIG" --frame 0 --mode C

# 中文说明：PNG 只导出一帧；MP4 编码全部 90 帧，导出目录自动生成唯一名称。
"$ULM_PYTHON" -m ulmvis export --root "$ULM_WORKSPACE" --config "$ULM_CONFIG" --kind png --frame 0 --frames 1 --mode C
"$ULM_PYTHON" -m ulmvis export --root "$ULM_WORKSPACE" --config "$ULM_CONFIG" --kind mp4 --frame 0 --frames 90 --mode C
```

若代码与 `tracks/` 是直接相邻的目录，将 `ULM_WORKSPACE` 改为 `"$(cd .. && pwd)"`。不要通过 `../tracks` 绕过配置路径边界。所有输入、配置和输出都应位于所选 `--root` 内。

预处理、分析及 flow 拒绝覆盖已有输出。首次成功后可直接重复 Viewer/export；重新生成数据时，复制示例为仓库内 `configs/local/macos.local.json`，统一调整 `paths.*` 指向新的目录，再将 `ULM_CONFIG` 指向该本地配置。不要只修改某一个阶段的输出而让后续阶段继续读取旧目录。

若使用原 `tracks.zip`，将 `data.sources` 改为 `["tracks.zip"]`，`data.source_file` 改为 `"tracks.zip!tracks/tracks_001.mat"`，并把 ZIP 放在 `--root` 下。原 ZIP 加载功能保持不变；已有解压目录不需要重新压缩。

## 3. 原生图形验证与规模调整

GUI 和离屏截图均需要可用的 macOS 图形会话。实测后端为 `vtkCocoaRenderWindow` 与 `vtkOpenGLPointGaussianMapper`。在限制桌面访问的执行环境中曾出现 OpenGL 上下文创建失败；同一代码在原生桌面会话成功。本次无需安装 X11、Xvfb 或 CUDA。

```bash
# 中文说明：在具备原生桌面访问权的会话中单独启用既有渲染测试。
ULM_RENDER_TEST=1 .venv-macos/bin/python -m pytest tests_modular -m render
```

现有 `scripts/validate_modular_gui.py` 会检查第 448→449 帧，不能直接用于本例的 90 帧缓存。要复现自动 GUI 检查，请在一份本地配置中将 `flow.duration_display_s` 改为 15、`paths.scene` 改为新的目录，先用该配置重新运行 `flow`，再执行：

```bash
# 中文说明：此命令使用刚生成的 450 帧场景；输出目录也必须是新的。
"$ULM_PYTHON" scripts/validate_modular_gui.py --root "$ULM_WORKSPACE" \
  --scene outputs/ulmvis-macos-example/scene-gui \
  --output outputs/ulmvis-macos-example/gui-validation
```

上例要求 `paths.scene="outputs/ulmvis-macos-example/scene-gui"`；该脚本自行读取场景，无需传入 `--config`。支持度、相机、颜色、时间比例和科学算法保持原设置。

百万历史点验证使用另一份独立配置：`max_tracks=18000`、`max_input_points=2200000`、`static_point_budget=1000000`，仍为 5,000 个动态槽位、90 帧，且所有 `paths.*` 指向新的目录。运行前三步后，默认 Viewer 显示经过原支持度过滤的结果；完整百万点绘制的验收使用已有 `DeclutterScene` 的 `Baseline` 模式，不能把默认 Viewer 点数写成一百万个动态粒子。

小预算导出的现有 `scientific_dynamic_count` 元数据字段仍写死为 45,000；实际槽位数应以场景 `viewer_config.json` 的 `particle_count` 和帧数组为准。这是已记录的原有字段问题，不影响科学数组或渲染。

动画始终是由真实轨迹导出的 synthetic representative flow；源数据同步关系未知，不能作为同步实测的 4D 生理回放。详细限制与性能见 [验证记录](macos_validation.md)。
