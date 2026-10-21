# 开发与 Windows 安装

本页介绍已验证的 Windows 11 AMD64、CPython 3.14.0 环境。macOS 15.7.3 ARM64 / Apple M4 / CPython 3.14.6 也已完成本机验证，安装和执行方法见 [macOS 指南](macos_guide.md)，证据范围见 [macOS 验证结果](macos_validation.md)。其他平台、硬件及 Python 小版本尚未验证；包的 Python 范围暂限 3.14。渲染数值验收使用 PyVista 0.49.0 / VTK 9.7.1。Windows 精确环境版本在 `requirements/windows-py314.lock`，最小数值环境在 `requirements/core-py314.lock`。这些是版本锁定，不是带 wheel 哈希的供应链锁。

## 新开发机

在解压的开发包根目录打开 PowerShell：

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements/core-py314.lock -e .
.\.venv\Scripts\python.exe -m pip install -c requirements/windows-py314.lock -e ".[viewer,video,dev]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest tests_modular
```

`core` 只要求 NumPy/SciPy。`render` 加 PyVista/VTK/Pillow；`gui` 加 Qt/PyVistaQt；`viewer` 包含实际 Viewer 所需的 render+gui；`video` 加 ImageIO/FFmpeg；`dev` 加 pytest/setuptools。只有 `ulm-viewer` 执行阶段导入 Qt，五个工具的 `--help` 都不加载 SciPy/Qt/VTK。

配置路径与数据路径均相对项目根目录。Editable 安装从源码位置识别根目录，不读取当前 shell 目录来猜数据位置。Wheel 安装必须传 `--root <workspace>`；生成文件必须在该根目录内。可以把整个数据工作区搬到另一盘符，无需修改源码。配置内不允许个人绝对路径。

工具首次执行需要已有本地数据；程序不自动下载数据。按 dataset guide 放置 `tracks.zip`，运行 README 的三个离线步骤，再启动 Viewer。输出已存在时明确拒绝覆盖。修改路径时使用 `--output`/`--input`，或者保存配置后修改其中的相对路径。

```powershell
.\.venv\Scripts\ulm-flow.exe --save-config configs/local/my_flow.json
.\.venv\Scripts\ulm-preprocess.exe --config configs/local/my_flow.json
.\.venv\Scripts\ulm-analyse.exe --config configs/local/my_flow.json
.\.venv\Scripts\ulm-flow.exe --config configs/local/my_flow.json
.\.venv\Scripts\ulm-viewer.exe --config configs/local/my_flow.json
```

## 公共接口和修改边界

| 工作 | 扩展点 | 必须保持 |
|---|---|---|
| 数据 adapter | `data.mat_reader`, `normalize`, `quality` | 显式格式、原行、单位、source/member/cell/row、无隐式修复 |
| 支持度分析 | `analysis.support.support_scores` | 不把速度当支持输入；输出不是校准置信度 |
| guide path 策略 | `flow.build_paths.build_paths` | 每段独立，原始有效边，不跨 gap/Track |
| 运动 | `flow.simulation.FlowSchedule` | 确定性、独立实例 ID、尾迹不能跨 reinjection |
| Gaussian 外观 | `rendering.layers.DeclutterScene` | 原速度只读，RGBA/尺度仅显示，VTK 独立缓冲 |
| 空间控制 | `spatial.controller.DepthController` | CPU 可测；不引用 Qt/VTK/粒子 engine |
| 交互 | `app.viewer.DepthViewer` | GUI 线程更新 VTK；worker 只读既有缓存 |
| 导出 | `export.media.export_media` | 流式编码、实际解码检查、实际配置和 camera manifest |

代码按职责拆分，使用英文标识符和类型标注。新数值代码应有明确输入、单位、shape、数据所有权和失败行为。不要把数值算法塞进 Qt 回调；不要让数值模块导入 renderer。不要把历史实验的相对输出目录写进安装包逻辑。

## 验证层次

```powershell
.\.venv\Scripts\python.exe -m pytest tests_modular
$env:ULM_RENDER_TEST='1'
.\.venv\Scripts\python.exe -m pytest tests_modular -m render
$env:ULM_GUI_TEST='1'
.\.venv\Scripts\python.exe scripts/validate_modular_gui.py --scene outputs/ulmvis/scene --output outputs/gui-check
```

GUI 检查要求完整的 450 帧稳定数据集，实际测试相机、A/B/C/D、滑块合并、播放、暂停、末帧、只读数据和 worker 关闭。窗口会短暂显示并自行关闭。GPU 截图比较只在同环境有意义；CPU CI 不把跳过 GPU 当成渲染通过。

维护者保留原实验的工作区可运行 `scripts/validate_modular_regression.py --help`，显式传入旧 D8-R3 / D8-V 和新 analysis/scene，以旧实现独立对照。发布开发包不包含这些大文件或旧实验源码。历史源码的完整测试命令、实际结果和本轮限制见 [回归记录](regression_results.md)。

## 交付方式

开发包包含源码、配置、CPU 测试、Windows CI 和文档。它不包含原始轨迹、缓存和视频，不是 EXE。本轮不引入 PyInstaller；未来若做 `--onedir` 分发，应分别审计 Qt、FFmpeg 和其他二进制的许可及所需 notices。当前已经提供可运行的 Qt Viewer，无需先建空 GUI 框架。
