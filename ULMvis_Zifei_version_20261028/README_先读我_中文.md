# ULMvis 全空间参数版完整源码交付包

日期：2026-10-28。本包整理自当前 Windows 便携版，保留原轨迹软件和我们新增的完整空间重建、参数界面、后台计算及结果保护代码。不是原作者 V2 分支图／变半径 Tube 显示层的移植。

## 包含内容

| 目录 | 内容 |
| --- | --- |
| src/ulmvis | 完整应用源码、轨迹与代表流、Qt/VTK 查看器、血管参数页及预设 |
| rebuild_full_space.py、full_space_core.py | 原始 MAT 到完整空间血管表面和骨架的计算 |
| configs/ulmvis | 桌面配置、初次计算默认配置和参数样例 |
| requirements | 安装需求和当前便携环境的版本清单 |
| scripts | 源码检查、初始模型接入及原便携版工具源码存档 |
| tests_modular | 可运行的核心数值测试 |
| docs | 参数、架构、使用限制、改动来源及历史验证证据 |

不包含 MAT、密度体、表面网格、骨架缓存、播放缓存、Python 运行环境、第三方库二进制或电脑日志。拿到源码不等于已获得可显示的模型；需另备输入数据或同源计算结果。原便携目录和旧 RAR 未被本次整理修改。

## Windows 安装

本机可直接双击根目录「启动全部显示版.cmd」。该入口运行本目录源码，但借用 `Documents/Codex/ULMvis_Portable_Windows_x64` 的运行库和已有模型，因此仅适用于当前电脑布局。发送给其他电脑时，仍按下面的安装与数据准备步骤操作。

本分支在 Python 3.12 上验证；与原作者 Python 3.14 源码分支不同。PowerShell 切换到本目录：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements/windows-py312-observed.lock -e ".[viewer]"
```

版本清单来自现有环境，尚未在新机器上重新联网安装。若某版本在包源不可用，需要由开发者核实兼容版本；本包不捆绑依赖。支持目标是 Windows，未声明 macOS/Linux 可运行。

## 从原始数据准备完整结果

将 1–16 个同源 MAT 放在源码根目录 tracks 中（默认种子需 4 个文件）。每条轨迹为 N×4，列为 [z,x,y,time_ms]，空间单位 mm。首次运行需要计算，可能占用较多内存与磁盘。

```powershell
# 轨迹播放数据准备，默认使用 tracks_001.mat；已有完整阶段会跳过。
.\.venv\Scripts\python.exe prepare_original.py
# 全部 MAT 参与血管重建；默认生成 outputs/full_space_20um。
.\.venv\Scripts\python.exe rebuild_full_space.py --root .
# 只在初次配置且没有 assets/vessel 时使用，不覆盖已有模型。
.\.venv\Scripts\python.exe scripts/activate_model.py --root . --model outputs/full_space_20um/assets
.\.venv\Scripts\python.exe launch.py
```

也可另外获得原便携版的 assets/vessel 和 outputs/ulmvis 放在相同相对位置，直接查看现有结果。参数重建仍需要 tracks 中的原始 MAT。

## 界面参数与后台重建

血管页顶部新增「仅原始采样点（全部，不连线）」模式：选择含原始 MAT 的文件夹，点击「加载全部原始点」，成功后隐藏血管表面、骨架与抽样线段，只显示原始有效 XYZ。关闭勾选恢复血管显示。该模式不插值、不平滑、不分割、不抽样，保留重复坐标；点大小单位为屏幕像素，不是微泡直径。详见 [原始点模式](docs/raw_points.md)。

血管页可修改体素边长、Gaussian 平滑尺度、强弱阈值、种子轨迹数、种子文件数、最小连通区域、最大时间间隔、最大连接距离。点击“重新生成模型”后后台低优先级计算，支持取消。成功加载后才更新当前结果指针；失败或取消保留旧模型。重启会打开最后成功结果。

重建参数区的「选择重建用 MAT 文件夹」允许直接使用外部原始数据，无需复制回便携目录。缺少 MAT 时点击重建会提示选择目录；校验错误会自动滚动到状态提示。本机若发现同级 ULMvis_血管版/tracks，会将其设为初始重建目录。后台计算明确使用当前源码目录的 rebuild_full_space.py，而不是数据目录中的旧脚本。命令行可用 --input 指定 MAT 目录。

默认几何条件相同且源文件哈希一致时，可复用原完整空间轨迹投票；改变体素或连接条件从 MAT 重新计算。当前基础版仍重新执行平滑及后续步骤，不承诺实时预览。

## 检查

```powershell
.\.venv\Scripts\python.exe scripts/check_source.py
.\.venv\Scripts\python.exe -m unittest discover -s tests_modular -v
```

当前为密度分割的 Marching Cubes 表面，非经验证的解剖管壁或 CFD 网格。详细内容见 docs/architecture.md、docs/parameters.md 和 验证结果_中文.md。
