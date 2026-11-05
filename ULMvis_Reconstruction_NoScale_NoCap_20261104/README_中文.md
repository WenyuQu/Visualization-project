# ULM 管状重建算法：取消 0.75 缩放和 120 μm 上限

版本日期：2026-11-04。此包导出当前重建算法及必要的数据读取模块，可从原始 MAT 轨迹生成中心线、半径数据和三维管状网格。全部文件保存于本地目录。

## 本版本的半径设置

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `radius_scale` | `1.0` | 不再乘 0.75 |
| `minimum_radius_mm` | `0.022` | 保留 22 μm 下限 |
| `maximum_radius_mm` | `None` / JSON `null` | 不再截断到 120 μm |

在中心线平滑之前，每个骨架点的半径按下式计算：

```text
# EDT 是二值支撑掩膜内部到最近背景体素的欧氏距离，单位为体素。
raw_radius_mm = EDT(main_mask)[skeleton_points] * spacing_mm
radius_mm = max(raw_radius_mm, 0.022)
```

随后仍执行原有的节点合并、半径平滑和重采样。因此，导出的 `regularized_centerlines.npz` 中的最终半径不等于逐点原始 EDT；本次数据的原始最大半径为 280 μm，最终中心线最大半径约为 277.43 μm。

`rebuild_tubular.py` 不带任何半径参数时就使用上述默认值。旧命令的 `--no-radius-cap` 仍兼容；仅在主动传入 `--radius-scale` 或 `--maximum-radius-mm` 时才改变相应设置。一键入口不传入任何旧半径参数。

## 安装和运行

建议 Python 3.12。将源码解压到本地、非 iCloud 的目录，例如 macOS 的 `~/ULM_Local/`。不要放入启用了 iCloud 同步的桌面或文稿文件夹。

在解压后的源码目录打开终端：

```bash
# 建立当前机器自己的环境；压缩包不携带原电脑的虚拟环境。
python3 -m venv .venv
# macOS / Linux 激活方式；Windows PowerShell 使用 .venv\Scripts\Activate.ps1。
source .venv/bin/activate
python -m pip install -r requirements.txt

# 将原始 MAT 文件放入本地工作目录的 tracks 子目录后运行。
# 当前目录作为工作目录时，三个阶段依次执行。
python run_reconstruction.py --root .
```

也可将源码与数据分开放置：

```bash
# 工作目录内必须预先存在 tracks/*.mat，全部输出仍留在该本地目录。
python run_reconstruction.py --root /本地路径/ULM_Work
```

`requirements-verified.txt` 记录本次实际验证环境的直接依赖版本。默认安装文件不强制平台版本；如需尽可能复现本次环境，可使用 `python -m pip install -r requirements-verified.txt`。

一键入口要求完整重建使用新的输出目录，避免复用另一组参数的旧缓存。可以分阶段运行：

```bash
# 第一阶段：轨迹投票、密度分割和原始骨架。
python run_reconstruction.py --root . --stage full-space
# 第二阶段：恢复主网络、检验短间隙连接并重新提取骨架。
python run_reconstruction.py --root . --stage continuous
# 第三阶段：默认 1.0 倍、无半径上限的管状几何。
python run_reconstruction.py --root . --stage tubular
```

## 输入格式

- `tracks/` 下放置 1–16 个小写 `.mat` 文件；默认 `seed_files=4`，因此默认配置实际需要至少 4 个文件。
- MATLAB Level-5 格式，变量名为 `tracks`，类型为单层 cell array；本适配器不读取 v7.3/HDF5。
- 每个 cell 为 `N×4` 实数数组，列依次为 `[z_mm, x_mm, y_mm, time_ms]`。
- 读取后保留轨迹来源和顺序。无效时间、非有限值或过大空间跳跃会阻断相关边；不把不同文件的时间自行拼成统一时钟。
- 重建使用全部可读取轨迹，不做显示抽样。每文件最多 20 条的抽样只用于辅助轨迹叠加图层。

自定义第一阶段参数时，JSON 顶层使用 `spacing_mm`、`segmentation`、`preparation`，对应 `configs/ulmvis/reconstruction_defaults.json` 的 `effective_config` 内部内容；通过 `--config 配置文件.json` 传入。

## 算法步骤与代码位置

| 步骤 | 实现 | 保留的算法行为 |
| --- | --- | --- |
| 轨迹 → 体素 | `rebuild_full_space.py`、`full_space_core.py` | XYZ 网格；20 μm 体素；有效边以不大于半体素的间隔插值；每条轨迹对同一体素只投一票 |
| 密度 → 初始支撑掩膜 | 同上 | 高斯 σ=24 μm；弱/强阈值 1.8/4.5；种子至少 22 条轨迹、4 个文件；连通域至少 512 体素；26 邻域 |
| 恢复连续主网络 | `rebuild_continuous.py`、`continuous_core.py` | 沿密度 ≥1.25 的区域恢复；方向和沿途密度通过检查才提出短间隙连接；推断补桥另存记录；保留分离观测 |
| 骨架和初始半径 | `rebuild_tubular.py`、`tubular_core.py` | Lee 三维骨架；骨架点采样 EDT；仅保留 22 μm 半径下限 |
| 中心线规则化 | `tubular_core.py::centerline_paths` | 合并分叉体素簇；位置按半径平方加权、节点半径取中位数；保留短末梢 <60 μm 剪枝及同节点短环 <100 μm 过滤；锁住共享端点，平滑位置与半径；以 ≤0.4 体素弧长步长采样 |
| 管状隐式场 | `rebuild_tubular.py` | 中心线投到体素；同体素取最大半径；每个位置使用最近中心线体素的半径减欧氏距离；按实际最大半径确定分块重叠；场高斯 σ=0.45 体素 |
| 网格 | 同上 | Marching Cubes 等值 -0.0001 mm；保留最大连通表面；Taubin 30 次、pass band 0.08；不简化最终管状网格；检查连通性、边和有限坐标 |

**代码中仍出现的 `0.12` 不一定是半径上限。** 连续性阶段的 `max_gap_mm=0.12` 是允许检查的最大断点间隙，保持原样。统计项 `above_120um` 只是记录超过旧阈值的点数，不参与裁剪。

隐式场使用最近中心线体素的半径；它是变半径管状近似，并非严格计算所有不同半径球体的并集。半径估计保持原有 EDT 分块方式：48 层块、16 层重叠。当前数据最大原始半径 0.28 mm，小于 20 μm 网格下 0.32 mm 的重叠宽度；迁移到更粗血管时，应相应扩大重叠并与完整 EDT 核对。这不是 120 μm 裁剪。

## 输出

主要结果位于 `outputs/no_scale_no_cap/assets/`：

- `tubular_vessels.vtp`：完整表面网格。
- `tubular_vessels.stl`：三角形表面；数值坐标单位为 mm，STL 格式本身不保存单位标签。
- `regularized_centerlines.npz`：`xyz_mm` 为 `N×3` 中心线点，`radius_mm` 为同长度半径数组，`offsets` 划分每条分支；第 i 条分支使用切片 `offsets[i]:offsets[i+1]`。
- `tubular_report.json`：本次实际参数、网格规模及拓扑检查。
- `radius_statistics.json`：平滑前半径统计与无上限状态。

工作目录还保留第一阶段密度与分割、恢复后的掩膜和骨架、推断连接记录，以及 `tube_radius_field.npy` 和 `tube_implicit.npy`。这些中间数据可能占数 GB，源码包不包含它们。

## 验证与范围

```bash
# 运行随包附带的基础几何、连续性与分割测试。
python -m unittest discover -s tests_modular -v
```

`reference_run/` 保存之前 1.0 倍、无上限对比模型的原始报告。`verification.json` 和 `验证记录_中文.md` 记录本次导出源码的实际核对结果。`source_provenance.json` 记录来源版本及修改范围；`源码清单_SHA256.json` 可核对导出文件是否完整。

这是依据累积微泡轨迹支撑区域生成的管状显示模型；取消缩放和上限后，分割阈值、22 μm 下限、圆形截面假设及平滑仍会影响几何。包内含算法源码、依赖说明和验证记录，不含原始 MAT 数据、虚拟环境、完整 GUI 或三维模型大文件。
