# 数据、单位与许可

数据来源：[Zenodo 10204813](https://zenodo.org/records/10204813)，DOI [10.5281/zenodo.10204813](https://doi.org/10.5281/zenodo.10204813)，页面标示 v1，发布于 2023-11-24。API 没有独立的 version 字段，因此以该固定 record DOI 标识版本。2026-10-12 检查官方 API 得到 `license.id=cc-by-4.0`：[许可](https://creativecommons.org/licenses/by/4.0/)。数据许可和本软件许可独立。

引用：Arthur Chavignon, Baptiste Heiles, Vincent Hingot, Cyrille Orset, Denis Vivien and Olivier Couture (2023). *Deep and complex vascular anatomy in the rat brain described with Ultrasound Localization Microscopy in 3D*. Zenodo. https://doi.org/10.5281/zenodo.10204813 .

从官方页面自行取得 `tracks.zip`，放到工作区根目录；不要自动下载或把文件加入 Git。发布 MD5 为 `6fd9ee0356439746d7bd99ea98cbd3bf`，本地原件曾核对相符。MD5 是发布身份比对，不是安全签名。其余原始 MATLAB/PNG/未完成下载文件保留在本地，软件不会执行下载的 MATLAB 脚本。

## 已支持格式

- 只接受 Level-5 MATLAB 中显式命名的 `tracks` 单层 cell。
- 每个 cell 是实数 `N×4 [z,x,y,time_ms]`；空间单位 mm，时间单位 ms。
- 标准化输出 `[x,y,z]` mm，`time_s=time_ms*0.001`，不改变空间原点或时间零点。
- `source_file` 包含 ZIP member；`block_id` 仅来源分组；MATLAB cell 索引从 1 开始，原行索引从 0 开始。
- Float32/Float64 空间精度保留；时间转换为 Float64。无效值、空 cell、同位置不同时间均保留。
- 有效边必须连接原相邻行，两个样本有效且 `0 < dt <= max_time_gap_s`；阈值不是采集周期。重复时间、倒序、NaN 和大间隙断开。
- 不猜任意 Nx4，不自动转置或展开嵌套 cell。HDF5/v7.3 会明确拒绝。

默认 stable 只使用 `tracks.zip!tracks/tracks_001.mat`：58,188 cell / 5,672,885 行。它不是全部 ZIP。ZIP 先枚举成员和大小，仅复制该成员并核验 CRC/size。MATLAB cell 变量整体读取；`max_tracks/max_input_points` 只限制其后的解析和保留，不是底层流式加载。预算不足按整条轨迹拒绝并记录，不截断尾部。

```powershell
.\.venv\Scripts\ulm-preprocess.exe --preset stable
.\.venv\Scripts\ulm-analyse.exe --preset stable
.\.venv\Scripts\ulm-flow.exe --preset stable
```

`preprocess` 保留并标记数据，不执行平滑或隐式“清理”。生成的 `tracks.npz` 按空间 dtype 分组保存，`tracks.json` 保留每条来源、原 shape/precision 和区间，manifest 最后发布。NPZ 全部使用 `allow_pickle=False`。

`analyse` 生成独立 guide paths、L/T 代表速度、原有效边导数、分配相位、历史抽样、支持分层和明确排除记录。额外 0.15 mm 跳跃阈值只是沿用 D8-V 的显示连续性政策，不是生理 QC。`flow` 保存完整 450 帧数字状态；Viewer 之后只读缓存，不重新读 MAT 或运行模拟。

缓存会占用数 GB，保留在 `outputs/` 和 `cache/`，不进入仓库。没有少量真实数据示例随包分发；测试数据均在运行时由解析公式/小 MATLAB fixture 生成并明确标为测试数据。
