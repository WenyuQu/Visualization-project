# ULMvis 架构与共享契约

D9-P 提取稳定的 D8-V 代表运动、R2 支持分层和 R3 空间显示。安装包不导入 `experiments` 或旧 `ulm_viz`。原件留在维护者工作区；改动前源码、配置、文档、旧 README/架构均在唯一 D9-P baseline 中保存摘要和可恢复副本。

## 依赖方向

```mermaid
flowchart LR
  data[data: Track / cache] --> common[common: IO / provenance]
  analysis[analysis: segments / support / statistics] --> data
  flow[flow: paths / allocation / simulation] --> data
  flow --> analysis
  rendering[rendering: VTK layers / scene] --> spatial[spatial: depth / ROI / controller]
  rendering --> data
  export[export: media / manifests] --> rendering
  app[app: config / CLI / Qt / orchestration] --> data
  app --> analysis
  app --> flow
  app --> spatial
  app --> rendering
  app --> export
```

`common` 没有业务 import。数值模块可以独立运行；VTK/PyVista 在绘图边界加载。`spatial.controller` 只算显示因子，不引用 Qt/VTK/运动状态。Qt 类只在 `app.frame_loader`、`playback_window` 和 `viewer`。

## 共享数据

| 结构 | 类型、单位与身份 | 所有权 |
|---|---|---|
| `data.models.RawTrack` | 原 N×4 z,x,y,ms；member/block、一基 cell | 引用原数组，不修改 |
| `data.models.Track` | xyz (N,3) 原浮点精度 mm；Float64 时间 s；原行、样本/边 masks | 标准化独立只读拷贝；无效样本原位保留 |
| `analysis.segments.ValidSegment/PreparedTrajectory` | 原连续行区间及闭合时间范围 | 只排序查询索引，不排序原行 |
| `flow.paths.PathBank` | xyz、原数据时间、原行、offsets、弧长 mm、L/T 和 incident speed mm/s | 数组只读；64-bin 表仅定位精确原边，不量化位置 |
| `flow.simulation.FlowSchedule` | 槽位、路径、初始模拟相位、独立实例 ID | 路径/相位独立复制；固定 seed，任意 seek 可重复 |
| `data.display.DisplayFrame` | t_sim、xyz、切向、弧长、速度、age/birth/generation/instance/alpha | 缓存只读；不伪造测量 Track/检测 ID |
| `data.display.Snapshot` | Frame 和三个当前实例尾迹数组 | 不跨 reinjection，不缓存 RGB |
| `data.scene_assets.SceneAssets` | 冻结配置、支持数组、DisplayCache | SHA/来源行/原速度校验；不计算支持度 |
| `spatial.controller.DepthParameters/DepthController` | A/B/C/D、近远、focus/width/feather、XYZ ROI | frozen 参数验证后原子替换；不改科学状态 |
| `app.config.ProjectConfig` | schema、路径、数据/运动/显示/导出参数 | 显式 root，保存实际配置 |
| camera dict | position/focus/up、projection、scale/angle、clipping、window、显示尺度 | 完整保存/恢复，与源坐标/速度分离 |

没有另造空的 TrajectoryDataset、VelocityData 或 SceneState 包装类。Track 元组、PathBank、Snapshot、SceneAssets 和实际 scene metadata 承担相应职责；底层 common/data 提供共享核心契约。

## 执行流程

1. `ulm-preprocess`：ZIP inventory → 有限成员 CRC/size → 显式 Level-5 tracks → normalize/QC → normalized cache。
2. `ulm-analyse`：normalized cache → 原连续段 → D8-V 跳跃切分/弧长/速度 → 原确定性 allocation/LOD → R2 支持度/分层/统计。
3. `ulm-flow`：analysis 参数和 manifest 核验 → 原解析运动按 t_sim 求值 → 流式 frame/tail NPZ → 最后提交 cache/scene manifest。
4. `ulm-viewer`：scene 核验 → 两帧/64 MiB LRU → 一个 IO worker → generation 拒绝迟到结果 → GUI 线程更新四 actor。
5. `ulm-export`：同一 SceneAssets/DepthScene，逐帧输出，实际媒体尺寸/帧数回读，配置/camera/科学摘要保存。

`SceneAssets.from_legacy` 是明确的旧缓存只读 adapter，核验 R3/R2/config/support/cache/source SHA，不写回或静默迁移。新 scene 把来源摘要保存在 manifest 内，无需在新开发机复制旧实验代码。

## 参数和缓存

| 参数 | 影响 | 重新准备 |
|---|---|---|
| 数据选择、QC、单位契约 | 原样本解释和有效段 | preprocess + analyse + flow |
| 跳跃阈值、seed、allocation、LOD | 路径、槽位、相位、支持分层 | analyse + flow |
| 支持度/分层阈值 | 显示支持和固定路径子集 | analyse + flow，UI 不重算 |
| 时间比例、fps、时长、fade/tails | 模拟快照或采样时钟 | flow |
| Gaussian、相机、颜色、depth/ROI | 独立显示数据 | 不改科学数组；实际参数仍记录 |
| 尺寸、编码 | 媒体 | export |

manifest 最后提交，NPZ 不使用 pickle。来源、schema、配置和 payload SHA 分开记录。旧缓存不自动升级；数值准备与缓存读回/绘制性能分开。
