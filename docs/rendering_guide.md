# D8-R3 稳定渲染

默认 `ulm-viewer` 使用全局 D8-R2 E 支持分层，加 D8-R3 C 深度切片。局部视图沿用 R2 F 的窄 ROI 和固定相机。UI 可以选择 A 原空间、B 深度衰减、C 深度切片、D Focus + Context；回到 A 会去掉 R3 附加因子。它仍包含既有 R2 外观，不是取消所有渲染处理。

## 图层和颜色

场景复用四个原生 Gaussian 批量 actor：structure、detail、head、tail。没有逐点 sphere mesh 或跨轨迹线条。真实位置和原始代表速度只读，VTK 持有独立可写缓冲。`V_total_representative_raw` 的单位始终为 mm/s；颜色裁剪不改速度。

支持度由固定历史 LOD 上的局部邻居数、有限邻居内不同来源轨迹数和路径长度组成。边界、孤立和急转弯乘子降低显示权重。计数上限 64 意味着不同轨迹数是下界；不是检测次数、解剖管腔或校准 confidence。global 的高/中支持阈值 .84/.68，closeup 为 .74/.42；固定动态路径平均支持阈值分别 .62/.42。不会新建血管、补桥或改运动。

全局结构/细节静态点为 130,394 / 168,365。原始缓存始终保留 45,000 合成槽位，显示过滤后的头数独立统计。层透明度、Gaussian sigma/cap 与相机保存在 `configs/ulmvis/stable.json`。稳定路径沿用 R2 的 SSAA、静态/动态深度 floor .45/.75 和 0.30 px-at-540 后方 Gaussian 展宽/面积补偿；这些是固定的 R2 外观政策。未增加自定义 shader。

颜色节点为蓝→青→紫→橙→黄，表示代表速度大小，不表示方向或动静脉。全局保留历史点 P2–P98 范围为 5.708335404817582–82.59294586944249 mm/s；局部 P5–P95 为 10.012142719321174–77.0406224217189 mm/s。范围在所选视图配置时冻结，播放时不随活动粒子变化。不同新数据集得到不同保留点范围，不能把这里的数值当普适色标。

## 空间接口

```python
from ulmvis.spatial.controller import DepthController
controller = DepthController()
controller.set_depth_mode("C")
controller.set_depth_focus(0.5)
controller.set_depth_thickness(0.35)
controller.set_background_opacity(0.12)
controller.set_focus_roi(((-1, 1), (-1, 1), (8, 12)))
```

相机深度是 `dot(x-camera_position, normalize(focal_point-camera_position))`，单位 mm。相机转动后重新计算，不是世界 z。C 在归一化焦点 .5、厚度 .35 内保留原 alpha，边缘 .06 平滑过渡到背景 .12。全局该厚度约 4.8942 mm；不同相机/ROI 的实际毫米范围会变化，UI 同时显示两种单位。

B 使用近/远阈值 .1/.9、强度 1.5、最低因子 .12。D 使用明确的世界坐标 XYZ 框、0.1 mm 羽化、背景 .15；这不是自动血管选择。可选点云外框不是器官边界。Front/Side/Top/Reset、透视及靠近 ROI 只改变相机。

R3 更新为 `round(existing_R2_byte_alpha * depth_factor)`，RGB 不变。静态 slider 更新只改 RGBA，不重建几何或改变粒子生命。透明度可能量化为零；“有非零 alpha 点数”不是屏幕上不被遮挡的点数。原生 Gaussian 透明混合仍有顺序依赖；这轮工程重构没有宣称解决透明排序或恢复解剖真值。

## 导出

```powershell
.\.venv\Scripts\ulm-export.exe --frame 225 --mode C --view global --output outputs/still
.\.venv\Scripts\ulm-export.exe --preset export --output outputs/movie
```

默认截图 1920×1080；export preset 顺序编码全部 450 帧、30 fps、15 s。逐帧读缓存→更新→绘制→读回→编码，不预存整段 RGB。导出目录包含完整配置、camera、逐帧科学摘要、实际解码帧数和环境。编码 30 fps 不表示 GUI 实时 30 fps。与旧版比较时使用不含文字叠加的原生像素；新导出文字改用 Pillow 随包字体以便跨机使用，色标物理含义不变。
