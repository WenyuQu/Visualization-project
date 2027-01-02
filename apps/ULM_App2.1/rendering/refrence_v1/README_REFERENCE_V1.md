# FittedFlow Reference V1

这是在 FittedFlow Release 上增加的显示与导出模块。已生成的 MP4 和 PNG 可以直接查看；不需要先安装或运行代码。

This add-on extends the FittedFlow release with a reference-inspired appearance and camera path. The delivered MP4 and PNG files can be viewed directly without running the code.

## 改了什么  What changed

- 使用连续的蓝、青、金、橙速度色表，保留原来的局部模型中心速度和 0 至 60 mm/s 范围。
- 明确设置手动焦距；全景保持清楚，近景选择性虚化。
- 增加约 8 秒的全景、推进、局部停留镜头。
- 继续使用原生 PyVista/VTK 点球和原版灯光。

The changes are a fixed quantitative blue/cyan/gold/orange colour map, explicit focal distance, selective close-up blur, and an eight-second camera sequence. The numerical transport, particle radius and native VTK sphere representation are retained.

## Windows 使用  Windows usage

1. 先完整解压组长的原始 Windows 发布包。
2. 将本目录内的文件复制到原始发布包根目录。两个 CMD 应与原来的 `OPEN_VIEWER.cmd`、`runtime` 和 `app` 在同一层。`app` 文件夹内的两个新 PY 文件会合并进去。
3. 双击 `COMPARE_REFERENCE_V1.cmd` 生成同条件对照图，或双击 `EXPORT_REFERENCE_V1.cmd` 导出视频。
4. 结果在 `app/outputs/reference_v1`，完成后会尝试自动打开该文件夹。

First fully extract the original Windows release. Copy this add-on into its root folder, alongside `OPEN_VIEWER.cmd`, `runtime`, and `app`. Merge the new files into `app`. Run the comparison or export CMD. Results are saved under `app/outputs/reference_v1`.

原始文件不需要覆盖。新增文件均以 reference 或 REFERENCE 命名。不会重建或改写原来的播放缓存，也不需要先生成约 2.46 GB 的缓存；它直接计算当前模型。500k 粒子导出可能需要几分钟，取决于电脑。

No original files need to be replaced. This exporter evaluates the existing fitted model directly and does not rebuild the original playback cache. A 500k-particle export can take several minutes depending on the computer.

## 文件  Files

| 文件 File | 用途 Purpose |
| --- | --- |
| `app/reference_style.py` | 色表、焦距和相机路径 Colour map, focal distance and camera path |
| `app/reference_v1.py` | 原生 VTK 渲染、静帧对照和视频导出 Native VTK still/video export |
| `launch_reference_v1.py` | 复用原始 Windows 运行环境 Portable-runtime entry point |
| `COMPARE_REFERENCE_V1.cmd` | 生成 A/B/C/D 对照图 Matched comparison export |
| `EXPORT_REFERENCE_V1.cmd` | 生成 720p30 视频 Video export |

如需更长视频，可在终端从原始发布包目录执行：

For a longer export, run from the original release folder:

```powershell
.\runtime\python.exe -X utf8 -B .\launch_reference_v1.py movie --frames 360 --fps 30
```

默认 240 帧、30 fps，共 8 秒，模型时间以 0.02 倍速播放。相机路径会按总帧数重新归一化。动画不循环原有两秒缓存。

The default is 240 frames at 30 fps, eight seconds, with model time advancing at 0.02x. The camera path adapts to the frame count. The original two-second particle cache is not looped.

## 验证范围  Validation scope

已在 Linux 的 PyVista 0.49 和 VTK 9.5.2 EGL/Mesa 环境实际生成图像与视频。原始 Windows 包使用另一 VTK 版本，Windows 双击入口尚未在用户电脑上实测；不同显卡或 VTK 版本可能带来轻微外观差异。

Rendering was exercised on Linux using PyVista 0.49 and VTK 9.5.2 with EGL/Mesa. The Windows launchers were not executed on the user's computer; GPU and VTK version differences can affect appearance.

这是拟合模型中的合成示踪动画，不是原始微泡轨迹逐帧回放。颜色不是动静脉分类；大于 60 mm/s 的值只饱和显示颜色，原值保留。景深可能隐藏离焦小分支，因此全景输出关闭虚化。

This is a synthetic tracer animation driven by the fitted model, not a replay of measured microbubble tracks. Colours do not label arteries or veins. Values above 60 mm/s saturate in display colour only. Close-up blur can hide out-of-focus branches, so the overview comparison disables it.

参考视频 Reference: https://www.linkedin.com/posts/researchers-develop-an-ultrasound-probe-capable-ugcPost-7388883955476754432-siIX/

参考的具体软件和算法仍未确认；本版本借鉴其画面组织，不声称复刻了其完整制作流程。

The reference's software and exact algorithm remain unconfirmed. This version borrows its visual organisation rather than claiming to reproduce its full production workflow.
