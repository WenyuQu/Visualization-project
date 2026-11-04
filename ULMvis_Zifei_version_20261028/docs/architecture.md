# 实现结构

1. 原应用：src/ulmvis/data、analysis、flow、spatial、rendering、export、app 提供原轨迹和代表流链。
2. full_space_core.py：网格、坐标转换、轨迹连续性、唯一体素投票、文件支持、连通域筛选。
3. rebuild_full_space.py：扫描全部 MAT、验证哈希、可复用计数、密度平滑、分割、表面、骨架及结果报告。
4. src/ulmvis/app/reconstruction_view.py：参数面板、QProcess 工作进程、阶段反馈、取消、结果显示和 active_vessel.json 原子替换。
5. src/ulmvis/app/viewer.py：在原查看器接入血管标签页，关闭时停止重建。
6. src/ulmvis/app/raw_points.py：后台读取原始 MAT 有限 XYZ，保存逐文件坐标并以无连线点图层显示；不经过血管重建、插值和筛选。由 reconstruction_view.py 接入，关闭窗口时终止读取。

后台结果位于 outputs/rebuild_jobs，每次独立目录。关闭软件或取消会结束该任务，未完成目录保留供诊断，不自动恢复。原模型与源 MAT 不被重建任务覆盖。模型切换加载阶段仍可能短暂阻塞 UI，尤其大网格；低优先级不能消除游戏与计算间的资源竞争。

这是完整空间分割表面方案，不包括原作者 V2 的候选/剪枝分支图、三种血管显示范围、五种 Tube 几何模式或同源粒子成员映射。
