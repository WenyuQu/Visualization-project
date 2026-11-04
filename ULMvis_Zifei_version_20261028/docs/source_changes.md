# 来源与导出适配

2026-11-01：本源码目录新增原始采样点功能。reconstruction_view.py 增加 RawPointsPanel 接入；新增 raw_points.py、tests_modular/test_raw_points.py 和 docs/raw_points.md。保留源码环境的当前 Python 解释器启动方式。这些为导出后的功能更新，source_provenance.json 中 export_sha256 反映当前文件。

主体应用来自此前用户提供的 ULMvis 0.2.0 源码副本；当前便携版包含我们增加的血管页和全空间重建脚本。full_space_core.py 延用所提供重建核心并增加时间/距离参数传递。不得把原作者代码宣称为全部新写。

本导出保留当前 src 和核心脚本，仅做以下源码环境适配：
- reconstruction_view.py：若没有包内 runtime/python.exe，使用启动当前源码应用的 sys.executable。
- rebuild_full_space.py：若没有旧模型报告，从 configs/ulmvis/reconstruction_defaults.json 读取默认参数，使首次从原始 MAT 构建成为可能。

新加项目安装元数据、中文使用文档、依赖版本快照、初始模型接入脚本、源码清单检查和小型数值测试。未混入原作者 V2 中当前便携版没有的模块；原目录中每个源码文件的对照哈希见 source_provenance.json。

scripts/portable_reference 是便携版原工具原文存档。其中部分包含制作者路径或对包内运行环境的检查，供追溯，不作为源码版安装命令。不要运行 install_full_space.py 去覆盖已有参数界面。公开分发前应核实原项目和依赖的授权；本导出未凭空授予新的许可证。
