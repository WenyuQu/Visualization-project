# GitHub-ready developer handoff

本轮整理的是 developer package 和可运行的稳定 Viewer/CLI。原始数据、未完成下载、历史缓存、视频、旧实验和个人记录仍保存在维护者本地工作区；GitHub 候选只含经过清单选择的源码、配置、测试、文档和 CI。

本地已初始化 `refactor/d9-modularisation` 分支，尚无提交、暂存文件或远程仓库。README 和架构文档的旧全文已在 D9-P baseline 保存并核对 SHA256。现有 363 个 Python 文件没有删除、移动或改写。

## 提交范围

根 `.gitignore` 先忽略工作区，再明确允许稳定 `src/ulmvis`、六个公共 preset 及 macOS 示例配置、`tests_modular`、指定工具脚本、所需文档和两张带数据归属说明的示例图。`scripts/release_policy.py` 作为独立白名单；`scripts/audit_release.py` 对候选路径、大小、文本凭据/个人路径模式、Git 可见文件和 ZIP 内容做核对。

```powershell
python scripts/check_package.py
python scripts/audit_release.py --output outputs/release-audit --zip
```

输出包括逐文件 SHA256/大小/类别、候选列表、阻塞事项、ZIP CRC 核验及本地 `ulmvis-developer.zip`。程序不会 stage、commit、创建远程仓库或上传任何文件。后续新增源码/文档时有意更新白名单和 `.gitignore`，不要强制添加数据文件。

包的 `pyproject.toml` 只发现 `ulmvis*`；旧 `src/ulm_viz` 不进入 wheel。`MANIFEST.in` 明确排除旧包/实验/cache/outputs。Wheel 和开发 ZIP 的文件成员会独立审计；开发 ZIP 中不捆绑 Python 虚拟环境或数据。

## 组员工作流

| 方向 | 主要模块 | 协作接口 |
|---|---|---|
| A 数据/算法 | data / analysis / flow | Track、PathBank、DisplayFrame、来源/单位/schema |
| B 渲染 | rendering / spatial / export | SceneAssets、DepthController、camera、owned VTK arrays |
| C 交互/应用 | app / presets | CLI/config、异步 frame generation、状态和 UI |

维护 `main` 稳定分支；以 `feature/...`、`fix/...`、`docs/...` 开 PR。公共接口变化需要跨组评审并更新契约/测试。PR/issue 模板与 Windows CPU CI 已提供。CODEOWNERS 等实际账号明确后再配置，不虚构所有者。

## 发布前必须决定

1. 软件作者/贡献者与学校/导师的发布授权。
2. 项目级软件许可。当前没有指定 MIT/GPL，也没有声明开源。
3. 远程仓库位置、访问成员及 public/private 范围。建议先在权限确认后使用 private 团队仓库。
4. 如将来分发 EXE，单独完成 Qt/FFmpeg/其他二进制的 notices 与许可检查。

数据记录的 CC BY 4.0 已核验；数据许可不决定软件许可。原始数据默认不发布。当前无远程 CI 执行记录：这里只建立 workflow，Windows 本机安装/测试/渲染证据在 [回归结果](regression_results.md)，2026-10-12 补充的 Apple M4 本机证据在 [macOS 验证结果](macos_validation.md)。没有 Windows EXE；其他未列出的操作系统/GPU 驱动未声称已验证。

## 本地维护者入口

当前完整 450 帧 scene 通过 `configs/local/d9_active.json` 绑定，相对路径可随整个工作区移动。该本机配置被忽略：

```powershell
.\.venv\Scripts\ulm-viewer.exe --config configs/local/d9_active.json
```

新组员使用 README 默认三步生成自己的 `outputs/ulmvis/scene`。科学语义和 API 见 [架构](architecture.md)，历史工作见 [实验索引](legacy_experiments.md)。
