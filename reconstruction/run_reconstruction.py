"""一键运行当前版本：MAT 轨迹 → 密度分割 → 连续网络 → 不缩放、无上限管状模型。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    """按顺序调用原有三个重建阶段；默认结果写入指定本地工作目录。"""
    source = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=source, help="本地工作目录，内部放置 tracks/*.mat")
    parser.add_argument("--stage", choices=("all", "full-space", "continuous", "tubular"), default="all", help="默认运行全部阶段；也可单独运行某一阶段")
    parser.add_argument("--config", type=Path, help="可选：第一阶段的分割配置 JSON")
    args = parser.parse_args()
    root = args.root.resolve()
    baseline = root / "outputs/full_space_20um"
    tubular = root / "outputs/no_scale_no_cap"
    stages = ["full-space", "continuous", "tubular"] if args.stage == "all" else [args.stage]

    # 完整重建使用新目录，避免旧缓存或另一组参数悄悄混入结果。
    if "full-space" in stages:
        tracks = sorted((root / "tracks").glob("*.mat"))
        if not 1 <= len(tracks) <= 16:
            parser.error("请在工作目录 tracks 下放入 1–16 个小写 .mat 文件；默认种子要求至少 4 个文件")
        if baseline.exists():
            parser.error("outputs/full_space_20um 已存在；请使用新的本地工作目录运行完整重建")
    if "continuous" in stages and tubular.exists():
        parser.error("outputs/no_scale_no_cap 已存在；连续性重建需要新的输出目录")
    if args.config and "full-space" not in stages:
        parser.error("--config 只适用于 all 或 full-space 阶段")

    commands = {
        "full-space": [sys.executable, str(source / "rebuild_full_space.py"), "--root", str(root)],
        "continuous": [sys.executable, str(source / "rebuild_continuous.py"), "--root", str(root)],
        # 不额外传半径选项：验证并使用源码本身的默认值 1.0 / 0.022 mm / None。
        "tubular": [sys.executable, str(source / "rebuild_tubular.py"), "--root", str(root)],
    }
    if args.config:
        commands["full-space"] += ["--config", str(args.config.resolve())]
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["MPLCONFIGDIR"] = str(root / "cache/ulmvis/matplotlib")
    environment["PYVISTA_USERDATA_PATH"] = str(root / "cache/ulmvis/pyvista")
    for stage in stages:
        print(f"开始阶段：{stage}", flush=True)
        subprocess.run(commands[stage], check=True, env=environment)
    print(f"已完成所选阶段。工作目录：{root}", flush=True)
    if "tubular" in stages:
        print(f"模型输出：{tubular / 'assets'}", flush=True)


if __name__ == "__main__":
    main()
