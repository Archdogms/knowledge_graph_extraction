#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
全链路自动化 = 与真实使用者相同：subprocess 只调仓库根目录下的入口脚本

  python run_pipeline.py --step all --config config/pipeline.yaml

``run_pipeline.py`` 与 ``python -m knowledge_graph_extraction``（在 ``pip install -e .`` 之后）
共用 ``__main__.main``，不在测试里复制 OCR/语料/LLM 编排。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.integration
def test_full_pipeline_invokes_same_cli_as_users() -> None:
    if os.environ.get("RUN_KGX_FULL_E2E") != "1":
        pytest.skip(
            "日常请在本仓库根目录执行: python run_pipeline.py --step all "
            "（或先 pip install -e . 再 python -m knowledge_graph_extraction）。"
            "自动化代跑请设 RUN_KGX_FULL_E2E=1。"
        )

    here = Path(__file__).resolve()
    kgx = here.parents[1]
    cfg = kgx / "config" / "pipeline.yaml"
    runner = kgx / "run_pipeline.py"
    if not cfg.is_file() or not runner.is_file():
        pytest.skip("缺少 config/pipeline.yaml 或 run_pipeline.py")

    cmd = [
        sys.executable,
        str(runner),
        "--step",
        "all",
        "--config",
        str(cfg),
    ]
    if os.environ.get("RUN_KGX_WIPE_NEO4J") == "1":
        cmd.append("--detach-delete-neo4j-llm-first")

    subprocess.run(cmd, cwd=str(kgx), check=True)
