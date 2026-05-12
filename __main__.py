#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
入口（三选一，**与「别人克隆你仓库」一致**）：

  A. **推荐（本目录即仓库根）**：安装一次可编辑包，之后任意 cwd 可用 ``-m``：

```bash
cd <本仓库根目录>   # 内含 config/、pipeline/、__main__.py 的这一层
pip install -e .
python -m knowledge_graph_extraction --step all
```

  B. **未安装时**：在本仓库根目录（文件夹名须为 ``knowledge_graph_extraction``，见 ``run_pipeline.py`` 说明）：

```bash
python run_pipeline.py --step all
```

  C. **仍作为大仓库子目录时**：若未 ``pip install -e .``，则 ``python -m`` 需在大仓库根执行（父级在 path 上），这是 **Python 对包名的规则**，不是业务上「必须 cd 去别处干活」；独立拆库后请用 A 或 B。

默认读取本包内 config/pipeline.yaml（明文填写各项，勿用环境变量）。
其它路径：python -m knowledge_graph_extraction --config <路径.yaml> --step all

全流程前若需清空 Neo4j 中旧 :LLMEntity，可加：
  --detach-delete-neo4j-llm-first
（使用当前 yaml 里的 neo4j.uri / user / password / database，需已配置 password）
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _pkg_root() -> Path:
    return Path(__file__).resolve().parent


def _default_config_path() -> Path:
    d = _pkg_root() / "config"
    primary = d / "pipeline.yaml"
    legacy = d / "pipeline.config.example.yaml"
    if primary.is_file():
        return primary
    if legacy.is_file():
        return legacy
    return primary


def _stage(msg: str) -> None:
    print(f"\n{'=' * 14} [pipeline] {msg} {'=' * 14}\n", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="知识图谱构建流水线（全流程可分步）")
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="主配置文件（YAML 推荐，支持 .json；默认 config/pipeline.yaml）",
    )
    ap.add_argument(
        "--step",
        choices=["all", "ocr", "corpus", "llm", "llm-merge", "neo4j"],
        default="all",
        help="执行步骤；llm-merge 仅合并 chunk JSON；neo4j 仅导入已合并结果",
    )
    ap.add_argument(
        "--detach-delete-neo4j-llm-first",
        action="store_true",
        help="在跑各步骤前，按 neo4j 配置连接库并 MATCH (n:LLMEntity) DETACH DELETE n（慎用）",
    )
    ns = ap.parse_args(argv)

    cfg_path = ns.config or _default_config_path()
    if not cfg_path.is_file():
        print(f"未找到配置文件: {cfg_path}")
        print("请使用 --config 指向有效 YAML，或恢复 config/pipeline.yaml（旧版可暂用 pipeline.config.example.yaml）。")
        return 1

    from knowledge_graph_extraction.scripts.load_settings import load_effective_config
    from knowledge_graph_extraction.scripts.ocr_pdfs import run_ocr
    from knowledge_graph_extraction.scripts.prepare_corpus import run_prepare
    from knowledge_graph_extraction.scripts.import_neo4j import (
        detach_delete_llm_from_pipeline_config,
        run_import,
    )
    from knowledge_graph_extraction.pipeline import qwen_ner_runner

    pc = load_effective_config(cfg_path.resolve())
    print(pc.as_summary())
    print()

    if ns.detach_delete_neo4j_llm_first:
        _stage("可选：按配置清空 Neo4j :LLMEntity")
        try:
            detach_delete_llm_from_pipeline_config(pc)
        except Exception as ex:
            print(f"错误: Neo4j 清空失败: {ex}")
            return 1
        print()

    step = ns.step

    if step in ("all", "ocr"):
        _stage("OCR：PDF → txt")
        run_ocr(pc)
        print()

    if step in ("all", "corpus"):
        _stage("语料：txt/md → corpus/*.md + corpus_index.json")
        run_prepare(pc)
        print()

    if step in ("all", "llm"):
        _stage("LLM 抽取与合并")
        if not (pc.llm.get("api_key") or "").strip():
            print("错误: 请在配置文件的 llm.api_key 中填写 DashScope API Key（明文）。")
            return 1
        demo = bool(pc.llm.get("demo", False))
        try:
            qwen_ner_runner.run_job(
                cfg_path,
                demo=demo,
                merge_only=False,
                reset=False,
                model=None,
                chunk_size=None,
                threads=None,
                max_retries=None,
            )
        except qwen_ner_runner.LlmAuthError as ex:
            print(f"错误: {ex}", flush=True)
            return 1
        print()

    if step == "llm-merge":
        _stage("仅合并 LLM chunk 结果")
        qwen_ner_runner.run_job(cfg_path, merge_only=True, reset=False, demo=False)
        print()

    if step in ("all", "neo4j"):
        _stage("Neo4j 导入")
        run_import(pc)
        print()

    print("全部请求步骤已执行完毕。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
