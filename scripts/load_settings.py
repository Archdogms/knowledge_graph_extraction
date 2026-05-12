#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
加载单一配置文件（YAML 或 JSON），解析相对 workspace 的路径。

推荐使用带中文注释的 YAML（如 `config/pipeline.yaml`）；仍支持 .json 以便旧文件过渡。
不使用环境变量，密钥与密码均从配置文件明文读取。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import yaml


def _pkg_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_config_dict(path: Path) -> Dict[str, Any]:
    """根据扩展名加载 YAML 或 JSON。"""
    path = path.resolve()
    suf = path.suffix.lower()
    with open(path, "r", encoding="utf-8") as f:
        if suf == ".json":
            data = json.load(f)
        else:
            data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件格式错误（应为 mapping）: {path}")
    return data


def resolve_path(workspace: Path, p: str | None) -> Path | None:
    if not p or not str(p).strip():
        return None
    raw = str(p).strip()
    expanded = os.path.expanduser(raw)
    pp = Path(expanded)
    if pp.is_absolute():
        return pp.resolve()
    return (workspace / pp).resolve()


class PipelineConfig:
    def __init__(self, config_path: Path, raw: Dict[str, Any] | None = None):
        self.config_path = config_path.resolve()
        self.raw = raw if raw is not None else load_config_dict(self.config_path)
        self.pkg_root = _pkg_root()

        ws = self.raw.get("workspace", "workspace")
        ws_path = Path(str(ws))
        if ws_path.is_absolute():
            self.workspace = ws_path.resolve()
        else:
            self.workspace = (self.pkg_root / ws_path).resolve()

        paths = self.raw.get("paths") or {}
        self.pdf_input = resolve_path(self.workspace, paths.get("pdf_input")) or (
            self.workspace / "input_pdfs"
        )
        self.ocr_output = resolve_path(self.workspace, paths.get("ocr_output")) or (
            self.workspace / "ocr_raw"
        )
        self.corpus_dir = resolve_path(self.workspace, paths.get("corpus")) or (
            self.workspace / "data" / "corpus"
        )
        self.database_dir = resolve_path(self.workspace, paths.get("database")) or (
            self.workspace / "data" / "database"
        )
        self.qwen_output = resolve_path(self.workspace, paths.get("qwen_output")) or (
            self.workspace / "output" / "qwen_extraction"
        )

        extra = paths.get("extra_text_dirs") or []
        self.extra_text_dirs: List[Path] = []
        for item in extra:
            rp = resolve_path(self.workspace, str(item) if item is not None else None)
            if rp:
                self.extra_text_dirs.append(rp)

        self.ocr = dict(self.raw.get("ocr") or {})
        self.corpus = dict(self.raw.get("corpus") or {})
        self.llm = dict(self.raw.get("llm") or {})
        self.neo4j = dict(self.raw.get("neo4j") or {})
        self._apply_default_llm_prompts()
        self._merge_prompts_file()
        self._merge_schema_file()

    @property
    def merged_entities_json(self) -> Path:
        return self.qwen_output / "merged_entities.json"

    @property
    def merged_relations_json(self) -> Path:
        return self.qwen_output / "merged_relations.json"

    def _apply_default_llm_prompts(self) -> None:
        """llm.prompt_entity / llm.prompt_relation 为空时使用包内默认两条 system prompt。"""
        from knowledge_graph_extraction.config.builtin_llm_prompts import (
            DEFAULT_ENTITY_SYSTEM_PROMPT,
            DEFAULT_RELATION_SYSTEM_PROMPT,
        )

        pe = (self.llm.get("prompt_entity") or self.llm.get("system_prompt_entity") or "").strip()
        self.llm["prompt_entity"] = pe if pe else DEFAULT_ENTITY_SYSTEM_PROMPT
        pr = (self.llm.get("prompt_relation") or self.llm.get("system_prompt_relation") or "").strip()
        self.llm["prompt_relation"] = pr if pr else DEFAULT_RELATION_SYSTEM_PROMPT

    def _merge_prompts_file(self) -> None:
        """若 llm.prompts_file 非空且指向 YAML/JSON，则用其中的 prompt_entity / prompt_relation（及可选 extraction_schema）覆盖。"""
        ref = (self.llm.get("prompts_file") or "").strip()
        if not ref:
            return
        path = Path(ref)
        if not path.is_absolute():
            path = (self.pkg_root / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"找不到 llm.prompts_file: {path}")
        extra = load_config_dict(path)
        for k in ("prompt_entity", "prompt_relation"):
            val = extra.get(k)
            if val is not None and str(val).strip():
                self.llm[k] = str(val).strip()
        sch = extra.get("extraction_schema")
        if isinstance(sch, dict) and sch:
            self.llm["extraction_schema"] = sch

    def _merge_schema_file(self) -> None:
        """若 llm.schema_file 指向 YAML/JSON，则用其中的 extraction_schema（或顶层 schema 字段）覆盖。"""
        ref = (self.llm.get("schema_file") or "").strip()
        if not ref:
            return
        path = Path(ref)
        if not path.is_absolute():
            path = (self.pkg_root / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"找不到 llm.schema_file: {path}")
        data = load_config_dict(path)
        if isinstance(data.get("extraction_schema"), dict):
            sch = data["extraction_schema"]
        elif isinstance(data, dict) and "ai_classification_hierarchy" in data:
            sch = data
        else:
            raise ValueError(f"schema_file 需含 extraction_schema 或顶层 ai_classification_hierarchy: {path}")
        self.llm["extraction_schema"] = sch

    def as_summary(self) -> str:
        return "\n".join(
            [
                f"配置文件: {self.config_path}",
                f"工作区: {self.workspace}",
                f"  PDF 输入: {self.pdf_input}",
                f"  OCR 输出: {self.ocr_output}",
                f"  语料目录: {self.corpus_dir}",
                f"  抽取输出: {self.qwen_output}",
                f"  合并实体 JSON: {self.merged_entities_json}",
            ]
        )


def load_effective_config(config_path: Path) -> PipelineConfig:
    return PipelineConfig(config_path.resolve())
