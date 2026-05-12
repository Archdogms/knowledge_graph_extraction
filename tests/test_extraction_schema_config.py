#!/usr/bin/env python
# -*- coding: utf-8 -*-

from pathlib import Path

import yaml

from knowledge_graph_extraction.config.builtin_extraction_schema import BUILTIN_DEFAULT_SCHEMA
from knowledge_graph_extraction.pipeline import qwen_ner_runner as q
from knowledge_graph_extraction.scripts.load_settings import load_effective_config


def test_minimal_schema_validate_entity(tmp_path, pipeline_example_dict):
    kgx = Path(__file__).resolve().parents[1]
    example = kgx / "config" / "extraction_schema.minimal.example.yaml"
    assert example.is_file()
    d = yaml.safe_load(yaml.dump(pipeline_example_dict, allow_unicode=True))
    d["llm"]["extraction_schema"] = yaml.safe_load(example.read_text(encoding="utf-8"))["extraction_schema"]
    d["llm"]["use_builtin_extraction_schema"] = False
    p = tmp_path / "sc.yaml"
    p.write_text(yaml.safe_dump(d, allow_unicode=True, default_flow_style=False), encoding="utf-8")
    pc = load_effective_config(p)
    try:
        q.configure_extraction_schema(dict(pc.llm))
        ent = {
            "name": "测试概念",
            "ai_grade_label": "知识图谱-实体类",
            "ai_grade_type": "概念",
            "official_label": "",
            "official_type": "",
            "description": "用于单元测试的占位描述句子足够长",
            "confidence": 0.85,
        }
        assert q.validate_entity(ent)
    finally:
        q.apply_extraction_schema(BUILTIN_DEFAULT_SCHEMA)


def test_builtin_schema_when_no_override(tmp_path, pipeline_example_dict):
    p = tmp_path / "d.yaml"
    p.write_text(
        yaml.safe_dump(pipeline_example_dict, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )
    pc = load_effective_config(p)
    q.configure_extraction_schema(dict(pc.llm))
    assert "D4 传承场所与活动场地" in q.AI_ENTITY_TYPES
