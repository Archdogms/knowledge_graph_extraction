#!/usr/bin/env python
# -*- coding: utf-8 -*-

from pathlib import Path

import yaml

from knowledge_graph_extraction.config.builtin_llm_prompts import (
    DEFAULT_ENTITY_SYSTEM_PROMPT,
    DEFAULT_RELATION_SYSTEM_PROMPT,
)
from knowledge_graph_extraction.pipeline import qwen_ner_runner
from knowledge_graph_extraction.scripts.load_settings import load_effective_config


def test_pipeline_config_merges_empty_prompts(tmp_path, pipeline_example_dict):
    d = yaml.safe_load(yaml.dump(pipeline_example_dict, allow_unicode=True))
    d["llm"] = dict(d["llm"])
    d["llm"]["prompts_file"] = ""
    p = tmp_path / "p.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(d, f, allow_unicode=True, default_flow_style=False)
    pc = load_effective_config(p)
    assert len(pc.llm.get("prompt_entity", "")) > 100
    assert len(pc.llm.get("prompt_relation", "")) > 100
    assert pc.llm["prompt_entity"] == DEFAULT_ENTITY_SYSTEM_PROMPT
    assert pc.llm["prompt_relation"] == DEFAULT_RELATION_SYSTEM_PROMPT


def test_configure_prompts_updates_globals():
    qwen_ner_runner.configure_prompts(
        {
            "prompt_entity": "实体测试提示词唯一内容",
            "prompt_relation": "关系测试提示词唯一内容",
        }
    )
    assert qwen_ner_runner.ENTITY_SYSTEM_PROMPT == "实体测试提示词唯一内容"
    assert qwen_ner_runner.RELATION_SYSTEM_PROMPT == "关系测试提示词唯一内容"
    qwen_ner_runner.configure_prompts(
        {"prompt_entity": DEFAULT_ENTITY_SYSTEM_PROMPT, "prompt_relation": DEFAULT_RELATION_SYSTEM_PROMPT}
    )


def test_prompts_file_overrides_builtin(tmp_path, pipeline_example_dict):
    kgx = Path(__file__).resolve().parents[1]
    prompts_path = kgx / "config" / "prompts.yaml"
    assert prompts_path.is_file()
    d = yaml.safe_load(yaml.dump(pipeline_example_dict, allow_unicode=True))
    d["llm"]["prompts_file"] = str(prompts_path.resolve())
    d["llm"]["prompt_entity"] = ""
    d["llm"]["prompt_relation"] = ""
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump(d, allow_unicode=True, default_flow_style=False), encoding="utf-8")
    pc = load_effective_config(p)
    assert "风景园林" in pc.llm["prompt_entity"]
    assert "风景园林" in pc.llm["prompt_relation"]
