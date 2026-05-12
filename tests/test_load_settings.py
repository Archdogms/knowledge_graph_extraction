#!/usr/bin/env python
# -*- coding: utf-8 -*-

from pathlib import Path

import yaml

from knowledge_graph_extraction.scripts.load_settings import PipelineConfig, load_effective_config


def test_load_pipeline_config_example(pipeline_example_dict, tmp_path):
    p = tmp_path / "pipeline.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(pipeline_example_dict, f, allow_unicode=True, default_flow_style=False)
    cfg = load_effective_config(p)
    assert isinstance(cfg, PipelineConfig)
    assert cfg.workspace.name == "workspace"
    assert cfg.pdf_input.name == "input_pdfs"


def test_pipeline_config_absolute_workspace(tmp_path, pipeline_example_dict):
    ws = tmp_path / "myws"
    ws.mkdir()
    d = dict(pipeline_example_dict)
    d["workspace"] = str(ws.resolve())
    p = tmp_path / "c.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(d, f, allow_unicode=True, default_flow_style=False)
    cfg = load_effective_config(p)
    assert cfg.workspace.resolve() == ws.resolve()


def test_load_json_config_still_supported(tmp_path, pipeline_example_dict):
    import json

    p = tmp_path / "legacy.json"
    p.write_text(json.dumps(pipeline_example_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    cfg = load_effective_config(p)
    assert cfg.llm.get("qwen_model")
