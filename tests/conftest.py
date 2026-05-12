#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Neo4j 集成测试使用 database「test」，仅清理 :LLMEntity。
连接信息来自仓库根目录 resource.md（本地文件，勿提交密钥）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pytest
import yaml

from knowledge_graph_extraction.tests.resource_parser import load_resource_credentials


@pytest.fixture(scope="session")
def resource_credentials() -> Optional[Dict[str, Any]]:
    return load_resource_credentials()


@pytest.fixture(scope="session")
def neo4j_test_params(resource_credentials) -> Optional[Dict[str, str]]:
    if not resource_credentials:
        return None
    pwd = resource_credentials.get("neo4j_password")
    uri = resource_credentials.get("neo4j_uri")
    user = resource_credentials.get("neo4j_user")
    if not (pwd and uri and user):
        return None
    return {
        "uri": uri,
        "user": user,
        "password": pwd,
        "database": "test",
    }


@pytest.fixture
def pipeline_example_dict() -> Dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    p = root / "config" / "pipeline.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def tmp_workspace_pipeline_config(tmp_path, pipeline_example_dict, neo4j_test_params) -> Path:
    ws = tmp_path / "ws"
    for sub in ("input_pdfs", "ocr_raw", "data/corpus", "data/database", "output/qwen_extraction"):
        (ws / sub).mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(yaml.dump(pipeline_example_dict, allow_unicode=True))
    cfg["workspace"] = str(ws.resolve())
    if neo4j_test_params:
        cfg["neo4j"] = {
            "enabled": True,
            "uri": neo4j_test_params["uri"],
            "user": neo4j_test_params["user"],
            "password": neo4j_test_params["password"],
            "database": neo4j_test_params["database"],
            "clear_before_import": True,
        }
    out = tmp_path / "pipeline.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, default_flow_style=False)
    return out


@pytest.fixture
def tmp_workspace_corpus_only(tmp_path, pipeline_example_dict) -> Path:
    """不依赖 resource.md 的临时 workspace + 配置。"""
    ws = tmp_path / "ws2"
    for sub in ("input_pdfs", "ocr_raw", "data/corpus", "data/database", "output/qwen_extraction"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(yaml.dump(pipeline_example_dict, allow_unicode=True))
    cfg["workspace"] = str(ws.resolve())
    p = tmp_path / "pipeline2.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, default_flow_style=False)
    return p
