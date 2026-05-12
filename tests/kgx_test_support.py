#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试辅助函数（不含密钥常量）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def write_minimal_merged_kg(qwen_out: Path) -> None:
    ents: Dict[str, Any] = {
        "total": 2,
        "entities": [
            {
                "name": "链路测试实体甲",
                "ai_grade_type": "D2 镇街圩市空间",
                "description": "单元测试占位描述用于全链路验证不少于若干字",
                "confidence": 0.9,
                "mentions": 1,
                "is_anchor": False,
            },
            {
                "name": "链路测试实体乙",
                "ai_grade_type": "D2 镇街圩市空间",
                "description": "单元测试占位描述用于全链路验证不少于若干字",
                "confidence": 0.9,
                "mentions": 1,
                "is_anchor": False,
            },
        ],
    }
    rels: Dict[str, Any] = {
        "total": 1,
        "relations": [
            {
                "source": "链路测试实体甲",
                "target": "链路测试实体乙",
                "relation_text": "毗邻",
                "relation_group": "空间关联",
                "evidence": "测试证据：甲乙两地相邻记载用于满足关系抽取字段长度",
                "confidence": 0.85,
            }
        ],
    }
    qwen_out.mkdir(parents=True, exist_ok=True)
    (qwen_out / "merged_entities.json").write_text(
        json.dumps(ents, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (qwen_out / "merged_relations.json").write_text(
        json.dumps(rels, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def delete_all_llm_entities(uri: str, user: str, password: str, database: str) -> None:
    from knowledge_graph_extraction.scripts.import_neo4j import detach_delete_all_llm_nodes

    detach_delete_all_llm_nodes(uri, user, password, database or None)
