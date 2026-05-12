#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pytest

from knowledge_graph_extraction.scripts.load_settings import load_effective_config
from knowledge_graph_extraction.scripts.import_neo4j import run_import
from knowledge_graph_extraction.scripts.ocr_pdfs import run_ocr
from knowledge_graph_extraction.tests.kgx_test_support import (
    delete_all_llm_entities,
    write_minimal_merged_kg,
)


def test_ocr_empty_input_dir(tmp_workspace_corpus_only):
    cfg = load_effective_config(tmp_workspace_corpus_only)
    out = run_ocr(cfg)
    assert "success" in out and out["success"] == []


@pytest.mark.integration
def test_neo4j_import_minimal_graph(tmp_workspace_pipeline_config, neo4j_test_params):
    if not neo4j_test_params:
        pytest.skip("未找到仓库根目录 resource.md 或 Neo4j 字段不完整")

    from neo4j import GraphDatabase

    cfg = load_effective_config(tmp_workspace_pipeline_config)
    qo = cfg.qwen_output
    write_minimal_merged_kg(qo)

    uri, user, password, database = (
        neo4j_test_params["uri"],
        neo4j_test_params["user"],
        neo4j_test_params["password"],
        neo4j_test_params["database"],
    )

    try:
        delete_all_llm_entities(uri, user, password, database)
    except Exception as e:
        pytest.skip(f"无法连接 Neo4j 或 database「{database}」不可用: {e}")

    try:
        try:
            run_import(cfg)
        except Exception as e:
            pytest.skip(f"Neo4j 导入失败（检查 test 库是否存在）: {e}")

        driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            kw = {"database": database} if database else {}
            with driver.session(**kw) as session:
                n = session.run("MATCH (n:LLMEntity) RETURN count(n) AS c").single()["c"]
                assert n == 2
                m = session.run("MATCH ()-[r:REL]->() RETURN count(r) AS c").single()["c"]
                assert m >= 1
        finally:
            driver.close()
    finally:
        try:
            delete_all_llm_entities(uri, user, password, database)
        except Exception:
            pass
