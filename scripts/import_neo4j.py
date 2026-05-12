#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
merged_entities.json / merged_relations.json → Neo4j（Bolt，配置来自 pipeline JSON）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .load_settings import PipelineConfig


def detach_delete_all_llm_nodes(
    uri: str,
    user: str,
    password: str,
    database: str | None,
) -> None:
    """MATCH (n:LLMEntity) DETACH DELETE n（供 CLI / 测试在导入前清空）。"""
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        sess_kw: Dict[str, Any] = {}
        if database:
            sess_kw["database"] = database
        with driver.session(**sess_kw) as session:
            session.run("MATCH (n:LLMEntity) DETACH DELETE n")
    finally:
        driver.close()


def detach_delete_llm_from_pipeline_config(cfg: PipelineConfig) -> None:
    """按 pipeline 中 neo4j 段连接并清空全部 :LLMEntity。"""
    neo = cfg.neo4j
    pwd = (neo.get("password") or "").strip()
    if not pwd:
        raise ValueError("未配置 neo4j.password，无法执行清空")
    uri = str(neo.get("uri") or "bolt://127.0.0.1:7687").strip()
    user = str(neo.get("user") or "neo4j").strip()
    db = str(neo.get("database") or "").strip() or None
    print(f"[Neo4j] 清空 :LLMEntity（database={db!r}）…", flush=True)
    detach_delete_all_llm_nodes(uri, user, pwd, db)
    print("[Neo4j] 已执行 DETACH DELETE LLMEntity。", flush=True)


def _entity_type(e: Dict[str, Any]) -> str:
    return (e.get("type") or e.get("ai_grade_type") or "").strip()


def load_merged(cfg: PipelineConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ent_path = cfg.merged_entities_json
    rel_path = cfg.merged_relations_json
    if not ent_path.is_file():
        raise FileNotFoundError(f"缺少合并实体文件，请先完成 LLM 步骤: {ent_path}")
    if not rel_path.is_file():
        raise FileNotFoundError(f"缺少合并关系文件: {rel_path}")

    entities = json.loads(ent_path.read_text(encoding="utf-8")).get("entities", [])
    relations = json.loads(rel_path.read_text(encoding="utf-8")).get("relations", [])
    return entities, relations


def run_import(cfg: PipelineConfig) -> None:
    try:
        from neo4j import GraphDatabase
    except ImportError as e:
        raise ImportError("请先安装 neo4j 驱动: pip install neo4j") from e

    neo = cfg.neo4j
    if not neo.get("enabled", True):
        print("[Neo4j] 已在配置中禁用 (neo4j.enabled: false)，跳过导入")
        return

    uri = str(neo.get("uri") or "bolt://127.0.0.1:7687").strip()
    user = str(neo.get("user") or "neo4j").strip()
    password = str(neo.get("password") or "").strip()
    database = str(neo.get("database") or "").strip() or None
    clear_first = bool(neo.get("clear_before_import", False))

    if not password:
        raise ValueError("未配置 neo4j.password：请在配置文件的 neo4j.password 中填写明文密码。")

    entities, relations = load_merged(cfg)
    name_set = {e.get("name", "").strip() for e in entities if e.get("name", "").strip()}

    def rel_text(r: Dict[str, Any]) -> str:
        return (r.get("relation_text") or r.get("relation") or "").strip()

    relations = [r for r in relations if r.get("source") in name_set and r.get("target") in name_set and rel_text(r)]

    driver = GraphDatabase.driver(uri, auth=(user, password))

    def clear_graph(tx):
        tx.run("MATCH (n:LLMEntity) DETACH DELETE n")

    def add_entity(tx, e: Dict[str, Any], i: int):
        tx.run(
            """
            MERGE (n:LLMEntity {id: $id})
            SET n.name = $name, n.type = $type, n.description = $desc,
                n.confidence = $conf, n.mentions = $mentions, n.is_anchor = $anchor
            """,
            id=i + 1,
            name=e.get("name", "").strip(),
            type=_entity_type(e),
            desc=(e.get("description") or "")[:500],
            conf=float(e.get("confidence", 0.8)),
            mentions=int(e.get("mentions", 0)),
            anchor=bool(e.get("is_anchor")),
        )

    def add_relation(tx, r: Dict[str, Any]):
        rt = rel_text(r)
        tx.run(
            """
            MATCH (a:LLMEntity {name: $src})
            MATCH (b:LLMEntity {name: $tgt})
            CREATE (a)-[rel:REL]->(b)
            SET rel.rel_type = $rel_type, rel.confidence = $conf, rel.evidence = $evidence
            """,
            src=r["source"],
            tgt=r["target"],
            rel_type=rt,
            conf=float(r.get("confidence", 0.8)),
            evidence=(r.get("evidence") or "")[:500],
        )

    sess_kw: Dict[str, Any] = {}
    if database:
        sess_kw["database"] = database

    with driver.session(**sess_kw) as session:
        db_hint = database or "（默认库，与 Neo4j 4 / 单库部署一致）"
        print(f"[Neo4j] 使用逻辑库 database={db_hint!s} 写入；Browser 须切到该库才能看到数据。", flush=True)
        if clear_first:
            print("[Neo4j] clear_before_import=true，删除所有 LLMEntity 节点…")
            session.execute_write(clear_graph)

        print("[Neo4j] 创建约束…")
        try:
            session.run(
                "CREATE CONSTRAINT llm_entity_id IF NOT EXISTS FOR (n:LLMEntity) REQUIRE n.id IS UNIQUE"
            )
        except Exception as ex:
            print(f"  （约束可能已存在或版本语法不同）{ex}")

        print("[Neo4j] 导入节点…")
        n_ok = 0
        for i, e in enumerate(entities):
            if not e.get("name", "").strip():
                continue
            session.execute_write(add_entity, e, i)
            n_ok += 1
            if n_ok % 500 == 0:
                print(f"  已写入 {n_ok} 个实体")

        print("[Neo4j] 导入关系…")
        for j, r in enumerate(relations):
            try:
                session.execute_write(add_relation, r)
            except Exception as ex:
                print(f"  跳过关系 {r.get('source')}->{r.get('target')}: {ex}")
            if (j + 1) % 500 == 0:
                print(f"  已写入 {j + 1} 条关系")

    driver.close()
    print(f"[Neo4j] 完成。实体 {len([e for e in entities if e.get('name')])}，有效关系 {len(relations)}")
    print(
        f"  请在 Neo4j Browser 左上角选择逻辑库「{database or '默认'}」后再执行示例查询。",
        flush=True,
    )
    print("  示例查询: MATCH (n:LLMEntity)-[r:REL]-(m) RETURN n,r,m LIMIT 100")


def run_import_cli(pipeline_config: Path) -> None:
    from .load_settings import load_effective_config

    cfg = load_effective_config(pipeline_config.resolve())
    run_import(cfg)
