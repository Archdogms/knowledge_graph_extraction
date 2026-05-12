#!/usr/bin/env python
# -*- coding: utf-8 -*-

from knowledge_graph_extraction.tests.resource_parser import parse_resource_md


def test_parse_resource_md_extracts_neo4j_fields():
    text = """
阿里百炼千问资源
key:sk-testplaceholder

neo4j资源
URI = "bolt://127.0.0.1:7687"
USER = "neo4j"
PASSWORD = "secret-local-only"
DATABASE = "nanhaiknowledgegraph"
"""
    d = parse_resource_md(text)
    assert d["neo4j_uri"] == "bolt://127.0.0.1:7687"
    assert d["neo4j_user"] == "neo4j"
    assert d["neo4j_password"] == "secret-local-only"
    assert d["neo4j_database"] == "nanhaiknowledgegraph"
    assert d["dashscope_key"] == "sk-testplaceholder"
