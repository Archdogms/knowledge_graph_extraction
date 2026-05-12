#!/usr/bin/env python
# -*- coding: utf-8 -*-

from knowledge_graph_extraction.scripts.load_settings import load_effective_config
from knowledge_graph_extraction.scripts.prepare_corpus import run_prepare


def test_prepare_corpus_from_ocr_txt(tmp_workspace_corpus_only):
    cfg = load_effective_config(tmp_workspace_corpus_only)
    txt = "测" * 250
    ocr_dir = cfg.ocr_output
    ocr_dir.mkdir(parents=True, exist_ok=True)
    (ocr_dir / "unit_sample.txt").write_text(txt, encoding="utf-8")

    run_prepare(cfg)
    idx = cfg.corpus_dir / "corpus_index.json"
    assert idx.is_file()
    import json

    data = json.loads(idx.read_text(encoding="utf-8"))
    assert data["total"] >= 1
    assert any("unit_sample" in f.get("title", "") for f in data["files"])


def test_prepare_corpus_skips_short_file(tmp_workspace_corpus_only):
    cfg = load_effective_config(tmp_workspace_corpus_only)
    ocr_dir = cfg.ocr_output
    ocr_dir.mkdir(parents=True, exist_ok=True)
    (ocr_dir / "short.txt").write_text("短", encoding="utf-8")

    run_prepare(cfg)
    import json

    data = json.loads((cfg.corpus_dir / "corpus_index.json").read_text(encoding="utf-8"))
    titles = [f.get("title") for f in data["files"]]
    assert "short" not in titles
