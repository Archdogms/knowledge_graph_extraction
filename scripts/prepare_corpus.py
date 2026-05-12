#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
OCR 文本与额外目录 → 统一语料 .md + corpus_index.json

路径全部来自 PipelineConfig（相对 workspace），不写死项目根目录。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .load_settings import PipelineConfig


def build_frontmatter(meta: dict) -> str:
    lines = ["---"]
    for k, v in meta.items():
        lines.append(f"{k}: {v}")
    lines.append("---")
    lines.append("")
    return "\n".join(lines)


def _iter_text_files(root: Path) -> List[Path]:
    out: List[Path] = []
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".md", ".txt"):
            out.append(p)
    return out


def _collect_sources(cfg: PipelineConfig) -> List[Tuple[Path, str, str]]:
    """返回 (path, origin_tag, category_tag) 列表，顺序稳定。"""
    items: List[Tuple[Path, str, str]] = []

    if cfg.ocr_output.is_dir():
        raw_txt = list(cfg.ocr_output.glob("*.txt")) + list(cfg.ocr_output.glob("*.TXT"))
        seen_txt: Dict[Path, Path] = {}
        for p in raw_txt:
            seen_txt[p.resolve()] = p
        for p in sorted(seen_txt.values(), key=lambda x: x.name.lower()):
            items.append((p, "ocr_pdf", "ocr_text"))

    for extra in cfg.extra_text_dirs:
        label = extra.name
        for p in _iter_text_files(extra):
            items.append((p, f"extra:{label}", "user_text"))

    return items


def prepare_corpus(cfg: PipelineConfig) -> Dict[str, Any]:
    min_chars = int(cfg.corpus.get("min_chars", 200))
    default_source = str(cfg.corpus.get("default_source_tag", "pipeline"))

    cfg.corpus_dir.mkdir(parents=True, exist_ok=True)

    sources = _collect_sources(cfg)
    print(f"[语料] 收集到 {len(sources)} 个源文件，开始写入 corpus …", flush=True)
    if not sources:
        print("[语料] 未发现可整理文本（检查 ocr_raw 与 extra_text_dirs）")
        index_path = cfg.corpus_dir / "corpus_index.json"
        payload = {"total": 0, "prepared_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "files": []}
        index_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    index: List[Dict[str, Any]] = []
    serial = 1

    for src_path, origin, category in sources:
        ext = src_path.suffix.lower()
        src_name = src_path.stem
        clean_name = src_name if len(src_name) <= 80 else src_name[:80]
        safe_stem = re.sub(r'[<>:"/\\|?*]', "_", clean_name)
        corpus_name = f"{serial:03d}_{safe_stem}.md"
        corpus_path = cfg.corpus_dir / corpus_name

        content = src_path.read_text(encoding="utf-8", errors="ignore")
        char_count = len(content)
        if char_count < min_chars:
            print(f"  跳过 (过短 {char_count} 字): {src_path.name}")
            continue

        try:
            rel_op = str(src_path.relative_to(cfg.workspace))
        except ValueError:
            rel_op = str(src_path)
        meta = {
            "title": src_name,
            "source": origin if origin else default_source,
            "category": category,
            "original_format": ext,
            "char_count": char_count,
            "corpus_id": f"C{serial:03d}",
            "prepared_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "original_path": rel_op,
        }

        if ext == ".txt":
            output_content = build_frontmatter(meta) + content
        else:
            if content.startswith("---"):
                output_content = content
            else:
                output_content = build_frontmatter(meta) + content

        corpus_path.write_text(output_content, encoding="utf-8")

        index.append(
            {
                "corpus_id": meta["corpus_id"],
                "filename": corpus_name,
                "title": src_name,
                "source": meta["source"],
                "category": category,
                "char_count": char_count,
                "original_path": meta["original_path"],
                "status": "ready",
            }
        )
        print(f"  [{serial:03d}] {corpus_name} ({char_count:,} 字)")
        serial += 1

    payload = {
        "total": len(index),
        "prepared_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "files": index,
    }
    index_path = cfg.corpus_dir / "corpus_index.json"
    index_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[语料] 完成 {len(index)} 篇 → {cfg.corpus_dir}")
    print(f"[语料] 索引: {index_path}")
    return payload


def run_prepare(cfg: PipelineConfig) -> Dict[str, Any]:
    return prepare_corpus(cfg)
