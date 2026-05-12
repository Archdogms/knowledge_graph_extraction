#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从仓库根目录 resource.md 解析本地凭证（测试用，不写入仓库常量）。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resource_md_path() -> Path:
    return repo_root() / "resource.md"


def parse_resource_md(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("URI"):
            m = re.search(r'"([^"]+)"', s)
            if m:
                out["neo4j_uri"] = m.group(1)
        elif s.startswith("USER"):
            m = re.search(r'"([^"]+)"', s)
            if m:
                out["neo4j_user"] = m.group(1)
        elif s.startswith("PASSWORD"):
            m = re.search(r'"([^"]+)"', s)
            if m:
                out["neo4j_password"] = m.group(1)
        elif s.startswith("DATABASE"):
            m = re.search(r'"([^"]+)"', s)
            if m:
                out["neo4j_database"] = m.group(1)
        elif re.match(r"^key:\s*\S+", s, re.I):
            out["dashscope_key"] = s.split(":", 1)[1].strip()
    return out


def load_resource_credentials() -> Optional[Dict[str, Any]]:
    p = resource_md_path()
    if not p.is_file():
        return None
    try:
        return parse_resource_md(p.read_text(encoding="utf-8"))
    except OSError:
        return None
