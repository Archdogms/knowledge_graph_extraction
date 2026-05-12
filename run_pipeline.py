#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
未执行 ``pip install -e .`` 时的兜底入口（不依赖已安装包）：

  cd <本仓库根目录>   # 即克隆下来的这一层；磁盘上文件夹名须为 knowledge_graph_extraction
  python run_pipeline.py --step all

你**始终在本仓库根**操作，无需为了跑命令而 ``cd ..`` 到别处。

**推荐**：在本目录执行一次 ``pip install -e .``，之后任意 cwd 可用
``python -m knowledge_graph_extraction``，也可继续用本脚本。

原理：Python 要求能 ``import knowledge_graph_extraction`` 时，``sys.path`` 上须存在
**名为** ``knowledge_graph_extraction`` 的包目录的**父路径**。本脚本在运行时自动把
当前目录的父目录插入 ``sys.path``，从而在未安装 editable 包时也能导入。
"""

from __future__ import annotations

import sys
from pathlib import Path

_here = Path(__file__).resolve().parent
if _here.name != "knowledge_graph_extraction":
    print(
        "错误: 请将本仓库克隆/命名为文件夹 knowledge_graph_extraction，或改用: pip install -e .",
        file=sys.stderr,
    )
    raise SystemExit(2)
_parent = _here.parent
if str(_parent) not in sys.path:
    sys.path.insert(0, str(_parent))

from knowledge_graph_extraction.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
