#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""仓库内自带测试 PDF：workspace/input_pdfs/风景园林工程.pdf（用于本地 OCR 试跑）。"""

from pathlib import Path

import pytest


def _sample_pdf() -> Path:
    return Path(__file__).resolve().parents[1] / "workspace" / "input_pdfs" / "风景园林工程.pdf"


def test_sample_pdf_present_for_manual_pipeline():
    p = _sample_pdf()
    if not p.is_file():
        pytest.skip("未放置测试 PDF：workspace/input_pdfs/风景园林工程.pdf")
    assert p.suffix.lower() == ".pdf"
    assert p.stat().st_size > 500
