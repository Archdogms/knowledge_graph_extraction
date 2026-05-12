#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PDF → 纯文本（RapidOCR + PyMuPDF 渲染），路径全部由 PipelineConfig 提供。
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

from .load_settings import PipelineConfig

# 多进程 worker 内复用的 RapidOCR（每子进程 initializer 里创建一次）
_MP_OCR: Any = None


def count_cjk(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def _mp_init_ocr_worker() -> None:
    global _MP_OCR
    from rapidocr_onnxruntime import RapidOCR

    _MP_OCR = RapidOCR()


def _mp_ocr_single_page(task: tuple[str, int, int]) -> tuple[int, str]:
    """子进程：打开 PDF 的一页 → PNG → RapidOCR。返回 (页码, 文本)。"""
    pdf_str, page_num, dpi = task
    import fitz

    global _MP_OCR
    text = ""
    doc = fitz.open(pdf_str)
    try:
        page = doc[page_num]
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
    finally:
        doc.close()
    try:
        result, _ = _MP_OCR(img_bytes)
        if result:
            text = "\n".join([line[1] for line in result])
    except Exception:
        pass
    return page_num, text


def _ocr_pdf_sequential(
    pdf_path: Path, ocr_engine: Any, dpi: int, page_limit: int
) -> str:
    import fitz
    from tqdm import tqdm

    doc = fitz.open(pdf_path)
    all_text: List[str] = []
    stem = pdf_path.stem[:36]
    bar = tqdm(
        range(page_limit),
        desc=f"OCR「{stem}」",
        unit="页",
        leave=True,
        ncols=100,
        dynamic_ncols=False,
    )
    try:
        for page_num in bar:
            page = doc[page_num]
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat)
            img_bytes = pix.tobytes("png")
            try:
                result, _ = ocr_engine(img_bytes)
                if result:
                    page_text = "\n".join([line[1] for line in result])
                    all_text.append(page_text)
            except Exception:
                pass
    finally:
        bar.close()
        doc.close()
    return "\n\n".join(all_text)


def _ocr_pdf_parallel(
    pdf_path: Path, dpi: int, page_limit: int, workers: int
) -> str:
    from tqdm import tqdm

    n_workers = max(1, min(workers, page_limit))
    pdf_str = str(pdf_path.resolve())
    tasks = [(pdf_str, p, dpi) for p in range(page_limit)]
    stem = pdf_path.stem[:36]
    page_nonempty: Dict[int, str] = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_mp_init_ocr_worker) as pool:
        futures = [pool.submit(_mp_ocr_single_page, t) for t in tasks]
        bar = tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"OCR「{stem}」×{n_workers}进程",
            unit="页",
            leave=True,
            ncols=100,
            dynamic_ncols=False,
        )
        try:
            for fut in bar:
                idx, chunk = fut.result()
                if chunk:
                    page_nonempty[idx] = chunk
        finally:
            bar.close()
    ordered = [page_nonempty[i] for i in range(page_limit) if i in page_nonempty]
    return "\n\n".join(ordered)


def ocr_pdf(
    pdf_path: Path,
    ocr_engine: Any | None,
    dpi: int,
    max_pages: int | None = None,
    *,
    workers: int = 1,
) -> str:
    import fitz

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    doc.close()
    page_limit = total_pages
    if max_pages is not None and max_pages > 0:
        page_limit = min(total_pages, max_pages)

    if page_limit <= 0:
        return ""
    if workers <= 1 or page_limit <= 1:
        eng = ocr_engine
        if eng is None:
            from rapidocr_onnxruntime import RapidOCR

            eng = RapidOCR()
        return _ocr_pdf_sequential(pdf_path, eng, dpi, page_limit)

    return _ocr_pdf_parallel(pdf_path, dpi, page_limit, workers)


def run_ocr(cfg: PipelineConfig) -> Dict[str, Any]:
    from rapidocr_onnxruntime import RapidOCR

    dpi = int(cfg.ocr.get("dpi", 200))
    skip_existing = bool(cfg.ocr.get("skip_existing", True))
    min_cjk = int(cfg.ocr.get("min_cjk_chars", 500))
    raw_max = cfg.ocr.get("max_pages")
    max_pages: int | None = None
    if raw_max is not None:
        try:
            mp = int(raw_max)
            max_pages = mp if mp > 0 else None
        except (TypeError, ValueError):
            max_pages = None

    raw_workers = cfg.ocr.get("workers", cfg.ocr.get("parallel_workers", 1))
    try:
        workers = max(1, int(raw_workers))
    except (TypeError, ValueError):
        workers = 1

    cfg.pdf_input.mkdir(parents=True, exist_ok=True)
    cfg.ocr_output.mkdir(parents=True, exist_ok=True)

    raw = list(cfg.pdf_input.glob("*.pdf")) + list(cfg.pdf_input.glob("*.PDF"))
    uniq: Dict[Path, Path] = {}
    for p in raw:
        uniq[p.resolve()] = p
    pdfs = sorted(uniq.values(), key=lambda x: x.name.lower())
    if not pdfs:
        print(f"[OCR] 未在目录中发现 PDF: {cfg.pdf_input}")
        return {"success": [], "failed": [], "skipped": []}

    ocr_engine: Any | None = RapidOCR() if workers <= 1 else None
    results: Dict[str, List] = {"success": [], "failed": [], "skipped": []}

    for i, pdf_path in enumerate(pdfs):
        stem = pdf_path.stem
        out_path = cfg.ocr_output / f"{stem}.txt"

        if skip_existing and out_path.is_file():
            cjk = count_cjk(out_path.read_text(encoding="utf-8", errors="ignore"))
            if cjk >= min_cjk:
                print(f"[{i + 1}/{len(pdfs)}] {pdf_path.name} 已存在有效文本 ({cjk} 汉字)，跳过")
                results["skipped"].append({"file": pdf_path.name, "cjk": cjk})
                continue

        import fitz as _fitz

        _doc = _fitz.open(pdf_path)
        _np = len(_doc)
        _doc.close()
        lim = max_pages if (max_pages is not None and max_pages > 0) else _np
        lim = min(_np, lim)
        print(
            f"[{i + 1}/{len(pdfs)}] OCR: {pdf_path.name}（全书 {_np} 页，本次处理 {lim} 页"
            f"{f'，{workers} 进程并行' if workers > 1 else ''}）…",
            flush=True,
        )
        text = ocr_pdf(
            pdf_path, ocr_engine, dpi=dpi, max_pages=max_pages, workers=workers
        )
        cjk = count_cjk(text)
        if cjk >= min_cjk:
            out_path.write_text(text, encoding="utf-8")
            print(f" → {cjk} 汉字 → {out_path.name}")
            results["success"].append({"file": pdf_path.name, "cjk": cjk, "output": out_path.name})
        else:
            print(f" → 仅 {cjk} 汉字，视为失败")
            results["failed"].append({"file": pdf_path.name, "cjk": cjk})

    report = cfg.ocr_output / "ocr_report.json"
    report.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OCR] 报告已写入: {report}")
    return results
