#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
阿里千问智能实体/关系抽取流水线 v3（knowledge_graph_extraction 内嵌副本）

与仓库根目录 `code/processing/qwen_ner_multithread.py` 逻辑对齐，供标准化流程调用。
路径与 API Key 由 `configure_pipeline_paths` + pipeline 配置文件（YAML/JSON）提供，不读环境变量。

命令行入口请使用：`python -m knowledge_graph_extraction`；调试抽取见
`python -m knowledge_graph_extraction.pipeline.qwen_ner_runner --pipeline-config path/to/pipeline.yaml`。
"""

import os
import re
import json
import time
import shutil
import argparse
import hashlib
import threading
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional

try:
    from tqdm import tqdm
except ImportError:
    print("请安装 tqdm: pip install tqdm")
    raise SystemExit(1)

from openai import OpenAI, APIError, RateLimitError


class LlmAuthError(RuntimeError):
    """DashScope / OpenAI 兼容接口返回的认证类错误（如 401 invalid_api_key），重试无效。"""


def _api_error_should_abort_no_retry(e: BaseException) -> bool:
    """401/403 或 invalid_api_key：换密钥前重试只会浪费时间。"""
    sc = getattr(e, "status_code", None)
    if isinstance(sc, int) and sc in (401, 403):
        return True
    msg = str(e)
    if "Error code: 401" in msg or "Error code: 403" in msg:
        return True
    low = msg.lower()
    if "invalid_api_key" in low:
        return True
    if "incorrect api key" in low:
        return True
    return False


try:
    from opencc import OpenCC
    _t2s_converter = OpenCC("t2s")
    def to_simplified(text: str) -> str:
        """繁体→简体转换"""
        return _t2s_converter.convert(text) if text else text
except ImportError:
    print("提示: 未安装 opencc-python-reimplemented，繁简转换不可用 (pip install opencc-python-reimplemented)")
    def to_simplified(text: str) -> str:
        return text

# ════════════════════ 路径（由 configure_pipeline_paths 注入，禁止写死机器路径）════════

CORPUS_DIR = ""
DB_DIR = ""
OUTPUT_DIR = ""
ENTITY_DIR = ""
RELATION_DIR = ""
PROGRESS_PATH = ""
LOG_PATH = ""


def configure_pipeline_paths(corpus_dir: Path, database_dir: Path, qwen_output_dir: Path) -> None:
    """在运行抽取/合并前调用，所有目录相对于各机器上的 workspace 配置解析为绝对路径。"""
    global CORPUS_DIR, DB_DIR, OUTPUT_DIR, ENTITY_DIR, RELATION_DIR, PROGRESS_PATH, LOG_PATH
    out = qwen_output_dir.resolve()
    CORPUS_DIR = str(corpus_dir.resolve())
    DB_DIR = str(database_dir.resolve())
    OUTPUT_DIR = str(out)
    ENTITY_DIR = str(out / "entities")
    RELATION_DIR = str(out / "relations")
    PROGRESS_PATH = str(out / "progress.json")
    LOG_PATH = str(out / "extraction_log.log")

DEFAULT_MODEL = "qwen-plus"
DEFAULT_CHUNK_SIZE = 800
MERGE_MIN_MENTIONS = 2
CHUNK_OVERLAP = 50
DEFAULT_THREADS = 4
DEFAULT_MAX_RETRIES = 5
DEFAULT_RETRY_DELAY = 2.0

_progress_lock = threading.Lock()
_log_lock = threading.Lock()
_wid_lock = threading.Lock()
_worker_seq = [0]

client: Optional[OpenAI] = None
RUNTIME_MODEL = DEFAULT_MODEL
# 供 401 诊断（不含完整密钥）
RUNTIME_BASE_URL: str = ""
RUNTIME_API_KEY_FINGERPRINT: str = ""
# DashScope 兼容 OpenAI 接口：Qwen3 等需显式传 enable_thinking；关闭深度思考可明显加快抽取
CHAT_COMPLETION_EXTRA_BODY: Optional[Dict[str, Any]] = None


def _pool_init_worker():
    with _wid_lock:
        i = _worker_seq[0]
        _worker_seq[0] += 1
    threading.current_thread()._qwen_wid = i


def _worker_slot() -> int:
    return int(getattr(threading.current_thread(), "_qwen_wid", 0))


def load_config_file(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_api_key(cfg: Dict[str, Any]) -> str:
    """仅从配置文件读取（标准化流程不使用环境变量）。"""
    return (cfg.get("api_key") or cfg.get("dashscope_api_key") or "").strip()


def build_runtime_settings(
    cfg: Dict[str, Any],
    args: Optional[argparse.Namespace] = None,
) -> Dict[str, Any]:
    out = {
        "api_key": resolve_api_key(cfg),
        "base_url": (cfg.get("base_url") or "https://dashscope.aliyuncs.com/compatible-mode/v1").strip(),
        "model": (cfg.get("model") or cfg.get("qwen_model") or DEFAULT_MODEL).strip(),
        "chunk_size": int(cfg.get("chunk_size", DEFAULT_CHUNK_SIZE)),
        "threads": int(cfg.get("max_threads", DEFAULT_THREADS)),
        "max_retries": int(cfg.get("max_retries", DEFAULT_MAX_RETRIES)),
        "retry_delay": float(cfg.get("retry_delay", DEFAULT_RETRY_DELAY)),
    }
    if args:
        if getattr(args, "model", None):
            out["model"] = args.model.strip()
        if getattr(args, "chunk_size", None):
            out["chunk_size"] = int(args.chunk_size)
        if getattr(args, "threads", None) is not None:
            out["threads"] = int(args.threads)
        if getattr(args, "max_retries", None):
            out["max_retries"] = int(args.max_retries)
    return out


def configure_llm_request_extras(llm: Dict[str, Any], base_url: str) -> None:
    """对 DashScope compatible-mode 注入 extra_body（如关闭深度思考）。"""
    global CHAT_COMPLETION_EXTRA_BODY
    CHAT_COMPLETION_EXTRA_BODY = None
    if "dashscope" not in (base_url or "").lower():
        return
    thinking = bool(llm.get("enable_thinking", False))
    CHAT_COMPLETION_EXTRA_BODY = {"enable_thinking": thinking}


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    global client, RUNTIME_BASE_URL, RUNTIME_API_KEY_FINGERPRINT
    RUNTIME_BASE_URL = (base_url or "").strip()
    k = (api_key or "").strip()
    if len(k) >= 10:
        RUNTIME_API_KEY_FINGERPRINT = f"{k[:4]}…{k[-4:]}"
    else:
        RUNTIME_API_KEY_FINGERPRINT = "(过短)"
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client


# ════════════════════ 合并用「种子实体」锚点（可选，领域无关）════════════════════
# 文件名历史原因保留 cultural_anchors.json；优先读取 entity_anchors.json，见 load_anchors()。

ANCHOR_NAMES = set()


def load_anchors():
    """从 database 目录加载锚点实体名集合；用于合并阶段加权（出现 1 次也可进 merged）。"""
    global ANCHOR_NAMES
    candidates = ("entity_anchors.json", "cultural_anchors.json")
    anchor_path = None
    for name in candidates:
        p = os.path.join(DB_DIR, name)
        if os.path.exists(p):
            anchor_path = p
            break
    if anchor_path:
        with open(anchor_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        ANCHOR_NAMES = {a["name"] for a in data.get("anchors", [])}
    else:
        ANCHOR_NAMES = set()
    print(f"实体锚点（合并用种子）: {len(ANCHOR_NAMES)} 条 ← {os.path.basename(anchor_path) if anchor_path else '（无文件）'}")



# ════════════════════ 抽取 schema（可由 prompts_file / schema_file 覆盖）════════════════════

AI_CLASSIFICATION_HIERARCHY: Dict[str, List[str]] = {}
AI_ENTITY_TYPES: List[str] = []
AI_LABEL_BY_TYPE: Dict[str, str] = {}
AI_LAYER_BY_LABEL: Dict[str, str] = {}
OFFICIAL_CLASSIFICATION_HIERARCHY: Dict[str, List[str]] = {}
OFFICIAL_ENTITY_TYPES: List[str] = []
OFFICIAL_LABEL_BY_TYPE: Dict[str, str] = {}
AI_TO_OFFICIAL_MAPPING: Dict[str, List[str]] = {}
VALID_RELATION_GROUPS: frozenset = frozenset()
VAGUE_RELATION_TERMS: frozenset = frozenset()
RELATION_GROUP_HINTS: Dict[str, str] = {}
DENYLIST_ENTITY_NAMES: frozenset = frozenset()


def apply_extraction_schema(schema: Dict[str, Any]) -> None:
    """根据 extraction_schema 字典重建全局枚举（运行时由 configure_extraction_schema 调用）。"""
    global AI_CLASSIFICATION_HIERARCHY
    global AI_ENTITY_TYPES, AI_LABEL_BY_TYPE, AI_LAYER_BY_LABEL
    global OFFICIAL_CLASSIFICATION_HIERARCHY, OFFICIAL_ENTITY_TYPES, OFFICIAL_LABEL_BY_TYPE
    global AI_TO_OFFICIAL_MAPPING, VALID_RELATION_GROUPS, VAGUE_RELATION_TERMS
    global RELATION_GROUP_HINTS, DENYLIST_ENTITY_NAMES

    ai_h = schema.get("ai_classification_hierarchy")
    if not isinstance(ai_h, dict) or not ai_h:
        raise ValueError("extraction_schema 缺少非空的 ai_classification_hierarchy")

    AI_CLASSIFICATION_HIERARCHY = {}
    for main, subs in ai_h.items():
        main_k = str(main).strip()
        if not main_k:
            continue
        if subs is None:
            subs = []
        if not isinstance(subs, (list, tuple)):
            raise ValueError(f"ai_classification_hierarchy[{main_k!r}] 应为列表")
        AI_CLASSIFICATION_HIERARCHY[main_k] = [str(x).strip() for x in subs if str(x).strip()]

    AI_ENTITY_TYPES = []
    AI_LABEL_BY_TYPE = {}
    for main, subs in AI_CLASSIFICATION_HIERARCHY.items():
        for t in subs:
            AI_ENTITY_TYPES.append(t)
            AI_LABEL_BY_TYPE[t] = main

    layer = schema.get("ai_layer_by_label") or {}
    AI_LAYER_BY_LABEL = {str(k).strip(): str(v).strip() for k, v in layer.items() if str(k).strip()}

    off_h = schema.get("official_classification_hierarchy") or {}
    OFFICIAL_CLASSIFICATION_HIERARCHY = {}
    if isinstance(off_h, dict):
        for main, subs in off_h.items():
            mk = str(main).strip()
            if not mk:
                continue
            if subs is None:
                subs = []
            if not isinstance(subs, (list, tuple)):
                raise ValueError(f"official_classification_hierarchy[{mk!r}] 应为列表")
            OFFICIAL_CLASSIFICATION_HIERARCHY[mk] = [str(x).strip() for x in subs if str(x).strip()]

    OFFICIAL_ENTITY_TYPES = []
    OFFICIAL_LABEL_BY_TYPE = {}
    for main, subs in OFFICIAL_CLASSIFICATION_HIERARCHY.items():
        for t in subs:
            OFFICIAL_ENTITY_TYPES.append(t)
            OFFICIAL_LABEL_BY_TYPE[t] = main

    mapping = schema.get("ai_to_official_mapping") or {}
    AI_TO_OFFICIAL_MAPPING = {}
    if isinstance(mapping, dict):
        for ai_t, labs in mapping.items():
            key = str(ai_t).strip()
            if not key:
                continue
            if labs is None:
                labs = []
            if not isinstance(labs, (list, tuple)):
                raise ValueError(f"ai_to_official_mapping[{key!r}] 应为标签字符串列表")
            AI_TO_OFFICIAL_MAPPING[key] = [str(x).strip() for x in labs if str(x).strip()]
    for t in AI_ENTITY_TYPES:
        AI_TO_OFFICIAL_MAPPING.setdefault(t, [])

    vg = schema.get("valid_relation_groups") or []
    if isinstance(vg, (list, tuple)) and vg:
        VALID_RELATION_GROUPS = frozenset(str(x).strip() for x in vg if str(x).strip())
    else:
        VALID_RELATION_GROUPS = frozenset()

    vt = schema.get("vague_relation_terms") or []
    if isinstance(vt, (list, tuple)) and vt:
        VAGUE_RELATION_TERMS = frozenset(str(x).strip() for x in vt if str(x).strip())
    else:
        VAGUE_RELATION_TERMS = frozenset()

    hints = schema.get("relation_group_hints") or {}
    RELATION_GROUP_HINTS = {}
    if isinstance(hints, dict):
        for k, v in hints.items():
            ks, vs = str(k).strip(), str(v).strip()
            if ks and vs:
                RELATION_GROUP_HINTS[ks] = vs

    deny = schema.get("denylist_entity_names") or []
    if isinstance(deny, (list, tuple)) and deny:
        DENYLIST_ENTITY_NAMES = frozenset(str(x).strip() for x in deny if str(x).strip())
    else:
        DENYLIST_ENTITY_NAMES = frozenset()


def configure_extraction_schema(llm: Dict[str, Any]) -> None:
    """从 llm.extraction_schema、llm.schema_file 或内置默认加载抽取枚举。"""
    from pathlib import Path as _Path

    from knowledge_graph_extraction.scripts.load_settings import load_config_dict

    raw = llm.get("extraction_schema")
    ref = (llm.get("schema_file") or "").strip()
    use_builtin = bool(llm.get("use_builtin_extraction_schema", True))

    if isinstance(raw, dict) and raw:
        apply_extraction_schema(raw)
        print("抽取 schema: 已应用 llm.extraction_schema（自定义）")
        return

    if ref:
        path = _Path(ref)
        if not path.is_absolute():
            path = (_Path(__file__).resolve().parent.parent / path).resolve()
        data = load_config_dict(path)
        if isinstance(data.get("extraction_schema"), dict):
            sch = data["extraction_schema"]
        elif isinstance(data, dict) and "ai_classification_hierarchy" in data:
            sch = data
        else:
            raise ValueError(
                f"schema_file 格式无效（需含 extraction_schema 或顶层 ai_classification_hierarchy）: {path}"
            )
        apply_extraction_schema(sch)
        print(f"抽取 schema: 已加载文件 {path.name}")
        return

    if use_builtin:
        apply_extraction_schema(BUILTIN_DEFAULT_SCHEMA)
        print("抽取 schema: 内置默认（南海/国标课题）")
        return

    raise ValueError(
        "llm.use_builtin_extraction_schema 为 false 时，必须在 prompts YAML 内提供 extraction_schema，"
        "或配置 llm.schema_file 指向有效 YAML"
    )


from knowledge_graph_extraction.config.builtin_extraction_schema import BUILTIN_DEFAULT_SCHEMA

apply_extraction_schema(BUILTIN_DEFAULT_SCHEMA)


from knowledge_graph_extraction.config.builtin_llm_prompts import (
    DEFAULT_ENTITY_SYSTEM_PROMPT,
    DEFAULT_RELATION_SYSTEM_PROMPT,
)

# 运行期由 configure_prompts() 根据 pipeline 配置覆盖（缺省读 builtin_llm_prompts，仅在不配置 prompts_file 时生效）
ENTITY_SYSTEM_PROMPT = DEFAULT_ENTITY_SYSTEM_PROMPT
RELATION_SYSTEM_PROMPT = DEFAULT_RELATION_SYSTEM_PROMPT

PROMPT_CFG_KEYS = frozenset(
    {"prompt_entity", "prompt_relation", "system_prompt_entity", "system_prompt_relation"}
)
_LLM_NON_API_KEYS = PROMPT_CFG_KEYS | frozenset(
    {
        "prompts_file",
        "corpus_descriptor",
        "document_domain",
        "merge_min_mentions",
        "extraction_schema",
        "schema_file",
        "use_builtin_extraction_schema",
        "enable_thinking",
    }
)

# 教材/语料来源描述（由 configure_corpus_descriptor 从 llm.corpus_descriptor 注入）
_CORPUS_DESCRIPTOR = ""


def configure_corpus_descriptor(llm: Dict[str, Any]) -> None:
    """用于 user 侧话术，例如「《风景园林工程》教材」。"""
    global _CORPUS_DESCRIPTOR
    _CORPUS_DESCRIPTOR = (llm.get("corpus_descriptor") or llm.get("document_domain") or "").strip()


def _entity_user_preamble(file_title: str) -> str:
    if _CORPUS_DESCRIPTOR:
        return f"以下是{_CORPUS_DESCRIPTOR}中的文件《{file_title}》的一段正文。"
    return f"以下是待抽取语料文件《{file_title}》的一段正文。"


def _relation_user_intro(file_title: str) -> str:
    if _CORPUS_DESCRIPTOR:
        return f"以下摘自{_CORPUS_DESCRIPTOR}中文件《{file_title}》的段落及已提取实体。"
    return f"以下是语料文件《{file_title}》的段落及已提取实体。"


def configure_prompts(llm: Dict[str, Any]) -> None:
    """从 pipeline 的 llm 段注入两条 system prompt（与 call_qwen_api 使用的全局变量同步）。"""
    global ENTITY_SYSTEM_PROMPT, RELATION_SYSTEM_PROMPT
    pe = (llm.get("prompt_entity") or "").strip()
    pr = (llm.get("prompt_relation") or "").strip()
    ENTITY_SYSTEM_PROMPT = pe or DEFAULT_ENTITY_SYSTEM_PROMPT
    RELATION_SYSTEM_PROMPT = pr or DEFAULT_RELATION_SYSTEM_PROMPT


def _llm_dict_for_api(llm: Dict[str, Any]) -> Dict[str, Any]:
    """去掉长 prompt 与管线元字段，避免传入 build_runtime_settings。"""
    return {k: v for k, v in llm.items() if k not in _LLM_NON_API_KEYS}


def call_qwen_api(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    temperature: float = 0.3,
    max_retries: Optional[int] = None,
    retry_delay: Optional[float] = None,
) -> Optional[str]:
    assert client is not None
    m = model or RUNTIME_MODEL
    retries = max_retries if max_retries is not None else DEFAULT_MAX_RETRIES
    delay = retry_delay if retry_delay is not None else DEFAULT_RETRY_DELAY

    for attempt in range(retries):
        try:
            create_kw: Dict[str, Any] = dict(
                model=m,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                top_p=0.8,
                max_tokens=4096,
                stream=False,
                timeout=120,
            )
            if CHAT_COMPLETION_EXTRA_BODY:
                create_kw["extra_body"] = dict(CHAT_COMPLETION_EXTRA_BODY)
            resp = client.chat.completions.create(**create_kw)
            if resp.choices:
                return resp.choices[0].message.content or ""
            print(f"  API 空 choices，重试 {attempt + 1}/{retries}")
        except RateLimitError as e:
            wait = delay * (2 ** attempt)
            print(f"  限流 {e}，{wait:.1f}s 后重试 {attempt + 1}/{retries}")
            time.sleep(wait)
        except APIError as e:
            if _api_error_should_abort_no_retry(e):
                hint = ""
                if RUNTIME_BASE_URL:
                    hint = f"\n  当前 base_url: {RUNTIME_BASE_URL}"
                if RUNTIME_API_KEY_FINGERPRINT:
                    hint += f"\n  当前 api_key 指纹: {RUNTIME_API_KEY_FINGERPRINT}"
                hint += (
                    "\n  若 Key 无误仍 401：国际/新加坡控制台发的 Key 需使用 base_url "
                    "https://dashscope-intl.aliyuncs.com/compatible-mode/v1 ，北京地域则反之。"
                )
                print(
                    "\n  致命: API 密钥或权限无效（HTTP 401/403 等），重试无法解决。"
                    "\n  请登录阿里云百炼 / Model Studio 核对 llm.api_key，并确认 llm.base_url 与密钥地域一致。"
                    f"{hint}"
                    f"\n  详情: {e}\n",
                    flush=True,
                )
                raise LlmAuthError(
                    "LLM API 认证失败：请修正配置文件中的 llm.api_key（及 llm.base_url）后重试。"
                ) from e
            print(f"  APIError {e}，重试 {attempt + 1}/{retries}")
            time.sleep(delay)
        except Exception as e:
            err = str(e).lower()
            if "timeout" in err or "timed out" in err:
                print(f"  请求超时，重试 {attempt + 1}/{retries}")
            else:
                print(f"  错误 {type(e).__name__}: {e}，重试 {attempt + 1}/{retries}")
            time.sleep(delay)
    return None


def parse_json_response(text: Optional[str]) -> List[Dict[str, Any]]:
    if not text:
        return []
    text = text.strip()
    # 剥离常见「思考」包裹，避免 JSON 解析失败
    _ot, _ct = chr(60) + "think" + chr(62), chr(60) + "/" + "think" + chr(62)
    text = re.sub(_ot + r"[\s\S]*?" + _ct, "", text, count=1, flags=re.I).strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                for key in ("entities", "data", "items", "results", "output"):
                    v = obj.get(key)
                    if isinstance(v, list) and v and isinstance(v[0], dict):
                        return v
        except json.JSONDecodeError:
            pass
    if text.startswith("["):
        try:
            end_br = text.rfind("]") + 1
            return json.loads(text[:end_br])
        except json.JSONDecodeError:
            pass
    m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    s, e = text.find("["), text.rfind("]")
    if s != -1 and e > s:
        try:
            return json.loads(text[s : e + 1])
        except json.JSONDecodeError:
            pass
    return []


def split_text_to_chunks(text: str, chunk_size: int, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if text.startswith("---"):
        end_fm = text.find("---", 3)
        if end_fm != -1:
            text = text[end_fm + 3 :].strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^一-龥a-zA-Z0-9，。、；：\"'（）《》—…·！？\s]", "", text)
    chunks = []
    pos = 0
    while pos < len(text):
        end = min(pos + chunk_size, len(text))
        chunk = text[pos:end]
        if len(chunk.strip()) > 50:
            chunks.append(chunk.strip())
        pos += chunk_size - overlap
    return chunks



def validate_entity(e: Any) -> bool:
    if not isinstance(e, dict):
        return False
    name = to_simplified((e.get("name") or "").strip())
    agl = (e.get("ai_grade_label") or "").strip()
    agt = (e.get("ai_grade_type") or "").strip()
    ol = (e.get("official_label") or "").strip()
    ot = (e.get("official_type") or "").strip()
    conf_raw = e.get("confidence", 0)
    try:
        conf = float(conf_raw)
    except (TypeError, ValueError):
        return False
    if not name or len(name) < 2 or len(name) > 15:
        return False
    if name in DENYLIST_ENTITY_NAMES:
        return False
    if agt not in AI_ENTITY_TYPES:
        return False
    if AI_LABEL_BY_TYPE.get(agt) != agl:
        return False
    valid_official_labels = AI_TO_OFFICIAL_MAPPING.get(agt, [])
    if ol or ot:
        if not OFFICIAL_ENTITY_TYPES:
            return False
        if ol not in valid_official_labels:
            return False
        if ot and ot not in OFFICIAL_ENTITY_TYPES:
            return False
        if ot and OFFICIAL_LABEL_BY_TYPE.get(ot) != ol:
            return False
    elif valid_official_labels:
        pass
    if not isinstance(conf, (int, float)) or conf < 0.5:
        return False
    if name in ANCHOR_NAMES:
        return conf >= 0.5
    if conf < 0.70:
        return False
    return True



def validate_relation(r: Any, known_entities: set) -> bool:
    if not isinstance(r, dict):
        return False
    src = (r.get("source") or "").strip()
    tgt = (r.get("target") or "").strip()
    rel = (r.get("relation_text") or r.get("relation") or "").strip()
    rg = (r.get("relation_group") or "").strip()
    evidence = (r.get("evidence") or "").strip()
    try:
        conf = float(r.get("confidence", 0))
    except (TypeError, ValueError):
        return False
    if not src or not tgt or not rel or src == tgt:
        return False
    if rel in VAGUE_RELATION_TERMS:
        return False
    if not evidence:
        return False
    if not isinstance(conf, (int, float)) or conf < 0.65:
        return False
    if src not in known_entities or tgt not in known_entities:
        return False
    hint = RELATION_GROUP_HINTS.get(rel)
    if hint:
        r["relation_group"] = hint
    if rg and rg not in VALID_RELATION_GROUPS:
        r["relation_group"] = ""
    return True


def _simplify_entity(e: Dict[str, Any]) -> Dict[str, Any]:
    """繁→简 + 字段规整"""
    e["name"] = to_simplified(e["name"].strip())
    e["ai_grade_label"] = (e.get("ai_grade_label") or "").strip()
    e["ai_grade_type"] = (e.get("ai_grade_type") or "").strip()
    e["ai_layer"] = AI_LAYER_BY_LABEL.get(e["ai_grade_label"], "")
    e["official_label"] = (e.get("official_label") or "").strip()
    e["official_type"] = (e.get("official_type") or "").strip()
    e["description"] = to_simplified((e.get("description") or "").strip())
    return e


def extract_entities_from_chunk(chunk_text: str, file_title: str = "") -> tuple:
    user_prompt = (
        f"{_entity_user_preamble(file_title)}"
        "请按系统提示中的分类与字段规则抽取实体（含 AI分类 与 官方分类 两套标签）。\n\n【文本】\n"
        f"{chunk_text}"
    )
    response = call_qwen_api(ENTITY_SYSTEM_PROMPT, user_prompt)
    raw = parse_json_response(response)
    valid = []
    seen_names = set()
    for e in raw:
        if not validate_entity(e):
            continue
        e = _simplify_entity(e)
        if e["name"] in seen_names:
            continue
        seen_names.add(e["name"])
        e["is_anchor"] = e["name"] in ANCHOR_NAMES
        e["source_file"] = file_title
        valid.append(e)
    return valid, response


def extract_relations_from_chunk(
    chunk_text: str, entities_in_chunk: List[Dict[str, Any]], file_title: str = ""
) -> tuple:
    if len(entities_in_chunk) < 2:
        return [], ""
    lines = []
    for e in entities_in_chunk[:30]:
        off_tag = e.get("official_type", "")
        off_str = f"；官方:{e.get('official_label', '')}/{off_tag}" if off_tag else ""
        lines.append(
            f"  - {e['name']}（AI:{e.get('ai_grade_type', '')}{off_str}）"
            f"：{e.get('description', '')}"
        )
    entity_list_str = "\n".join(lines)
    user_prompt = (
        f"{_relation_user_intro(file_title)}\n"
        f"请判断实体间关系（可多对多关系）。\n\n【实体列表】\n{entity_list_str}\n\n【原文】\n{chunk_text}"
    )
    response = call_qwen_api(RELATION_SYSTEM_PROMPT, user_prompt)
    raw = parse_json_response(response)
    known = {e["name"] for e in entities_in_chunk}
    valid = []
    for r in raw:
        r["source"] = to_simplified((r.get("source") or "").strip())
        r["target"] = to_simplified((r.get("target") or "").strip())
        rt = to_simplified((r.get("relation_text") or r.get("relation") or "").strip())
        r["relation_text"] = rt
        r["evidence"] = to_simplified((r.get("evidence") or "").strip())
        r.pop("relation", None)
        if not validate_relation(r, known):
            continue
        rg = (r.get("relation_group") or "").strip()
        r["relation_group"] = rg if rg in VALID_RELATION_GROUPS else ""
        r["source_file"] = file_title
        valid.append(r)
    return valid, response


def load_progress() -> Dict[str, Any]:
    if os.path.exists(PROGRESS_PATH):
        try:
            with open(PROGRESS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            print("  警告: progress.json 损坏，已重置")
    return {
        "task": "qwen_extraction",
        "model": RUNTIME_MODEL,
        "total_files": 0,
        "completed_files": [],
        "file_chunk_progress": {},
        "stats": {"entities": 0, "relations": 0},
        "last_update": "",
        "status": "idle",
    }


def _safe_json_write(target_path: str, data: Any):
    """原子写入JSON，用唯一临时文件名 + 重试，避免 Windows 文件锁冲突"""
    tmp = target_path + f".{os.getpid()}_{threading.get_ident()}.tmp"
    for attempt in range(5):
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, target_path)
            return
        except OSError:
            time.sleep(0.1 * (attempt + 1))
    try:
        os.remove(tmp)
    except OSError:
        pass


def save_progress(progress: Dict[str, Any]):
    with _progress_lock:
        progress["last_update"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        progress["model"] = RUNTIME_MODEL
        _safe_json_write(PROGRESS_PATH, progress)


def append_log(filename: str, chunk: str, ent_count: int, rel_count: int, elapsed: float):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tid = threading.current_thread().name
    wid = _worker_slot()
    line = (
        f"{ts} | W{wid} {tid} | model={RUNTIME_MODEL} | file={filename} | {chunk} | "
        f"E={ent_count} R={rel_count} | {elapsed}s\n"
    )
    with _log_lock:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line)


def load_file_entities(filename: str) -> Dict[str, Any]:
    path = os.path.join(ENTITY_DIR, filename.replace(".md", ".json"))
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"chunks": {}}


def save_file_entities(filename: str, data: Dict[str, Any]):
    path = os.path.join(ENTITY_DIR, filename.replace(".md", ".json"))
    _safe_json_write(path, data)


def load_file_relations(filename: str) -> Dict[str, Any]:
    path = os.path.join(RELATION_DIR, filename.replace(".md", ".json"))
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"chunks": {}}


def save_file_relations(filename: str, data: Dict[str, Any]):
    path = os.path.join(RELATION_DIR, filename.replace(".md", ".json"))
    _safe_json_write(path, data)


def reset_all():
    for d in (ENTITY_DIR, RELATION_DIR):
        if os.path.isdir(d):
            shutil.rmtree(d)
    for f in (
        PROGRESS_PATH,
        LOG_PATH,
        os.path.join(OUTPUT_DIR, "merged_entities.json"),
        os.path.join(OUTPUT_DIR, "merged_relations.json"),
        os.path.join(OUTPUT_DIR, "demo_report.md"),
    ):
        if os.path.exists(f):
            os.remove(f)
    print("已清空 qwen_extraction 输出。")


def get_corpus_files(demo: bool = False) -> List[Dict[str, Any]]:
    index_path = os.path.join(CORPUS_DIR, "corpus_index.json")
    if not os.path.exists(index_path):
        print("错误: corpus_index.json 不存在，请先运行 prepare_corpus.py")
        return []
    with open(index_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    files = index["files"]
    if demo:
        demo_targets = ["风景园林工程", "南海县志_OCR连续文本", "南海龙狮", "西樵山专辑"]
        demo_files = []
        for f_info in files:
            for target in demo_targets:
                if target in f_info["title"]:
                    demo_files.append(f_info)
                    break
            if len(demo_files) >= 3:
                break
        return demo_files or files[:3]
    return files


def process_file(
    file_info: Dict[str, Any],
    progress: Dict[str, Any],
    chunk_size: int,
    demo: bool = False,
    max_workers: int = 1,
) -> tuple:
    filename = file_info["filename"]
    title = file_info["title"]
    filepath = os.path.join(CORPUS_DIR, filename)
    if not os.path.exists(filepath):
        print(f"  文件不存在: {filepath}")
        return 0, 0
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    if demo:
        text = text[:12000]
    chunks = split_text_to_chunks(text, chunk_size)
    if not chunks:
        return 0, 0

    ent_data = load_file_entities(filename)
    rel_data = load_file_relations(filename)
    completed = set(ent_data.get("chunks", {}).keys())
    file_ent = file_rel = 0
    wid = _worker_slot()
    pos = wid + 1 if max_workers > 1 else None
    desc = f"W{wid}|{title[:18]}"
    chunk_bar = tqdm(
        enumerate(chunks),
        total=len(chunks),
        desc=desc,
        leave=False,
        ncols=110,
        position=pos,
        dynamic_ncols=False,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}",
    )
    for chunk_idx, chunk_text in chunk_bar:
        chunk_key = f"chunk_{chunk_idx:04d}"
        if chunk_key in completed:
            file_ent += len(ent_data["chunks"][chunk_key].get("entities", []))
            file_rel += len(rel_data.get("chunks", {}).get(chunk_key, {}).get("relations", []))
            continue
        t0 = time.time()
        entities, _ = extract_entities_from_chunk(chunk_text, title)
        file_ent += len(entities)
        ent_data.setdefault("chunks", {})[chunk_key] = {
            "entities": entities,
            "chunk_text_hash": hashlib.md5(chunk_text.encode()).hexdigest()[:8],
        }
        save_file_entities(filename, ent_data)
        relations, _ = extract_relations_from_chunk(chunk_text, entities, title)
        file_rel += len(relations)
        rel_data.setdefault("chunks", {})[chunk_key] = {"relations": relations}
        save_file_relations(filename, rel_data)
        elapsed = time.time() - t0
        append_log(filename, chunk_key, len(entities), len(relations), round(elapsed, 1))
        with _progress_lock:
            progress["file_chunk_progress"][filename] = chunk_idx + 1
            progress["stats"]["entities"] += len(entities)
            progress["stats"]["relations"] += len(relations)
        save_progress(progress)
        chunk_bar.set_postfix_str(f"E={file_ent} R={file_rel}")
    chunk_bar.close()
    return file_ent, file_rel


def run_extraction(
    demo: bool,
    chunk_size: int,
    num_threads: int,
    max_retries: int,
    retry_delay: float,
):
    global RUNTIME_MODEL, DEFAULT_MAX_RETRIES, DEFAULT_RETRY_DELAY
    DEFAULT_MAX_RETRIES = max_retries
    DEFAULT_RETRY_DELAY = retry_delay

    for d in (OUTPUT_DIR, ENTITY_DIR, RELATION_DIR):
        os.makedirs(d, exist_ok=True)
    load_anchors()
    files = get_corpus_files(demo=demo)
    if not files:
        return 0, 0

    progress = load_progress()
    completed = set(progress.get("completed_files", []))
    pending = [f for f in files if f["filename"] not in completed] if not demo else files
    done_count = len(files) - len(pending)

    mode_str = "DEMO" if demo else f"全量 {len(files)} 篇 / 待处理 {len(pending)}"
    print(
        f"\n{'='*60}\n千问抽取 — {mode_str}\n模型: {RUNTIME_MODEL} | 线程: {num_threads} | chunk={chunk_size}\n{'='*60}\n",
        flush=True,
    )

    progress["total_files"] = len(files)
    progress["status"] = "running"
    save_progress(progress)

    total_ent = total_rel = 0
    counter_lock = threading.Lock()
    global _worker_seq
    _worker_seq[0] = 0

    file_bar = tqdm(
        total=len(pending),
        desc="文件总进度",
        position=0,
        ncols=110,
        leave=True,
        dynamic_ncols=False,
    )

    def worker(fi: Dict[str, Any]):
        nonlocal total_ent, total_rel
        fn = fi["filename"]
        ttl = fi["title"]
        slot = _worker_slot()
        tqdm.write(f"[W{slot}] 开始: {ttl} ({fn})")
        try:
            ec, rc = process_file(fi, progress, chunk_size, demo=demo, max_workers=num_threads)
        except Exception as e:
            tqdm.write(f"[W{slot}] 失败 {fn}: {e}")
            raise
        with counter_lock:
            total_ent += ec
            total_rel += rc
        if not demo:
            with _progress_lock:
                if fn not in progress.get("completed_files", []):
                    progress.setdefault("completed_files", []).append(fn)
            save_progress(progress)
        with counter_lock:
            file_bar.set_postfix_str(f"E={total_ent} R={total_rel}")
        file_bar.update(1)
        tqdm.write(f"[W{slot}] 完成: {ttl} E={ec} R={rc}")

    if num_threads <= 1:
        for fi in pending:
            worker(fi)
    else:
        with ThreadPoolExecutor(
            max_workers=num_threads,
            thread_name_prefix="Qwen",
            initializer=_pool_init_worker,
        ) as ex:
            futs = [ex.submit(worker, fi) for fi in pending]
            for fut in as_completed(futs):
                try:
                    fut.result()
                except LlmAuthError:
                    raise
                except BaseException as err:
                    tqdm.write(f"任务异常: {err}")

    file_bar.close()
    progress["status"] = "completed"
    save_progress(progress)
    print(f"\n完成。实体累计片段条数(未去重): {total_ent}，关系: {total_rel}\n输出: {OUTPUT_DIR}\n", flush=True)
    return total_ent, total_rel


def merge_results():
    ent_jsons = [f for f in sorted(os.listdir(ENTITY_DIR)) if f.endswith(".json")]
    rel_jsons = [f for f in sorted(os.listdir(RELATION_DIR)) if f.endswith(".json")]
    print(f"\n合并实体…（chunk 实体 JSON {len(ent_jsons)} 个）", flush=True)
    entity_counter: Counter = Counter()
    entity_info: Dict[str, Dict[str, Any]] = {}
    entity_sources: Dict[str, set] = defaultdict(set)
    for fname in sorted(os.listdir(ENTITY_DIR)):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(ENTITY_DIR, fname), "r", encoding="utf-8") as f:
            data = json.load(f)
        for chunk_data in data.get("chunks", {}).values():
            for e in chunk_data.get("entities", []):
                name = to_simplified((e.get("name") or "").strip())
                if not name:
                    continue
                entity_counter[name] += 1
                entity_sources[name].add(e.get("source_file", fname))
                prev = entity_info.get(name, {})
                if not prev or e.get("confidence", 0) > prev.get("confidence", 0):
                    e_copy = dict(e)
                    e_copy["name"] = name
                    e_copy["description"] = to_simplified((e.get("description") or "").strip())
                    entity_info[name] = e_copy
    merged = []
    for name, cnt in entity_counter.most_common():
        info = entity_info[name]
        if cnt >= MERGE_MIN_MENTIONS or name in ANCHOR_NAMES:
            agl = info.get("ai_grade_label", "")
            merged.append(
                {
                    "name": name,
                    "ai_grade_label": agl,
                    "ai_grade_type": info.get("ai_grade_type", ""),
                    "ai_layer": AI_LAYER_BY_LABEL.get(agl, ""),
                    "official_label": info.get("official_label", ""),
                    "official_type": info.get("official_type", ""),
                    "description": info.get("description", ""),
                    "confidence": round(float(info.get("confidence", 0.8)), 2),
                    "mentions": cnt,
                    "source_count": len(entity_sources[name]),
                    "is_anchor": name in ANCHOR_NAMES,
                }
            )
    ai_type_stats = dict(Counter(e["ai_grade_type"] for e in merged))
    ai_label_stats = dict(Counter(e["ai_grade_label"] for e in merged))
    ai_layer_stats = dict(Counter(e["ai_layer"] for e in merged if e["ai_layer"]))
    official_label_stats = dict(Counter(e["official_label"] for e in merged if e["official_label"]))
    official_type_stats = dict(Counter(e["official_type"] for e in merged if e["official_type"]))
    out = {
        "total": len(merged),
        "ai_type_stats": ai_type_stats,
        "ai_label_stats": ai_label_stats,
        "ai_layer_stats": ai_layer_stats,
        "official_label_stats": official_label_stats,
        "official_type_stats": official_type_stats,
        "ai_classification_hierarchy": AI_CLASSIFICATION_HIERARCHY,
        "official_classification_hierarchy": OFFICIAL_CLASSIFICATION_HIERARCHY,
        "ai_to_official_mapping": AI_TO_OFFICIAL_MAPPING,
        "ai_layer_by_label": AI_LAYER_BY_LABEL,
        "extracted_by": f"Qwen API ({RUNTIME_MODEL})",
        "merged_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "entities": merged,
    }
    path = os.path.join(OUTPUT_DIR, "merged_entities.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"合并实体: {len(merged)} → {path}", flush=True)
    print(f"AI层级分布: {ai_layer_stats}", flush=True)
    print(f"AI一级类分布: {ai_label_stats}", flush=True)
    print(f"官方大类分布: {official_label_stats}", flush=True)

    print(f"\n合并关系…（chunk 关系 JSON {len(rel_jsons)} 个）", flush=True)
    merged_rels = []
    seen = set()
    for fname in sorted(os.listdir(RELATION_DIR)):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(RELATION_DIR, fname), "r", encoding="utf-8") as f:
            data = json.load(f)
        for chunk_data in data.get("chunks", {}).values():
            for r in chunk_data.get("relations", []):
                src = to_simplified((r.get("source") or "").strip())
                tgt = to_simplified((r.get("target") or "").strip())
                rt = to_simplified((r.get("relation_text") or "").strip())
                r["source"] = src
                r["target"] = tgt
                r["relation_text"] = rt
                r["evidence"] = to_simplified((r.get("evidence") or "").strip())
                if rt in VAGUE_RELATION_TERMS:
                    continue
                key = (src, tgt, rt)
                if key not in seen:
                    seen.add(key)
                    merged_rels.append(r)
    merged_names = {e["name"] for e in merged}
    final_rels = [r for r in merged_rels if r["source"] in merged_names and r["target"] in merged_names]
    pair_rels: Dict[tuple, List[str]] = defaultdict(list)
    for r in final_rels:
        pair = tuple(sorted([r["source"], r["target"]]))
        pair_rels[pair].append(r.get("relation_text", ""))
    multi = sum(1 for v in pair_rels.values() if len(set(v)) > 1)
    rel_stats = dict(Counter(r.get("relation_text", "") for r in final_rels))
    group_stats = dict(Counter(r.get("relation_group", "") for r in final_rels if r.get("relation_group")))
    rel_out = {
        "total": len(final_rels),
        "multi_relation_pairs": multi,
        "relation_stats": rel_stats,
        "relation_group_stats": group_stats,
        "valid_relation_groups": sorted(VALID_RELATION_GROUPS),
        "extracted_by": f"Qwen API ({RUNTIME_MODEL})",
        "merged_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "relations": final_rels,
    }
    rpath = os.path.join(OUTPUT_DIR, "merged_relations.json")
    with open(rpath, "w", encoding="utf-8") as f:
        json.dump(rel_out, f, ensure_ascii=False, indent=2)
    print(f"合并关系: {len(final_rels)} → {rpath}")
    return merged, final_rels


def generate_demo_report():
    lines = [
        "# Qwen 抽取 DEMO\n",
        f"时间: {datetime.now():%Y-%m-%d %H:%M}\n",
        f"模型: {RUNTIME_MODEL}\n",
        "---\n",
    ]
    for fname in sorted(os.listdir(ENTITY_DIR)):
        if not fname.endswith(".json"):
            continue
        title = fname.replace(".json", "")
        ep = os.path.join(ENTITY_DIR, fname)
        rp = os.path.join(RELATION_DIR, fname)
        with open(ep, "r", encoding="utf-8") as f:
            ed = json.load(f)
        rd = {}
        if os.path.exists(rp):
            with open(rp, "r", encoding="utf-8") as f:
                rd = json.load(f)
        lines.append(f"\n## {title}\n")
        all_e = []
        for cv in ed.get("chunks", {}).values():
            all_e.extend(cv.get("entities", []))
        seen_ent = {}
        for e in all_e:
            nm = to_simplified((e.get("name") or "").strip())
            if nm and nm not in seen_ent:
                seen_ent[nm] = e
        unique_e = list(seen_ent.values())
        lines.append(f"实体 {len(unique_e)}\n")
        for e in unique_e:
            nm = to_simplified(e["name"])
            off = e.get("official_type", "")
            off_str = f" | 官方:{e.get('official_label', '')}/{off}" if off else " | 官方:无"
            lines.append(
                f"- {nm} | AI:{e.get('ai_grade_type', '')}{off_str} | {e.get('confidence')}\n"
            )
        all_r = []
        for cv in rd.get("chunks", {}).values():
            all_r.extend(cv.get("relations", []))
        filtered_r = [r for r in all_r
                       if to_simplified(r.get("relation_text", "")) not in VAGUE_RELATION_TERMS]
        lines.append(f"\n关系 {len(filtered_r)}\n")
        for r in filtered_r:
            rg = r.get("relation_group", "")
            rg_tag = f"[{rg}] " if rg else ""
            src = to_simplified(r.get("source", ""))
            tgt = to_simplified(r.get("target", ""))
            rt = to_simplified(r.get("relation_text", ""))
            ev = to_simplified(r.get("evidence", ""))[:30]
            lines.append(f"- {rg_tag}{src} —{rt}→ {tgt} | {ev}\n")
    report_path = os.path.join(OUTPUT_DIR, "demo_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("".join(lines))
    print(f"DEMO 报告: {report_path}")


def run_job(
    pipeline_config: Path,
    *,
    demo: bool = False,
    merge_only: bool = False,
    reset: bool = False,
    model: Optional[str] = None,
    chunk_size: Optional[int] = None,
    threads: Optional[int] = None,
    max_retries: Optional[int] = None,
) -> None:
    """读取单一 pipeline 配置文件（YAML 或 JSON）：workspace、llm、neo4j 等。"""
    global RUNTIME_MODEL, DEFAULT_MAX_RETRIES, DEFAULT_RETRY_DELAY, MERGE_MIN_MENTIONS
    from knowledge_graph_extraction.scripts.load_settings import load_effective_config

    pc = load_effective_config(pipeline_config.resolve())
    try:
        MERGE_MIN_MENTIONS = max(1, int(pc.llm.get("merge_min_mentions", 2)))
    except (TypeError, ValueError):
        MERGE_MIN_MENTIONS = 2

    configure_pipeline_paths(pc.corpus_dir, pc.database_dir, pc.qwen_output)

    if reset:
        reset_all()

    if merge_only:
        configure_extraction_schema(dict(pc.llm))
        load_anchors()
        merge_results()
        return

    cfg = dict(pc.llm)
    if not cfg:
        print("配置中缺少 llm 段，请检查配置文件。")
        raise SystemExit(1)

    configure_prompts(cfg)
    configure_corpus_descriptor(cfg)
    configure_extraction_schema(cfg)
    api_cfg = _llm_dict_for_api(cfg)

    fake_args = argparse.Namespace(
        model=model,
        chunk_size=chunk_size,
        threads=threads,
        max_retries=max_retries,
    )
    rt = build_runtime_settings(api_cfg, fake_args)
    key = rt["api_key"]
    if not key:
        print("未配置 API Key：请在配置文件的 llm.api_key 中填写明文 Key。")
        raise SystemExit(1)

    configure_llm_request_extras(cfg, rt["base_url"])
    init_openai_client(key, rt["base_url"])
    RUNTIME_MODEL = rt["model"]
    if CHAT_COMPLETION_EXTRA_BODY is not None:
        print(
            f"DashScope 请求参数 extra_body: {CHAT_COMPLETION_EXTRA_BODY}（enable_thinking=false 为关闭深度思考）",
            flush=True,
        )
    n_threads = max(1, int(rt["threads"]))
    chunk_sz = int(rt["chunk_size"])
    max_r = int(rt["max_retries"])
    retry_d = float(rt["retry_delay"])
    DEFAULT_MAX_RETRIES = max_r
    DEFAULT_RETRY_DELAY = retry_d

    demo_flag = bool(demo or pc.llm.get("demo", False))

    run_extraction(
        demo=demo_flag,
        chunk_size=chunk_sz,
        num_threads=n_threads,
        max_retries=max_r,
        retry_delay=retry_d,
    )
    merge_results()
    if demo_flag:
        generate_demo_report()


def main():
    parser = argparse.ArgumentParser(description="千问抽取（knowledge_graph_extraction 内嵌）")
    parser.add_argument(
        "--pipeline-config",
        type=Path,
        required=True,
        help="流程主配置（YAML 或 .json，推荐带注释的 pipeline.yaml）",
    )
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-retries", type=int, default=None)
    args = parser.parse_args()
    run_job(
        args.pipeline_config,
        demo=args.demo,
        merge_only=args.merge_only,
        reset=args.reset,
        model=args.model,
        chunk_size=args.chunk_size,
        threads=args.threads,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    main()
