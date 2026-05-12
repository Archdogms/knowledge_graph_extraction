# knowledge_graph_extraction

与本仓库主项目文档对齐的**标准化知识图谱构建子包**：`PDF → OCR → 文本语料(.md/.txt) → 大模型抽取 → JSON → Neo4j`。

**别人克隆本仓库后跑全流程**（与 `__main__.py` 顶部说明一致）：

1. **推荐**：在本仓库根目录（即含有 `config/`、`pipeline/`、`pyproject.toml` 的这一层）执行一次可编辑安装，之后任意工作目录都可用 `-m`：

```bash
cd <本仓库根目录>
pip install -e .
python -m knowledge_graph_extraction --step all
```

2. **未安装包时**：仍在同一仓库根目录，直接调入口脚本（文件夹名须为 `knowledge_graph_extraction`，见 `run_pipeline.py` 内说明）：

```bash
cd <本仓库根目录>
python run_pipeline.py --step all
```

3. **本目录被嵌进更大的 monorepo、且未 `pip install -e .` 时**：`python -m knowledge_graph_extraction` 需在该**大仓库**里能解析到包名的那一层执行（Python 要求父级在 `sys.path` 上），这是语言规则，不是「业务上必须去上一层干活」；拆成独立仓库后请用 1 或 2。

编排逻辑**只**在 `knowledge_graph_extraction/__main__.py`；可选在跑之前清空 Neo4j 里旧 `:LLMEntity`：`--detach-delete-neo4j-llm-first`（依赖 `pipeline.yaml` 里 `neo4j` 连接信息）。pytest 里可选 E2E（`tests/test_e2e_cli.py`，默认 skip）用 **subprocess** 调 `run_pipeline.py`，与使用者在仓库根敲的命令一致。

## 配置文件（明文 + 中文注释，不用环境变量）

- **主配置**：默认编辑 `config/pipeline.yaml`（`python -m knowledge_graph_extraction` 或 `python run_pipeline.py` 默认读取该路径）。
- **可选**：复制为 `config/local.yaml` 后用 `--config` 指向副本，便于本地密钥不入库。
- **标准 JSON 不能写 `#` 注释**，新手对着空白 JSON 容易填错，因此模板采用 **YAML**；其中 **`llm.api_key`、`neo4j.password` 等全部明文写在同一文件里**，不要使用 `NEO4J_PASSWORD`、`DASHSCOPE_API_KEY` 等环境变量。
- 若你已有旧版 `.json` 配置，程序仍支持加载 **`.json`**（无注释），但新用户请优先用 **`.yaml` 模板**。
- `config/local.yaml` 已列入 `.gitignore`，请勿把带真密钥的副本提交到 Git。
- **两条 LLM 提示词**：默认在 `config/prompts.yaml`（`pipeline.yaml` 里 `llm.prompts_file` 已指向它）；换领域只改该文件。将 `prompts_file` 设为 `""` 则仅用包内南海内建模板（`builtin_llm_prompts.py`）。

## 流程说明

| 步骤 | 作用 | 产物 |
|------|------|------|
| OCR | PyMuPDF 渲染 + RapidOCR；`ocr.workers`>1 时多进程按页并行（每进程一份模型，内存随 workers 增加） | `workspace/ocr_raw/*.txt` |
| 语料 | 汇总 OCR 与可选额外目录为统一 Markdown，并写**语料清单** | `workspace/data/corpus/*.md`、`corpus_index.json` |
| LLM | 千问兼容接口抽取实体/关系（逻辑同 `code/processing/qwen_ner_multithread.py`） | `workspace/output/qwen_extraction/merged_entities.json` 等 |
| Neo4j | Bolt 直写图数据库 | `LLMEntity` 节点、`REL` 关系（属性 `rel_type`） |

分类与提示词设计依据见仓库根目录 `docs/分类体系.md` 及原抽取脚本注释。

## 运行时你需要填写什么（通用知识图谱）

**主配置**（默认 `config/pipeline.yaml`；也可用 `--config` 指向任意 `.yaml` / `.json`）

| 场景 | 必填 / 强烈建议 | 说明 |
|------|-----------------|------|
| 任意领域 | `workspace`、`paths.*`、`llm.api_key`、`llm.base_url`、`llm.qwen_model` | 与 OCR/语料/输出目录及大模型调用相关 |
| 换领域 / 调整抽取话术 | **编辑 `config/prompts.yaml`**（默认已由 `llm.prompts_file` 引用） | 内含 **`prompt_entity`**、**`prompt_relation`**（YAML 多行 `|`）；或把 `llm.prompts_file` 改成其它 YAML/JSON 路径 |
| 与内置南海/国标不同的类型体系 | **`extraction_schema`**（二选一入口） | **方式 A**：写在 **`prompts_file` 同文件顶层** `extraction_schema:`；**方式 B**：单独 **`llm.schema_file`**（会覆盖 A）。结构键名见 `config/extraction_schema.minimal.example.yaml` 与 `config/builtin_extraction_schema.py` |
| 不写自定义 schema | 保持 **`llm.use_builtin_extraction_schema: true`**（默认） | 校验器使用包内南海/国标枚举；提示词仍可用 `prompts_file` 只改话术，但 **`ai_grade_type` 等须与内置枚举一致** |
| 完全不用内置枚举 | `use_builtin_extraction_schema: false` 且必须提供 **`extraction_schema`** 或 **`schema_file`** | 否则启动报错 |
| 仅用内建南海话术、不读外置提示词文件 | 将 **`llm.prompts_file`** 设为 **`""`** | 使用 `config/builtin_llm_prompts.py` 全文；`pipeline.yaml` 里 `prompt_entity` / `prompt_relation` 仍可为空 |
| 改善 User 话术 | **`llm.corpus_descriptor`** | 默认已填教材测例用语；写入请求里 **User** 侧「语料来源」首句（与 `prompts.yaml` 的 system 分工）。做其它语料请改成你的书名/档案名 |
| 合并策略 | **`llm.merge_min_mentions`**（可选）、`entity_anchors.json`（可选） | 见上文 README 锚点说明 |

**`extraction_schema` 内常用键**：`ai_classification_hierarchy`（必填）、`ai_layer_by_label`、`official_classification_hierarchy`、`ai_to_official_mapping`、`valid_relation_groups`、`vague_relation_terms`、`relation_group_hints`、`denylist_entity_names`。官方类为空时，模型输出里 **`official_label` / `official_type` 须留空**。

## 首次部署

1. 进入**本仓库根目录**（独立仓库时就是克隆下来的那一层；若仍嵌在大仓库里则是 `.../knowledge_graph_extraction` 这一层）。
2. 创建虚拟环境并安装依赖：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

（若你从 monorepo 里只拷贝了子文件夹，依赖文件仍在当前目录的 `requirements.txt`。）

3. 用记事本 / VS Code 打开 `config/pipeline.yaml`，按注释填写（无需复制即可运行；若要用副本可自行复制为 `local.yaml` 并加 `--config`）。

重点填写：`llm.api_key`、`neo4j.password`；需要导入图库时把 `neo4j.enabled` 改为 `true`。

### 两条 LLM 提示词（仅 system 层）

抽取流程里**只有两条**发给模型的「系统提示词」：

| 配置键 | 作用 |
|--------|------|
| `llm.prompt_entity` | 实体 + 双标签（AI/官方）抽取 |
| `llm.prompt_relation` | 实体间关系抽取 |

- 默认在 **`config/prompts.yaml`** 中编辑（`pipeline.yaml` 已默认引用）；亦可在 `pipeline.yaml` 里用多行 `|` 写 `llm.prompt_entity` / `llm.prompt_relation` 覆盖（少见）。
- 若 **`llm.prompts_file`** 为 **`""`** 且上述两键留空，启动时填入 `config/builtin_llm_prompts.py` 的**南海文旅内建**全文。
- **换领域**：改 `prompts.yaml` 即可，并用 `llm.corpus_descriptor` 描述文档类型；类型字面量须与当前 schema（内置或自定义）一致。

### 语料清单 `corpus_index.json` 是什么

- 由 **`prepare_corpus`（语料步骤）** 自动生成，列出当前 workspace 里有哪些 `.md` 语料、字数、来源路径等。
- **LLM 步骤**靠它决定「要跑哪些文件」，不是南海专用，是**流水线索引**；你只做「实体+关系」抽取时，只要前面跑过语料步骤，就会有它。

### 锚点文件 `entity_anchors.json` / `cultural_anchors.json` 是什么

- **完全可选**。里面是 `{ "anchors": [ {"name": "..."}, ... ] }`，表示你希望**在合并阶段优先保留**的实体名（即使只出现 1 次也可进 `merged_entities.json`）。
- 新名 **`entity_anchors.json`**（推荐）；若不存在则仍尝试旧名 **`cultural_anchors.json`**（兼容旧课题目录）。
- 不需要种子实体时，二选一放一个 `{"anchors":[]}` 或两个都不放（程序会当作 0 条锚点）。

4. 将 PDF 放入 `workspace/input_pdfs/`（全流程或 OCR 试跑用）。

5. （可选）在 `workspace/data/database/` 放置 **`entity_anchors.json`**（或旧名 `cultural_anchors.json`）；空锚点：`{"anchors":[]}`。

### 自带测试 PDF

将 `风景园林工程.pdf` 放在 `workspace/input_pdfs/` 下，可作为 OCR / 全流程试跑样例（若未放置该文件，部分单元测试会 skip）。

在**本仓库根目录**执行（任选其一，见上文「别人克隆本仓库后跑全流程」）：

```bash
python run_pipeline.py --step all
# 或先 pip install -e . 后：
python -m knowledge_graph_extraction --step all
```

省略 `--config` 时默认使用 `config/pipeline.yaml`。其它路径：`--config <你的.yaml>`。

### 分步执行

- `--step ocr`：仅 PDF→txt  
- `--step corpus`：仅生成语料与索引  
- `--step llm`：仅调用大模型抽取并合并 JSON  
- `--step llm-merge`：仅根据已有 chunk 结果重新合并  
- `--step neo4j`：仅把已合并的 JSON 导入 Neo4j  

### 内嵌抽取脚本（调试）

```bash
python -m knowledge_graph_extraction.pipeline.qwen_ner_runner --pipeline-config config/pipeline.yaml --merge-only
```
（若尚未 `pip install -e .`，请先安装或从本仓库根保证 `knowledge_graph_extraction` 包可被导入。）

## 单元测试（不修改主工程 `code/` 等目录）

**独立仓库**：在本仓库根目录执行：

```bash
pip install -r requirements.txt
python -m pytest tests -v
```

**仍嵌在大 monorepo 里**、且当前工作目录是大仓库根时：

```bash
pip install -r knowledge_graph_extraction/requirements.txt
python -m pytest knowledge_graph_extraction/tests -v -c knowledge_graph_extraction/pytest.ini
```

若当前 shell **已在**本包根目录下，勿再写一层 `knowledge_graph_extraction/pytest.ini`，否则会找不到 ini。

```bash
python -m pytest tests -v
# 与「使用者在仓库根调 run_pipeline」等价的自动化（默认 skip，避免误跑全书 + API）：
#   RUN_KGX_FULL_E2E=1 python -m pytest tests/test_e2e_cli.py -v
# 若同时要在跑流程前清空 Neo4j LLM 节点：
#   RUN_KGX_FULL_E2E=1 RUN_KGX_WIPE_NEO4J=1 python -m pytest tests/test_e2e_cli.py -v
```

- 不依赖外部服务的用例：配置加载、`resource.md` 解析、空目录 OCR、语料整理等。
- 本包 `pytest.ini` 已设置 **`--capture=tee-sys`**：终端可**实时**看到 OCR tqdm、LLM 进度条与 `__main__.py` 里 `[pipeline]` 阶段标题（无需再加 `-s`，加上也不影响）。
- **`@pytest.mark.integration`**：`tests/test_e2e_cli.py` 在设置 **`RUN_KGX_FULL_E2E=1`** 时仅 **subprocess** 调用与本仓库根相同的 `python run_pipeline.py --step all`（默认 **skip**，避免误跑全书）。`RUN_KGX_WIPE_NEO4J=1` 时会附加 **`--detach-delete-neo4j-llm-first`**。其它集成用例仍可能依赖仓库根 **`resource.md`** 与 Neo4j。

建议将含密钥的 `resource.md` 加入根目录 `.gitignore`，避免误提交。

## 与原项目的关系

- **不修改**仓库既有 `code/processing/qwen_ner_multithread.py` 等文件；本包在 `pipeline/qwen_ner_runner.py` 中维护副本，并由上述配置文件注入路径与 `llm` 参数。

## 常见问题

- **找不到模块 `knowledge_graph_extraction`**：在本仓库根执行 `python run_pipeline.py ...`，或先 `pip install -e .` 再 `python -m knowledge_graph_extraction ...`（见上文）；不要指望在未安装时于任意目录都能 `-m` 成功。
- **pytest 报找不到 `knowledge_graph_extraction/pytest.ini`**：说明你在本包子目录里又带了 `-c knowledge_graph_extraction/...`；请按上文「单元测试」一节选对路径，或在本包根目录用 `python -m pytest tests -v`。
- **OCR 结果过短被跳过**：在配置里调 `ocr.min_cjk_chars` 或检查 PDF 清晰度。
