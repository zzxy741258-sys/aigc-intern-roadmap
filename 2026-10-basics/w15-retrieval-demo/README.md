# W15 · 技术文档检索与问答

这次实验用五道固定题走完从官方文档入库到本地问答的流程。检索阶段核对命中片段能否支撑题目，生成阶段再对照模型实际收到的提示词和原始回答。

W16 用同一批语料做 100 题检索、重排和问答评测。默认配置为 BGE-M3 512 词元切块、向量前 20、重排后前 5。三次消融和 20 个失败案例按实际提示词与保存的评分回查。[检索增强生成项目 v1](../notes/w16_rag_v1.md) · [从归档复算 100 题](../notes/w16_rag_v1.md#复算默认配置的-100-题)

## 语料与流程

语料包含 15 篇 Git 官方手册和 15 篇 Python 3.12 官方标准库文档。例如 `git-merge-base`、`git-rebase`、`json`、`pathlib` 和 `argparse`。来源清单逐篇保存 `doc_id`、请求地址、实际页面地址、下载时间和校验值。 [30 篇来源清单](../outputs/w15_offline_512/corpus/sources.jsonl) · [原始题集](questions.jsonl)

下载网页后，Git 页只取正文 `#main`，Python 页只取手册正文区域。清洗排除网页导航和标题旁的链接符号，保留章节层级、段落和代码例子。切块在每个章节内部进行，用 LlamaIndex 的 `SentenceSplitter`，三档重叠都设为 64。BGE-M3 用同一个分词器处理片段和问题，直接使用原文并加入起止特殊词元。档位上限包含这两个词元。切块后用完整文本重新计数，嵌入时关闭截断并复核实际长度。

BGE-M3 从输出张量取每条输入的第一个位置，得到 1,024 维向量，再将向量长度归一化为 1。FAISS（向量检索库）以准确内积检索，归一化后内积等于余弦相似度。新进程用同一模型编码问题，读回索引，按返回的 `vector_id` 从 `nodes.jsonl` 查正文和出处。生成脚本把保存的原始前五条送进原提示模板，再套 Qwen 的聊天模板，使用贪心生成，每题最多 128 个新词元。参考要点用于事后核对。 [入库与查询脚本](../src/w15_ingest.py) · [原提示模板](w15_retrieve.py#L86) · [生成脚本](w15_generate.py)

## 三档切块与全量检查

| 块长 | 片段数 / 向量数 | 实测最长编码 | 超过 512 的片段 | `w15-01` 首条完整证据 | 来源字段缺失 / 定位异常 / 编号异常 |
|---:|---:|---:|---:|---:|---:|
| 256 | 1,455 / 1,455 | 256 | 0 | 第 1 | 0 / 0 / 0 |
| 512 | 763 / 763 | 512 | 0 | 第 3 | 0 / 0 / 0 |
| 1024 | 515 / 515 | 1024 | 221 | 第 2 | 0 / 0 / 0 |

三个磁盘索引各自重载后，向量数与节点记录数一致。共 2,733 条记录，逐条检查了文档编号、片段编号、来源链接、章节锚点和正文。向量编号从 0 起，和节点文件中的行序逐条对应。三档均覆盖来源清单中的全部 30 篇，原网页文件的校验值也与清单一致。 [全量验收记录](../outputs/w15_acceptance/audit.json) · [结构检查脚本](../src/w15_audit.py)

`w15-01` 的三档前五条都能查到完整规则。256 档把规则留在 `git-merge-base::004-002`，512 和 1024 档的 `git-merge-base::004-001` 保存了同一份完整章节正文。 [逐档首条完整证据](../outputs/w15_chunk_comparison/w15-01_evidence.json)

## 五题证据与固定问答

固定问答基线采用 BGE-M3 的 512 档和 Qwen2.5-0.5B-Instruct。表中排名是给出完整证据的命中位置，原始回答和各档引文见记录。

| 题目 | 256 | 512 | 1024 | 512 档实际生成 |
|---|---|---|---|---|
| `w15-01` Git 退出码 | 完整，第 1 | 完整，第 3 | 完整，第 2 | 误答资料不足 |
| `w15-02` 文件与字符串怎样读 | 完整，第 3 | 完整，第 2 | 完整，第 1，可合读第 4 | 只答 `json.loads()` |
| `w15-03` `Path.read_text()` | 完整，第 4 | 完整，第 2 | 完整，第 3 | 答到字符串，遗漏文件会自行关闭 |
| `w15-04` `--output` 必填 | 完整，第 1 | 完整，第 1 | 完整，第 1 | 误答资料不足 |
| `w15-05` W13 实测偏好差 | 缺失 | 缺失 | 缺失 | 正确说明资料不足，未给出数值 |

[五题分档引文、来源及固定基线的五条原始回答](../outputs/w15_qa_baseline/evidence_review.jsonl)

### w15-04 故障定位

512 档重载返回的第 1 条是 `python-argparse::024-001`，`vector_id=520`，所以正文位于 `nodes.jsonl` 第 521 行。官方 `required` 小节以 `parser.add_argument('--foo', required=True)` 示范通用规则，同时演示漏传时解析器报缺少参数。保存的提示词包含这段完整正文和片段编号，套聊天模板后输入为 1,589 个词元。模型仍以示例参数名与题目不同为由回答资料不足。故障定位在生成阶段应用证据这一步。 [官方小节](https://docs.python.org/3.12/library/argparse.html#required) · [重载、张量形状与提示词核对](../outputs/w15_acceptance/w15_04_trace.json)

单独重载查询时，五条命中的顺序和正文与原五题批量运行一致，首条分数为 0.713199，原批量分数为 0.713218。按原方式同批查五题后，`w15-04` 五条命中的分数逐条复现。单独测量时，问题的模型输出形状为 `[1, 38, 1024]`，首条片段为 `[1, 235, 1024]`；两者都取第一个词元的位置，得到归一化的 1,024 维向量。 [张量形状与分数实测](../outputs/w15_acceptance/w15_04_trace.json)

## 复现

以下命令都从仓库的 `2026-10-basics` 目录运行。已验证的本地环境为 Python 3.11.16、PyTorch 2.14.0+cu126、Transformers 5.21.0、LlamaIndex Core 0.14.26 和 FAISS CPU 1.16.1。网页加载使用 requests 2.31.0、Beautiful Soup 4.15.0 和 lxml 5.3.0。BGE-M3 在本机显卡上以半精度编码，索引以单精度保存；Qwen 在本机以 bfloat16 生成。使用已有 `aigc` 和 W15 虚拟环境时可以直接运行。新环境需先安装适合本机的 PyTorch，再补齐这些包。

### 已有索引时只查一道题

```powershell
$w15Py = '.\outputs\w15_offline_512\.venv\Scripts\python.exe'
& $w15Py .\src\w15_ingest.py search --out .\outputs\w15_chunk_comparison\tokens_512 --questions .\w15-retrieval-demo\questions.jsonl --id w15-04 --top-k 5 --result-dir .\outputs\w15_acceptance\reload_512
```

查询读该目录下的 `index.faiss`、`index_meta.json` 和 `nodes.jsonl`，模型路径从 `index_meta.json` 读取。结果写到 `outputs/w15_acceptance/reload_512/hits_w15-04.jsonl`。

### 从官方文档构建索引并重跑问答

从已有 `aigc` 建立 W15 虚拟环境。使用下列固定版本的模型权重，BGE-M3 与 Qwen 分别在编码和生成时从本地加载。已有本地权重时可直接设置相应目录。

```powershell
conda activate aigc
python -m venv --system-site-packages .\outputs\w15_offline_512\.venv
$w15Py = '.\outputs\w15_offline_512\.venv\Scripts\python.exe'
& $w15Py -m pip install 'llama-index-core==0.14.26' 'faiss-cpu==1.16.1' 'transformers==5.21.0' 'numpy==1.26.4' 'requests==2.31.0' 'beautifulsoup4==4.15.0' 'lxml==5.3.0'

$root = '.\outputs\w15_repro'
$corpus = Join-Path $root 'corpus'
$model = Join-Path $root 'models\bge-m3'
$questions = '.\w15-retrieval-demo\questions.jsonl'
& $w15Py -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', revision='5617a9f61b028005a4858fdac845db406aefb181', local_dir='outputs/w15_repro/models/bge-m3', allow_patterns=['config.json','pytorch_model.bin','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model'], token=False)"
& $w15Py -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision='7ae557604adf67be50417f59c2c2f167def9a775', local_dir='models/qwen2.5-0.5b-instruct', allow_patterns=['*.json','*.safetensors','merges.txt','vocab.json'], token=False)"

& $w15Py .\src\w15_ingest.py fetch --scope corpus --out $corpus
& $w15Py .\src\w15_ingest.py prepare --out $corpus --model $model --embedding bge-m3
$cleaned = Join-Path $corpus 'cleaned.jsonl'
foreach ($size in 256, 512, 1024) {
    $run = Join-Path $root "tokens_$size"
    & $w15Py .\src\w15_ingest.py prepare --cleaned $cleaned --model $model --embedding bge-m3 --chunk-size $size --out $run
    & $w15Py .\src\w15_ingest.py index --model $model --out $run
    & $w15Py .\src\w15_ingest.py search --all --questions $questions --top-k 5 --full-rank-id w15-01 --out $run
}
& $w15Py .\src\w15_audit.py --corpus $corpus --comparison $root --out (Join-Path $root 'audit.json')
$prompts = Join-Path $root 'retrievals_bge_m3_512.jsonl'
& $w15Py .\w15-retrieval-demo\w15_saved_hits.py --questions $questions --hits-dir (Join-Path $root 'tokens_512') --out $prompts
& $w15Py .\w15-retrieval-demo\w15_generate.py --retrievals $prompts --model .\models\qwen2.5-0.5b-instruct --out (Join-Path $root 'generation_bge_m3_512.jsonl') --ids w15-01 w15-02 w15-03 w15-04 w15-05 --max-new-tokens 128
```

原实验实跑了抓取、三档切块和写盘、重载、五题生成。最终验收又用已有文件跑了整库检查和 `w15-04` 单题重载。上面的新环境下载和新目录命令供从头复现。若代理影响官方文档下载，可按网络环境给 `fetch` 加 `--direct`。网站更新时用所附清单的校验值判断页面版本是否相同。切块正文、重量较大的索引、模型缓存和包含完整提示的生成文件可按命令在本地重建。

## 起步实验 · 词频检索

这轮使用原来的五道固定题，把 Git 和 Python 3.11 官方文档的四份资料整理成八个**带出处的中文摘要片段**。检索采用 TF-IDF 词权重和余弦相似度。TF-IDF 是词频与逆文档频率，用来降低常见词的权重。余弦相似度用来比较问题和文本片段的词向量方向。

### 复跑

在 `w15-retrieval-demo` 目录用 Python 3.11 运行。

```powershell
python w15_retrieve.py build
python w15_retrieve.py search --top-k 3
```

`build` 读 `documents.json`，按章节生成片段，计算词权重和片段向量，然后保存 `index.json`。`search` 从磁盘重载索引，逐行读取 `questions.jsonl`，把结果写进 `retrievals.jsonl`。两条命令用不同的 Python 进程执行。每条结果保存问题、候选片段、出处、匹配词和可交给生成模型的提示词。题集的标准要点只供验收。

### 读懂两条实际结果

- **w15-01** 首条命中 `git-merge-base#is-ancestor`。匹配词包含 `--is-ancestor`，片段支持退出码 0 代表祖先关系成立、1 代表不成立。第二条 Git 片段谈多路合并，相关性较弱。 [Git 官方手册](https://git-scm.com/docs/git-merge-base#_operation_modes)
- **w15-05** 返回 `python-json#load` 和 `python-json#dump`。它们碰巧匹配了「文档」「后的」等字串。两段都不含 W13 的实测偏好差。根据给定资料，这道题的回答应当说明当前资料不足。

在这批小语料里，四道可回答题的首条候选都落在预期章节。第 5 题用来检查候选片段能否支撑具体答案。起步实验的索引构建、重载和检索均已实跑，两轮起步生成原稿保存在本地。

### 代码先看三处

1. `w15_retrieve.py` 第 34–63 行的 `build_index`。每个片段同时保存 `chunk_id`（片段编号）和 `source_url`（来源链接）。
2. 第 66–83 行的 `retrieve`。把问题转成和文档相同的词向量，按相似度排序，返回 `top_k` 个候选片段。
3. 第 86–94 行的 `make_prompt`。将问题和候选片段组织成模型输入。第 5 题会收到两个候选，需要根据实际内容判断是否有足够证据。
