# ReflectAgent

面向个人中文复盘记录的单用户 Agent：从历史记录里检索证据、生成「事实 / 规律 / 行动」三层结构化复盘、并在用户确认后跟踪行动状态。所有关键过程可追踪，关键效果用固定案例回归。

> 状态：**v0.1 骨架**（2026-12-06）。三条核心链路正在按逐日计划接入，下方"实现进度"表如实标注，不做超前声称。

---

## 解决什么问题

复盘写成文档后有三个典型失效：历史经验找不回来、模型把推断写成事实、行动建议停在文本里没有状态。通用聊天助手能生成复盘文字，但缺少**个人专属语料 + 证据约束 + 行动状态 + 针对这些机制的评测**。

本项目的价值来自这四项，而不是再做一个聊天界面。

## 三条核心链路

| 链路 | 命令 | 用户能看到什么 |
|---|---|---|
| A 有来源问答 | `reflect-agent ask "..."` | 带 `[rv-001#s2#c1]` 引用的回答；无依据时明确拒答；记录冲突时并列呈现 |
| B 结构化复盘 | `reflect-agent review --file xxx.txt` | 事实 / 规律 / 行动三层 + 校验结果；确认后才写盘 |
| C 行动跟踪 | `reflect-agent actions list` / `actions update` | 只读查询；更新走两段式，**授权只来自终端输入**，模型无法自己确认 |

## 实现进度（如实标注）

| 模块 | 状态 | 交付日 |
|---|---|---|
| 统一 CLI 入口、Agent 主循环、工具注册、执行轨迹、行动数据校验 | 已完成 | 12-06 |
| 最小 RAG（切块 / 向量化 / 余弦 / Top-K / 来源） | 进行中 | 12-07 |
| 链路 A 接入 Agent、拒答与冲突处理 | 未开始 | 12-08 |
| 链路 B 结构化复盘与确认保存 | 未开始 | 12-09 |
| 链路 C 两段式更新与重启持久化 | 未开始 | 12-10 |
| 20 条固定案例评测 | 未开始 | 12-11 |

## 安装

前置：Python 3.10+（开发机实测 3.13.15），Windows / macOS / Linux 均可，**无需 GPU**。

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows；macOS/Linux: source .venv/bin/activate

# ① 先装 CPU 版 torch —— 这一步不能省
#   直接 pip install torch 会拉 CUDA 版（2GB+），本项目纯 CPU 推理，装了用不上还拖慢安装
pip install torch --index-url https://download.pytorch.org/whl/cpu

# ② 再装其余依赖
pip install -r requirements.txt
pip install -e .
```

> 顺序很重要：先装 CPU 版 torch 后，`sentence-transformers` 会认这个已装好的版本，不再自己拉默认版。

### 环境变量

```bash
# Windows
set DEEPSEEK_API_KEY=sk-xxxxxxxx
# macOS / Linux
export DEEPSEEK_API_KEY=sk-xxxxxxxx
```

### Embedding 模型首次下载

向量化使用 `BAAI/bge-small-zh-v1.5`（约 96MB，CPU 推理）。

**国内直连 huggingface.co 不通**（开发机 2026-12-06 实测 SSL 握手失败），已内置默认走镜像：

```bash
# 不需要额外设置，config.py 里已 setdefault
HF_ENDPOINT=https://hf-mirror.com
```

首次运行会自动下载到 `.models/`（已 gitignore）。若下载失败，手动指定：

```bash
set HF_ENDPOINT=https://hf-mirror.com
```

## 使用

```bash
# 只读查询，不需要 API Key、不需要联网
reflect-agent actions list
reflect-agent actions list --status pending

# 需要 API Key 与 embedding 模型
reflect-agent ask "上次投递被拒之后是怎么复盘的"
reflect-agent review --text "今天面试被问到 RAG，答得含糊……"
reflect-agent actions update act-003 done
```

## 评测

```bash
reflect-agent eval                 # 全部 20 条
reflect-agent eval --category A    # 只跑检索与证据问答
reflect-agent eval --repeat 3      # 代表案例重复 3 次
```

原始输出落 `runs/*.jsonl`，一行一个事件（`run_start` / `model_call` / `tool_call` / `final` / `side_effect`）。

## 自检

```bash
python tests/selfcheck_skeleton.py
```

7 组不变式，全用假模型，零 token：主循环收敛、工具消息回填、`max_steps` 止损、一轮多工具（防 12-04 的 400 回归）、轨迹落盘、`stop_reason` 四出口区分、行动数据 schema 校验。

## 设计取舍

**为什么手写余弦而不是向量数据库。** 首版语料 6～10 份、块数约 30～60。这个规模上 FAISS / Chroma 带来的是依赖与心智负担，不是检索收益。手写余弦能用 30 行讲清每一步，面试时每个数字都能对上代码。

**为什么确认不能由模型传参。** `propose_action_update` 只生成待确认变更（`change_id` + 旧/新状态），真正执行发生在 CLI 读到用户输入之后。工具签名里**没有** `confirmed` 参数 —— 模型无法用参数给自己授权。一次确认只授权一次写入，进程重启后待确认变更全部失效。

**为什么 `stop_reason` 要分四个值。** `max_steps` 截停和 API 报错都会"跑完不抛异常"，只看有没有报错会把失败判成成功。评测脚本按 `stop_reason` 判负。

## 边界（本版不做）

Web 界面、数据库、向量数据库、LangChain / Dify、多 Agent、MCP、联网搜索、模型微调、多用户权限、流式响应。

演示数据全部为**合成**记录，不含真实个人经历。

## 结构

```
src/reflect_agent/
├── cli.py        统一入口（三个任务 + 评测）
├── agent.py      ReAct 主循环（迁移自已验收代码，逻辑未改）
├── registry.py   Tool / ToolRegistry
├── trace.py      执行轨迹 JSONL
├── config.py     路径、模型、阈值
├── rag/          读取 / 切块 / 向量化 / Top-K
├── tools/        search_knowledge / list_actions / propose_action_update
├── store/        行动数据读写（应用层唯一写入口）
└── eval/         固定案例与判定
```
