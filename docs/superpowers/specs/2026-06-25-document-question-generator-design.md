# 文档问题生成Agent设计文档

## 概述

基于文档内容生成问题的Agent，用于RAG系统测试评估。输入Markdown/Txt文档，输出带答案、上下文和元数据的问题集，支持多种输出格式。

## 目标

- 为RAG系统生成测试问题，用于评估检索和回答质量
- 生成事实型问题，答案可直接从文档提取
- 支持单文档和批量处理
- 输出包含：问题、标准答案、上下文片段、难度、问题类型等元数据

## 技术栈

- Python 3.10+
- OpenAI GPT-4/GPT-3.5（问题生成）
- deepeval（测试用例格式）
- rapidfuzz（文本相似度计算）

## 架构设计

### 整体架构

```
用户输入 → 文档解析分块 → 问题生成 → 质量过滤 → 输出格式化
```

### 数据流

```
┌─────────────────────────────────────────────────────────────────┐
│                         用户输入                                  │
│   文档路径/目录 + 配置（问题数量、难度分布、输出格式等）            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Stage 1: 文档解析分块                          │
│  - 支持 .md / .txt 文件                                          │
│  - 按段落/章节智能分块                                            │
│  - 保留文档结构元信息                                              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Stage 2: 问题生成                              │
│  - 基于内容块生成事实型问题                                        │
│  - 多样化策略：不同角度、句式变换                                  │
│  - 可配置每块生成问题数量                                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Stage 3: 质量过滤                              │
│  - 去重（文本相似度）                                             │
│  - 可回答性验证                                                   │
│  - 难度分级（简单/中等/困难）                                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Stage 4: 输出格式化                            │
│  - JSON / JSONL / deepeval格式                                   │
│  - 包含：问题、答案、上下文、元数据                                │
└─────────────────────────────────────────────────────────────────┘
```

## 核心模块

### 项目结构

```
src/
├── __init__.py
├── agent.py              # 主入口，协调各阶段
├── parser/
│   ├── __init__.py
│   └── document_parser.py # 文档解析和分块
├── generator/
│   ├── __init__.py
│   ├── question_gen.py    # 问题生成核心逻辑
│   └── prompts.py        # LLM提示模板
├── quality/
│   ├── __init__.py
│   ├── deduplicator.py   # 去重处理
│   └── validator.py      # 质量验证
├── output/
│   ├── __init__.py
│   └── formatter.py      # 输出格式化
└── config.py             # 配置管理
```

### 模块职责

| 模块 | 职责 | 依赖 |
|------|------|------|
| `agent.py` | 流程编排，批量/单文档处理入口 | 所有模块 |
| `parser` | 文档加载、文本清洗、智能分块 | 无外部依赖 |
| `generator` | 调用LLM生成问题和答案 | deepeval, openai |
| `quality` | 去重、可回答性检查、难度评估 | rapidfuzz |
| `output` | 格式转换、文件写入 | 无外部依赖 |
| `config.py` | 配置项定义和加载 | pydantic |

### 核心数据结构

```python
@dataclass
class QuestionCase:
    question: str              # 问题文本
    answer: str                # 标准答案
    context: str              # 相关上下文片段
    source_doc: str           # 来源文档
    difficulty: str           # easy/medium/hard
    question_type: str        # what/who/when/where/how
    metadata: dict            # 其他元数据

@dataclass
class GenerationStats:
    total_documents: int
    total_chunks: int
    total_questions: int
    skipped_documents: int
    failed_chunks: int
    duplicates_removed: int
    processing_time: float
```

## 问题生成策略

### 生成流程

```
文档块 → 提取关键信息 → 生成问题 → 生成答案 → 组装QuestionCase
```

### 多样化策略

| 策略 | 说明 | 实现方式 |
|------|------|----------|
| 角度变换 | 从不同视角提问 | prompt中要求生成不同类型 |
| 句式变化 | 陈述句/疑问句变换 | prompt示例引导 |
| 细粒度控制 | 调整信息密度 | 按难度配置提示 |

### 问题类型分布（可配置）

- What: 40%（定义、描述）
- Who/When/Where: 30%（实体、时间、位置）
- How: 20%（方法、流程）
- Why: 10%（原因、解释）

### Prompt模板

```
Based on the following text, generate {n} factual questions with answers.

Text: {chunk}

Requirements:
- Questions must be answerable directly from the text
- Include different question types (what, who, when, where, how, why)
- Provide concise answers

Output in JSON format:
[
  {
    "question": "...",
    "answer": "...",
    "question_type": "what|who|when|where|how|why"
  }
]
```

## 质量控制

### 质量检查流程

```
原始问题列表 → 去重检查 → 可回答性验证 → 难度评估 → 最终问题集
```

### 去重策略

| 方法 | 说明 | 阈值 |
|------|------|------|
| 精确匹配 | 问题文本完全相同 | 删除 |
| 相似度匹配 | 文本相似度 > 0.85 | 保留第一个 |

实现：使用 rapidfuzz 计算相似度

### 可回答性验证

- 检查答案是否非空
- 检查答案是否在原文中有依据（关键词匹配）
- 答案长度检查（过短或过长过滤）

### 难度评估

| 难度 | 判断依据 |
|------|----------|
| Easy | 答案直接出现在文本中，单句可找到 |
| Medium | 需要理解上下文，跨1-2句 |
| Hard | 需要综合多句或推理 |

### 质量配置

```python
@dataclass
class QualityConfig:
    enable_dedup: bool = True
    similarity_threshold: float = 0.85
    min_answer_length: int = 5
    max_answer_length: int = 500
    difficulty_distribution: dict = {
        "easy": 0.4,
        "medium": 0.4, 
        "hard": 0.2
    }
```

## 输出格式

### JSON格式

```json
{
  "source": "document.md",
  "generated_at": "2026-06-25T10:00:00",
  "total_questions": 50,
  "questions": [
    {
      "id": "q001",
      "question": "什么是RAG?",
      "answer": "RAG是检索增强生成...",
      "context": "RAG（检索增强生成）是一种...",
      "difficulty": "easy",
      "question_type": "what",
      "source_chunk_id": 1
    }
  ]
}
```

### JSONL格式

```jsonl
{"id": "q001", "question": "...", "answer": "...", ...}
{"id": "q002", "question": "...", "answer": "...", ...}
```

### deepeval格式

```python
from deepeval.test_case import LLMTestCase

test_cases = [
    LLMTestCase(
        input="什么是RAG?",
        actual_output="<待测试模型的回答>",
        expected_output="RAG是检索增强生成...",
        retrieval_context=["RAG（检索增强生成）是一种..."]
    ),
    ...
]
```

### 输出配置

```python
@dataclass
class OutputConfig:
    format: Literal["json", "jsonl", "deepeval"] = "json"
    output_dir: str = "./output"
    include_metadata: bool = True
```

## 使用接口

### CLI命令

```bash
# 单文档处理
python -m src.agent generate \
  --input ./docs/readme.md \
  --output ./output/questions.json \
  --format json \
  --questions-per-chunk 3

# 批量处理
python -m src.agent generate \
  --input ./docs/ \
  --output ./output/batch_questions.jsonl \
  --format jsonl \
  --questions-per-chunk 2

# 带配置文件
python -m src.agent generate \
  --config config.yaml
```

### 配置文件

```yaml
input:
  path: ./docs/
  recursive: true

generation:
  questions_per_chunk: 3
  question_types:
    what: 0.4
    who: 0.15
    when: 0.15
    where: 0.1
    how: 0.2

quality:
  deduplication: true
  similarity_threshold: 0.85
  difficulty:
    easy: 0.4
    medium: 0.4
    hard: 0.2

output:
  format: json
  directory: ./output

llm:
  model: gpt-4
  temperature: 0.7
```

### Python API

```python
from src.agent import QuestionGeneratorAgent

agent = QuestionGeneratorAgent(config_path="config.yaml")
result = agent.generate("./docs/readme.md")
result.save("./output/questions.json")
```

## 错误处理

### 错误处理策略

| 场景 | 处理方式 |
|------|----------|
| 文件不存在/无法读取 | 抛出明确异常，记录日志 |
| 文档为空或无有效内容 | 跳过该文档，输出警告 |
| LLM调用失败 | 重试3次，失败后跳过该块继续处理 |
| LLM返回格式错误 | 解析失败时记录并跳过，不中断流程 |
| 输出目录不存在 | 自动创建 |
| 配置项缺失 | 使用默认值并警告 |

### 重试配置

```python
@dataclass
class RetryConfig:
    max_retries: int = 3
    retry_delay: float = 1.0  # 秒
    exponential_backoff: bool = True
```

### 日志记录

- 使用 Python logging 模块
- 记录：处理进度、跳过的文件、生成统计、错误信息
- 支持配置日志级别（DEBUG/INFO/WARNING）

### 边界情况处理

- 超大文件：分块处理，不一次性加载
- 特殊字符：保留原始文本，输出时正确转义
- 编码问题：自动检测编码（chardet）

## 测试策略

### 单元测试

| 模块 | 测试内容 |
|------|----------|
| `parser` | 文档加载、分块逻辑、边界情况 |
| `generator` | prompt生成、LLM响应解析 |
| `quality` | 相似度计算、去重逻辑、难度评估 |
| `output` | 格式转换、文件写入 |

### 集成测试

- 端到端流程测试（小文档 → 完整输出）
- 批量处理测试
- 各输出格式验证

### 测试数据结构

```
tests/
├── fixtures/
│   ├── sample.md          # 测试文档
│   ├── empty.md           # 空文档
│   ├── large.md           # 大文档
│   └── expected_output.json
├── test_parser.py
├── test_generator.py
├── test_quality.py
├── test_output.py
└── test_integration.py
```

### Mock策略

- LLM调用使用mock，避免真实API消耗
- 使用预定义的LLM响应测试解析逻辑

### 运行命令

```bash
pytest tests/ -v
pytest tests/ --cov=src --cov-report=html
```

## 依赖清单

```
openai>=1.0.0
deepeval>=0.21.0
rapidfuzz>=3.0.0
pydantic>=2.0.0
chardet>=5.0.0
pyyaml>=6.0
```