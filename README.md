# 基于 RAG 的招生评估与预测系统

> 本项目是毕业设计配套实现，核心目的是利用 **检索增强生成（RAG）** 技术，让本地大语言模型（[Ollama](https://ollama.com) + Qwen3-8B）参考历史招生案例完成两类预测任务：
>
> 1. **教师视角**：是否应当向某位学生发出录取邀请；
> 2. **学生视角**：在收到录取邀请后是否会接受。
>
> 在此基础上，提供 **两种相互独立、可对比的实验评估模式**。

---

## 实验的两种评估模式

| 模式 | 数据划分 | 评估目标 | 默认输出目录 |
| --- | --- | --- | --- |
| **`combined`** | 全量数据按 *是否受邀 / 是否录取* 分层采样 **8 : 2**（80% 入知识库，20% 作测试集） | 同时考查两阶段决策：教师"是否邀请"+ 学生"是否接受" | `rag_output/combined/` |
| **`invited`** | 未受邀学生**全部**入知识库；受邀学生按 **50 : 50** 划分（一半入知识库，一半作测试集） | 仅考查学生在收到邀请后是否会接受 | `rag_output/invited_eval/` |

将 `Config.RUN_MODE` 设为 `"both"` 时会串行运行两种模式，并自动输出对比表格与对比图（论文实验对照所需）。

---

## 项目结构

```
.
├── code/                          核心代码（保留两种评估模式所需的全部依赖）
│   ├── combined_evaluation.py     【主入口】串接两种评估模式
│   ├── rag_teacher_predict.py     教师评估 RAG 推理（含向量知识库）
│   ├── rag_student_predict.py     学生评估 RAG 推理（含向量知识库）
│   ├── ollama_client.py           本地 Ollama 模型调用封装
│   └── prompts_config.json        提示词与评分维度配置
├── data/
│   ├── data.json                  学生数据（不含敏感字段）
│   └── school_level_mapping.json  本科院校层级映射表
├── log/                           运行日志（首次运行自动创建）
├── rag_output/                    评估结果与图表（首次运行自动创建）
├── requirements.txt
└── README.md
```

> 项目内 `基于 RAG 的招生评估与预测系统的设计与实现/` 是论文 LaTeX 工程，与代码运行无关，可在仓库中保留也可单独管理。

---

## 评分体系

### 教师评估（满分 100 分）

| 维度 | 分值 | 说明 |
| --- | --- | --- |
| 院校水平 | 0–30 | 本科院校层级 |
| 学业成绩 | 0–30 | GPA / 排名 / 四六级 |
| 科研论文 | 0–10 | 论文级别、作者顺序 |
| 项目竞赛 | 0–10 | 国/省/校级项目与奖项 |
| 拒绝风险 | 0–20 | 分数越高 = 越不会拒绝（越好） |

### 学生评估（满分 100 分，全部由大模型综合给出）

| 维度 | 分值 |
| --- | --- |
| 院校层级 | 0–25 |
| 综合竞争力 | 0–25 |
| 地理位置意愿 | 0–15 |
| 综合意愿 | 0–35 |

### 最终决策

```
最终总分 = 教师评估 × 70% + 学生评估 × 30%
```

**判定规则**

0. 分数调整：学生评分 < 40 时，最终总分 × 0.8。
1. *成功招录*：调整后总分 ≥ 阈值（默认 70）且学生实际接受。
2. *正确筛除*：调整后总分 < 阈值且教师实际未发邀请。
3. *预判拒绝*：学生评分 < `STUDENT_REJECT_THRESHOLD` 且发出邀请后被拒。

---

## 环境准备

### 1. Python 依赖

要求 Python ≥ 3.10：

```bash
pip install -r requirements.txt
```

### 2. Ollama 与本地模型

```bash
# 安装 Ollama: https://ollama.com
ollama pull qwen3:8b   # 默认模型；也可改为 llama3.1:8b、qwen2.5:7b 等
ollama serve           # 若未自动启动，手动启动后台服务
```

---

## 快速开始

```bash
# 进入代码目录
cd code

# 直接运行（默认 RUN_MODE = "both"，两种模式都跑）
python combined_evaluation.py
```

如需单独跑某一种模式或修改超参，编辑 `combined_evaluation.py` 末尾 `main()` 中的 `Config` 即可：

```python
cfg = Config()
cfg.RUN_MODE = "both"      # "combined" / "invited" / "both"
cfg.MODEL    = "qwen3:8b"  # 替换为已在 Ollama 中拉取的模型
cfg.TOP_K    = 3           # RAG 每次检索的相似案例数
cfg.SEED     = 42          # 随机种子，保证数据划分可复现
```

运行完成后：

* 日志：`log/combined_evaluation.log`
* 评估明细 / 指标 / 图表：`rag_output/combined/<时间戳>/` 和 `rag_output/invited_eval/<时间戳>/`

---

## 核心模块说明

| 模块 | 主要类 | 作用 |
| --- | --- | --- |
| `ollama_client.py` | `OllamaClient` | 通过子进程调用本地 Ollama，支持超时重试与维度分数解析 |
| `rag_teacher_predict.py` | `MultiDimensionVectorStore`, `TeacherRAGInference` | 教师评估的多维向量知识库 + RAG 推理 |
| `rag_student_predict.py` | `StudentVectorStore`, `StudentRAGInference` | 学生评估的向量知识库 + RAG 推理 |
| `combined_evaluation.py` | `Config`, `DataSplitter`, `CombinedEvaluator`, `EvaluationRunner`, `ResultVisualizer` | 全局配置、数据分割、两种评估流程编排与可视化 |

提示词模板集中在 `prompts_config.json`，修改提示词无需改动 Python 代码。

---

## 数据格式

`data/data.json` 为学生数据数组，每个元素至少包含以下字段（其余字段会被忽略）：

```jsonc
{
    "就读院校": "...",
    "就读专业": "...",
    "成绩排名百分比": "...",
    "四级成绩": "...",
    "六级成绩": "...",
    "科研经历": "...",
    "项目经历": "...",
    "参加夏令营院校": "...",
    "教育部推免系统开放是否报考我院": "是 | 否",
    "是否录取": "是 | 否"
}
```

`school_level_mapping.json` 为院校层级映射表，可根据需要自行扩展。

---

## License

仅用于学术研究与毕业设计展示，不含任何敏感个人信息。
