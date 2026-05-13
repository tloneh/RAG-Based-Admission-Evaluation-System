#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
            综合评估系统 —— 招生预测两种评估模式的统一入口
================================================================================

本系统是基于 RAG 的招生评估与预测系统的实验入口，提供两种相互独立、可对比
的评估模式：

    ┌──────────┬─────────────────────────────────────────────────────────┐
    │ combined │ 8:2 全量分层评估                                        │
    │          │ ─ 对全部学生按是否受邀/是否录取分层采样 8:2             │
    │          │ ─ 80% 进入向量知识库，20% 作为测试集                    │
    │          │ ─ 同时考查教师"是否发邀请"与学生"是否接受"两阶段       │
    ├──────────┼─────────────────────────────────────────────────────────┤
    │ invited  │ 5:5 受邀学生评估                                        │
    │          │ ─ 未受邀学生全部进入知识库                              │
    │          │ ─ 受邀学生按 50/50 划分（一半入知识库、一半作测试集）   │
    │          │ ─ 仅考查 "学生收到邀请后是否接受" 这一决策              │
    └──────────┴─────────────────────────────────────────────────────────┘

两种模式共用同一套教师/学生 RAG 推理引擎，区别仅在数据划分策略与可比较的
评估目标。`RUN_MODE = "both"` 时会串行运行二者并输出对比表与对比图。

依赖模块
--------
- ``rag_teacher_predict.py``：教师评估 RAG 推理（评估学生综合素质）
- ``rag_student_predict.py``：学生评估 RAG 推理（预测是否接受 offer）
- ``ollama_client.py``     ：本地 Ollama 模型调用封装
- ``prompts_config.json``  ：提示词与评分维度配置

类结构
------
- ``Config``            : 全局配置（阈值 / 路径 / 模型参数 / 运行模式）
- ``DataSplitter``      : 数据集分割（支持 combined / invited 两种模式）
- ``CombinedEvaluator`` : 核心评估逻辑（构建知识库 → 推理 → 判定 → 报告）
- ``EvaluationRunner``  : 流程编排（加载 → 分割 → 构建 → 评估 → 保存）
- ``ResultVisualizer``  : 实验结果可视化（生成论文所需图表）

评分权重
--------
- 教师评估：70%
- 学生评估：30%
    院校层级 (0-25) | 综合竞争力 (0-25) | 地理位置 (0-15) | 综合意愿 (0-35)

正确判定规则
------------
0. 分数调整：学生评分 < 40 时，最终总分 × 0.8
1. 成功招录：调整后总分 ≥ 阈值 且 学生实际入学接受
2. 正确筛除：调整后总分 < 阈值 且 教师未发邀请
3. 预判拒绝：学生评分 < STUDENT_REJECT_THRESHOLD 且 发出邀请后被拒

教师评分维度（满分 100 分）
---------------------------
院校水平 (0-30) | 学业成绩 (0-30) | 科研论文 (0-10)
项目竞赛 (0-10) | 拒绝风险 (0-20，分越高 = 拒绝风险越低 = 越好)

使用方法
--------
```bash
python combined_evaluation.py
```

修改文件底部 ``main()`` 中 ``Config`` 的属性即可切换运行模式与超参数，无需
改动业务逻辑。
"""

import json
import os
import sys
import random
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import matplotlib
import matplotlib.pyplot as plt

# ============================================================
# 日志配置
# ============================================================
# 项目根目录（code/ 的上一级）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(PROJECT_ROOT, "log")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "combined_evaluation.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# ============================================================
# 依赖导入
# ============================================================
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_student_predict import (
    StudentVectorStore,
    StudentRAGInference,
    DataPreparer,
    DEFAULT_DATA_FILE,
)
from rag_teacher_predict import (
    MultiDimensionVectorStore as TeacherVectorStore,
    TeacherRAGInference,
)

# ============================================================
# matplotlib 中文字体（macOS 系统字体）
# ============================================================
matplotlib.rcParams["font.family"] = ["Arial Unicode MS", "PingFang HK", "STHeiti", "Heiti TC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150
matplotlib.rcParams["savefig.dpi"] = 300
matplotlib.rcParams["savefig.bbox"] = "tight"


# ============================================================
# Config — 全局配置
# ============================================================
class Config:
    """
    全局配置类，集中管理所有可调参数。

    修改此类中的属性即可调整系统行为，无需修改业务逻辑代码。
    """

    # ---------- 评分阈值 ----------
    THRESHOLD: int = 70               # 最终得分阈值（≥此值预测接受）
    STUDENT_REJECT_THRESHOLD: int = 70  # 学生评分阈值（<此值触发预判拒绝，与接收线保持一致）
    STUDENT_PENALTY_THRESHOLD: int = 40  # 学生评分惩罚阈值（<此值总分×0.8）

    # ---------- 数据分割 ----------
    KNOWLEDGE_RATIO: float = 0.8      # combined 模式知识库比例（8:2）
    INVITED_TEST_RATIO: float = 0.5   # invited 模式测试集比例（受邀学生中）

    # ---------- 模型参数 ----------
    MODEL: str = "qwen3:8b"
    TOP_K: int = 3
    SEED: int = 42
    TIMEOUT: int = 120

    # ---------- 路径配置 ----------
    # 默认指向项目根目录（code/ 的上一级）；如需自定义，可在 main() 中覆盖
    BASE_DIR: str = PROJECT_ROOT
    DATA_PATH: Optional[str] = None   # None 表示使用 DEFAULT_DATA_FILE

    @property
    def output_dir_combined(self) -> str:
        """combined 模式的基础输出目录（每次运行会在此下创建时间戳子目录）"""
        return os.path.join(self.BASE_DIR, "rag_output", "combined")

    @property
    def output_dir_invited(self) -> str:
        """invited 模式的基础输出目录（每次运行会在此下创建时间戳子目录）"""
        return os.path.join(self.BASE_DIR, "rag_output", "invited_eval")

    # ---------- 运行模式 ----------
    # "combined" : 仅运行 8:2 全量分割评估
    # "invited"  : 仅运行收到邀请学生评估（50%测试/50%知识库）
    # "both"     : 串行运行两种评估模式
    RUN_MODE: str = "both"


# ============================================================
# DataSplitter — 数据集分割
# ============================================================
class DataSplitter:
    """
    数据集分割器，支持两种分割模式：

    - combined 模式：对全量学生按 knowledge_ratio 分层采样（8:2）
    - invited  模式：未受邀学生全部入知识库，受邀学生按 test_ratio 分割
    """

    def __init__(self, seed: int = 42):
        self.seed = seed

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    @staticmethod
    def _group_students(students: List[Dict]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """将学生分为三组：未受邀 / 受邀且接受 / 受邀但拒绝"""
        not_invited = [s for s in students if s.get("教育部推免系统开放是否报考我院") != "是"]
        invited_accepted = [
            s for s in students
            if s.get("教育部推免系统开放是否报考我院") == "是" and s.get("是否录取") == "是"
        ]
        invited_rejected = [
            s for s in students
            if s.get("教育部推免系统开放是否报考我院") == "是" and s.get("是否录取") != "是"
        ]
        return not_invited, invited_accepted, invited_rejected

    @staticmethod
    def _log_groups(students: List[Dict],
                    not_invited: List[Dict],
                    invited_accepted: List[Dict],
                    invited_rejected: List[Dict]):
        total = len(students)
        logger.info("【数据分组统计】")
        logger.info(f"  总学生数: {total}")
        logger.info(f"  ├─ 未收到邀请:    {len(not_invited)} ({100*len(not_invited)/total:.1f}%)")
        logger.info(f"  ├─ 收到邀请且接受: {len(invited_accepted)} ({100*len(invited_accepted)/total:.1f}%)")
        logger.info(f"  └─ 收到邀请但拒绝: {len(invited_rejected)} ({100*len(invited_rejected)/total:.1f}%)")

    def _split_group(self, group: List[Dict], knowledge_ratio: float) -> Tuple[List[Dict], List[Dict]]:
        """对单组按比例分割，保证两侧至少各有1条"""
        shuffled = group.copy()
        random.shuffle(shuffled)
        split_idx = int(len(shuffled) * knowledge_ratio)
        if len(shuffled) >= 2:
            split_idx = max(1, min(split_idx, len(shuffled) - 1))
        return shuffled[:split_idx], shuffled[split_idx:]

    def _verify_split(self, knowledge: List[Dict], eval_data: List[Dict]):
        """打印分割后各集合的分布情况"""
        for name, data in [("知识库", knowledge), ("评估集", eval_data)]:
            if not data:
                continue
            not_inv = sum(1 for s in data if s.get("教育部推免系统开放是否报考我院") != "是")
            accepted = sum(1 for s in data
                           if s.get("教育部推免系统开放是否报考我院") == "是"
                           and s.get("是否录取") == "是")
            rejected = len(data) - not_inv - accepted
            total = len(data)
            logger.info(
                f"  {name}分布: 未邀请{not_inv}({100*not_inv/total:.1f}%) | "
                f"接受{accepted}({100*accepted/total:.1f}%) | "
                f"拒绝{rejected}({100*rejected/total:.1f}%)"
            )

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------
    def split_combined(self, students: List[Dict],
                       knowledge_ratio: float = 0.8) -> Tuple[List[Dict], List[Dict]]:
        """
        Combined 模式：对全量学生分层采样（默认 8:2）。

        Returns:
            (knowledge_data, eval_data)
        """
        random.seed(self.seed)
        not_invited, invited_accepted, invited_rejected = self._group_students(students)
        self._log_groups(students, not_invited, invited_accepted, invited_rejected)

        knowledge_data, eval_data = [], []
        for group_name, group in [
            ("未收到邀请", not_invited),
            ("邀请且接受", invited_accepted),
            ("邀请但拒绝", invited_rejected),
        ]:
            if not group:
                continue
            k, e = self._split_group(group, knowledge_ratio)
            knowledge_data.extend(k)
            eval_data.extend(e)
            logger.info(f"  {group_name}: 知识库 {len(k)} / 评估 {len(e)}")

        random.shuffle(knowledge_data)
        random.shuffle(eval_data)

        logger.info(f"\n【分割结果】")
        logger.info(f"  知识库: {len(knowledge_data)} 条 ({knowledge_ratio:.0%})")
        logger.info(f"  评估集: {len(eval_data)} 条 ({1-knowledge_ratio:.0%})")
        self._verify_split(knowledge_data, eval_data)
        return knowledge_data, eval_data

    def split_invited(self, students: List[Dict],
                      test_ratio: float = 0.5) -> Tuple[List[Dict], List[Dict]]:
        """
        Invited 模式：未受邀学生全部入知识库，受邀学生按 test_ratio 分割。

        Returns:
            (knowledge_data, eval_data)  — eval_data 全部为受邀学生
        """
        random.seed(self.seed)
        not_invited, invited_accepted, invited_rejected = self._group_students(students)
        self._log_groups(students, not_invited, invited_accepted, invited_rejected)

        knowledge_data = list(not_invited)
        eval_data = []
        logger.info(f"\n  未收到邀请学生: 全部 {len(not_invited)} 人放入知识库")

        for group_name, group in [
            ("邀请且接受", invited_accepted),
            ("邀请但拒绝", invited_rejected),
        ]:
            if not group:
                continue
            k, e = self._split_group(group, 1 - test_ratio)
            knowledge_data.extend(k)
            eval_data.extend(e)
            logger.info(f"  {group_name}: 知识库 {len(k)} / 测试 {len(e)}")

        random.shuffle(knowledge_data)
        random.shuffle(eval_data)

        eval_accepted = sum(1 for s in eval_data if s.get("是否录取") == "是")
        logger.info(f"\n【分割结果】")
        logger.info(f"  知识库: {len(knowledge_data)} 条")
        logger.info(f"  测试集: {len(eval_data)} 条 (全部为收到邀请的学生)")
        logger.info(f"  测试集分布: 接受 {eval_accepted} / 拒绝 {len(eval_data) - eval_accepted}")
        return knowledge_data, eval_data


# ============================================================
# CombinedEvaluator — 核心评估逻辑
# ============================================================
class CombinedEvaluator:
    """
    核心评估器，负责：
    - 构建向量知识库
    - 创建推理引擎
    - 逐条评估学生并判定结果
    - 计算评估指标
    - 保存详细报告
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = cfg.MODEL
        self.timeout = cfg.TIMEOUT

        # 向量知识库（由 EvaluationRunner 注入）
        self.student_vector_store: Optional[StudentVectorStore] = None
        self.teacher_vector_store: Optional[TeacherVectorStore] = None

        # 推理引擎
        self.student_inference: Optional[StudentRAGInference] = None
        self.teacher_inference: Optional[TeacherRAGInference] = None

        # 详细评估记录（每次 evaluate() 后更新）
        self.detailed_results: List[Dict] = []

    # ------------------------------------------------------------------
    # 知识库 & 推理引擎
    # ------------------------------------------------------------------
    def build_knowledge_base(self, knowledge_data: List[Dict], all_students: List[Dict]):
        """构建向量知识库（学生库仅存受邀学生，教师库存全量）"""
        logger.info("\n【构建向量知识库】")
        invited_knowledge = [
            s for s in knowledge_data
            if s.get("教育部推免系统开放是否报考我院") == "是"
        ]
        self.student_vector_store = StudentVectorStore()
        self.student_vector_store.add_cases(invited_knowledge)
        logger.info(f"  学生知识库: {len(invited_knowledge)} 条案例（受邀学生）")

        self.teacher_vector_store = TeacherVectorStore()
        self.teacher_vector_store.add_cases(all_students)
        logger.info(f"  教师知识库: {len(all_students)} 条案例（全量）")

    def create_inference_engines(self) -> bool:
        """创建推理引擎，返回 Ollama 环境是否可用"""
        logger.info("\n【创建推理引擎】")
        self.teacher_inference = TeacherRAGInference(
            self.teacher_vector_store, model=self.model, timeout=self.timeout
        )
        self.student_inference = StudentRAGInference(
            self.student_vector_store,
            teacher_vector_store=self.teacher_vector_store,
            model=self.model,
            timeout=self.timeout,
        )
        if self.student_inference.check_available():
            logger.info("  ✓ Ollama 环境检查通过")
            return True
        logger.error("  ✗ Ollama 环境检查失败")
        return False

    # ------------------------------------------------------------------
    # 判定逻辑
    # ------------------------------------------------------------------
    def is_correct_prediction(
        self,
        final_score: int,
        student_total: int,
        actual_invited: bool,
        actual_accepted: bool,
    ) -> Tuple[bool, str, int]:
        """
        判断预测是否正确，返回 (is_correct, reason_type, adjusted_score)。

        规则：
          0. student_total < STUDENT_PENALTY_THRESHOLD → adjusted_score = final_score × 0.8
          1. adjusted_score ≥ THRESHOLD 且 actual_accepted          → 成功招录（正确）
          2. adjusted_score < THRESHOLD 且 not actual_invited        → 正确筛除（正确）
          3. student_total < STUDENT_REJECT_THRESHOLD
             且 actual_invited 且 not actual_accepted                → 预判拒绝（正确）
          其余情况均为错误。
        """
        cfg = self.cfg
        adjusted_score = (
            int(final_score * 0.8)
            if student_total < cfg.STUDENT_PENALTY_THRESHOLD
            else final_score
        )
        predict_accept = adjusted_score >= cfg.THRESHOLD

        if predict_accept and actual_accepted:
            return True, "成功招录", adjusted_score
        if not predict_accept and not actual_invited:
            return True, "正确筛除", adjusted_score
        if student_total < cfg.STUDENT_REJECT_THRESHOLD and actual_invited and not actual_accepted:
            return True, "预判拒绝", adjusted_score

        # 错误情况
        if predict_accept and not actual_accepted:
            reason = "误判接受" if actual_invited else "误判接受(未邀请)"
        elif not predict_accept and actual_accepted:
            reason = "错过人才"
        elif student_total >= cfg.STUDENT_REJECT_THRESHOLD:
            reason = f"预判拒绝条件不满足(学生分{student_total}≥{cfg.STUDENT_REJECT_THRESHOLD})"
        else:
            reason = "其他错误"
        return False, reason, adjusted_score
    
    # ------------------------------------------------------------------
    # 评估主流程
    # ------------------------------------------------------------------
    def evaluate(self, eval_data: List[Dict], top_k: int = 3) -> Dict:
        """
        对评估集逐条调用学生推理引擎，汇总结果并计算指标。

        Returns:
            {"results": [...], "metrics": {...}, "config": {...}}
        """
        cfg = self.cfg
        logger.info(f"\n{'='*60}")
        logger.info(f"【综合评估】共 {len(eval_data)} 名学生")
        logger.info(f"阈值设置: 最终分≥{cfg.THRESHOLD}预测接受")
        logger.info(f"预判拒绝规则: 学生分<{cfg.STUDENT_REJECT_THRESHOLD} 且 发邀请后被拒")
        logger.info(f"{'='*60}")

        results: List[Dict] = []
        self.detailed_results = []

        for i, student in enumerate(eval_data):
            school = student.get("就读院校", "未知")[:25]
            logger.info(f"\n[{i+1}/{len(eval_data)}] {school}...")

            try:
                actual_invited  = student.get("教育部推免系统开放是否报考我院") == "是"
                actual_accepted = student.get("是否录取") == "是"

                pred = self.student_inference.evaluate(student, top_k=top_k)

                final_score    = pred["total_score"]
                teacher_score  = pred.get("teacher_score", 0)
                student_total  = pred.get("student_total", 0)
                scores         = pred.get("scores", {})
                teacher_scores = pred.get("teacher_scores", {})
                reject_risk_score = teacher_scores.get("拒绝风险", 10)

                is_correct, reason_type, adjusted_score = self.is_correct_prediction(
                    final_score, student_total, actual_invited, actual_accepted
                )

                result = {
                    "student": school,
                    "final_score": final_score,
                    "adjusted_score": adjusted_score,
                    "teacher_score": teacher_score,
                    "student_total": student_total,
                    "scores": scores,
                    "teacher_scores": teacher_scores,
                    "predict_accept": adjusted_score >= cfg.THRESHOLD,
                    "actual_invited": actual_invited,
                    "actual_accepted": actual_accepted,
                    "is_correct": is_correct,
                    "reason_type": reason_type,
                }
                results.append(result)

                # 详细记录（含大模型思考过程）
                self.detailed_results.append({
                    "序号": i + 1,
                    "学生院校": student.get("就读院校", "未知"),
                    "学生专业": student.get("就读专业", "未知"),
                    "评估时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "学生原始信息": {
                        "院校": student.get("就读院校", "未知"),
                        "专业": student.get("就读专业", "未知"),
                        "成绩": student.get("学业成绩", "未知"),
                        "科研": student.get("科研经历", "未知"),
                        "项目": student.get("项目经历", "未知"),
                        "夏令营": student.get("参加夏令营院校", "未知"),
                        "推免方向": student.get("推免方向", "未知"),
                    },
                    "大模型思考过程": pred.get("reasoning", "未获取到思考过程"),
                    "评分详情": {
                        "最终总分": final_score,
                        "教师评估分": teacher_score,
                        "教师评分明细": teacher_scores,
                        "学生评估小计": student_total,
                        "学生各维度得分": {
                            "院校层级": scores.get("院校层级", 0),
                            "综合竞争力": scores.get("综合竞争力", 0),
                            "地理位置意愿": scores.get("地理位置意愿", 0),
                            "综合意愿": scores.get("综合意愿", 0),
                        },
                    },
                    "预测结果": {
                        "预测接受": final_score >= cfg.THRESHOLD,
                        "预测说明": "接受" if final_score >= cfg.THRESHOLD else "拒绝",
                    },
                    "真实标签": {
                        "是否收到邀请": actual_invited,
                        "是否接受录取": actual_accepted,
                        "真实说明": "接受" if actual_accepted else ("拒绝" if actual_invited else "未收到邀请"),
                    },
                    "判定结果": {"是否正确": is_correct, "判定类型": reason_type},
                    "参考案例": pred.get("references", []),
                })

                # 控制台输出
                status = "✓" if is_correct else "✗"
                pred_str = (
                    "拒绝(预判)" if reason_type == "预判拒绝"
                    else ("接受" if adjusted_score >= cfg.THRESHOLD else "拒绝")
                )
                actual_str = "接受" if actual_accepted else ("拒绝" if actual_invited else "未邀请")
                score_str = (
                    f"{final_score}分*8={adjusted_score}分"
                    if adjusted_score != final_score
                    else f"{final_score}分"
                )
                logger.info(f"  {status} 预测:{score_str}->{pred_str} | 实际:{actual_str} | {reason_type}")
                teacher_detail = (
                    f"院校:{teacher_scores.get('院校水平',0)}/30 "
                    f"学业:{teacher_scores.get('学业成绩',0)}/30 "
                    f"科研:{teacher_scores.get('科研论文',0)}/10 "
                    f"项目:{teacher_scores.get('项目竞赛',0)}/10 "
                    f"拒绝风险:{reject_risk_score}/20"
                )
                logger.info(f"      教师总分:{teacher_score} ({teacher_detail})")
                logger.info(
                    f"      学生:{student_total} "
                    f"(院校:{scores.get('院校层级',0)}/25 "
                    f"竞争力:{scores.get('综合竞争力',0)}/25 "
                    f"地理:{scores.get('地理位置意愿',0)}/15 "
                    f"意愿:{scores.get('综合意愿',0)}/35)"
                )

            except Exception as e:
                logger.error(f"  ✗ 评估错误: {str(e)[:50]}")
                results.append({
                    "student": school,
                    "error": str(e),
                    "is_correct": False,
                    "reason_type": "评估错误",
                })
                self.detailed_results.append({
                    "序号": i + 1,
                    "学生院校": student.get("就读院校", "未知"),
                    "评估时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "错误信息": str(e),
                    "判定结果": {"是否正确": False, "判定类型": "评估错误"},
                })

        metrics = self._calculate_metrics(results)
        return {
            "results": results,
            "metrics": metrics,
            "config": {
                "threshold": cfg.THRESHOLD,
                "student_reject_threshold": cfg.STUDENT_REJECT_THRESHOLD,
                "knowledge_ratio": cfg.KNOWLEDGE_RATIO,
            },
        }
    
    def _calculate_metrics(self, results: List[Dict]) -> Dict:
        """计算准确率、精确率、召回率、F1 等指标"""
        valid_results = [r for r in results if "error" not in r]
        if not valid_results:
            return {"error": "无有效结果"}

        total   = len(valid_results)
        correct = sum(1 for r in valid_results if r["is_correct"])

        reason_counts: Dict[str, int] = {}
        for r in valid_results:
            reason_counts[r["reason_type"]] = reason_counts.get(r["reason_type"], 0) + 1

        # 混淆矩阵（仅受邀学生）
        invited_results = [r for r in valid_results if r["actual_invited"]]
        if invited_results:
            tp = sum(1 for r in invited_results if r["predict_accept"] and r["actual_accepted"])
            fp = sum(1 for r in invited_results if r["predict_accept"] and not r["actual_accepted"])
            fn = sum(1 for r in invited_results if not r["predict_accept"] and r["actual_accepted"])
            tn = sum(1 for r in invited_results if not r["predict_accept"] and not r["actual_accepted"])
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        else:
            tp = fp = fn = tn = 0
            precision = recall = f1 = 0

        return {
            "total_samples": total,
            "correct_predictions": correct,
            "accuracy": correct / total if total > 0 else 0,
            "reason_breakdown": reason_counts,
            "invited_confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        }
    
    # ------------------------------------------------------------------
    # 报告输出
    # ------------------------------------------------------------------
    def save_detailed_report(self, output_dir: str, metrics: Dict, timestamp: str = "") -> str:
        """保存 JSON + TXT 格式的详细评估报告，文件名含时间戳后缀"""
        os.makedirs(output_dir, exist_ok=True)
        cfg = self.cfg

        full_report = {
            "报告信息": {
                "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "模型": self.model,
                "评估学生数": len(self.detailed_results),
            },
            "配置参数": {
                "最终分阈值": cfg.THRESHOLD,
                "学生拒绝阈值": cfg.STUDENT_REJECT_THRESHOLD,
                "知识库比例": cfg.KNOWLEDGE_RATIO,
            },
            "评估总结": {
                "总样本数": metrics.get("total_samples", 0),
                "正确预测数": metrics.get("correct_predictions", 0),
                "准确率": f"{metrics.get('accuracy', 0):.2%}",
                "精确率": f"{metrics.get('precision', 0):.2%}",
                "召回率": f"{metrics.get('recall', 0):.2%}",
                "F1分数": f"{metrics.get('f1_score', 0):.2%}",
                "判定类型分布": metrics.get("reason_breakdown", {}),
                "混淆矩阵(仅受邀学生)": metrics.get("invited_confusion_matrix", {}),
            },
            "判定规则说明": {
                "成功招录": f"预测分≥{cfg.THRESHOLD} 且 实际接受入学",
                "正确筛除": f"预测分<{cfg.THRESHOLD} 且 老师未发邀请",
                "预判拒绝": f"学生分<{cfg.STUDENT_REJECT_THRESHOLD} 且 发邀请后被拒",
            },
            "详细评估记录": self.detailed_results,
        }

        # 文件名后缀
        suffix = f"_{timestamp}" if timestamp else ""

        # JSON 报告
        json_path = os.path.join(output_dir, f"evaluation_detail{suffix}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(full_report, f, ensure_ascii=False, indent=2)
        logger.info(f"\n✓ 详细评估报告(JSON)已保存: {json_path}")

        # TXT 报告
        txt_path = os.path.join(output_dir, f"evaluation_detail{suffix}.txt")
        self._save_text_report(txt_path, full_report)
        return json_path

    def _save_text_report(self, filepath: str, report: Dict):
        """将报告字典写成可读的文本格式"""
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("                    综合评估详细报告\n")
            f.write("=" * 80 + "\n\n")

            info = report["报告信息"]
            f.write(f"【报告信息】\n  生成时间: {info['生成时间']}\n  使用模型: {info['模型']}\n  评估学生数: {info['评估学生数']}\n\n")

            config = report["配置参数"]
            f.write(f"【配置参数】\n  最终分阈值: {config['最终分阈值']}\n  学生拒绝阈值: {config['学生拒绝阈值']}\n  知识库比例: {config['知识库比例']:.0%}\n\n")

            summary = report["评估总结"]
            f.write(f"【评估总结】\n")
            for k in ["总样本数", "正确预测数", "准确率", "精确率", "召回率", "F1分数"]:
                f.write(f"  {k}: {summary[k]}\n")
            f.write(f"\n  判定类型分布:\n")
            for reason, count in summary["判定类型分布"].items():
                f.write(f"    - {reason}: {count}\n")
            f.write("\n")

            rules = report["判定规则说明"]
            f.write(f"【判定规则说明】\n")
            for name, desc in rules.items():
                f.write(f"  {name}: {desc}\n")
            f.write("\n")

            f.write("=" * 80 + "\n                    各学生详细评估记录\n" + "=" * 80 + "\n\n")

            for record in report["详细评估记录"]:
                f.write("-" * 60 + "\n")
                f.write(f"【学生 #{record.get('序号', '?')}】 {record.get('学生院校', '未知')}\n")
                f.write("-" * 60 + "\n")

                if "错误信息" in record:
                    f.write(f"  ⚠ 评估错误: {record['错误信息']}\n\n")
                    continue

                info = record.get("学生原始信息", {})
                f.write(f"\n[基本信息]\n")
                for k in ["院校", "专业", "成绩", "科研", "项目", "夏令营"]:
                    f.write(f"  {k}: {info.get(k, '未知')}\n")

                scores = record.get("评分详情", {})
                f.write(f"\n[评分详情]\n")
                f.write(f"  最终总分: {scores.get('最终总分', 0)}\n")
                f.write(f"  教师评估分: {scores.get('教师评估分', 0)}\n")
                f.write(f"  学生评估小计: {scores.get('学生评估小计', 0)}\n")
                teacher_dims = scores.get("教师评分明细", {})
                f.write(f"  教师评分明细:\n")
                f.write(f"    - 院校水平: {teacher_dims.get('院校水平', 0)}/30\n")
                f.write(f"    - 学业成绩: {teacher_dims.get('学业成绩', 0)}/30\n")
                f.write(f"    - 科研论文: {teacher_dims.get('科研论文', 0)}/10\n")
                f.write(f"    - 项目竞赛: {teacher_dims.get('项目竞赛', 0)}/10\n")
                f.write(f"    - 拒绝风险: {teacher_dims.get('拒绝风险', 0)}/20\n")
                student_dims = scores.get("学生各维度得分", {})
                f.write(f"  学生各维度得分:\n")
                f.write(f"    - 院校层级: {student_dims.get('院校层级', 0)}/25\n")
                f.write(f"    - 综合竞争力: {student_dims.get('综合竞争力', 0)}/25\n")
                f.write(f"    - 地理位置意愿: {student_dims.get('地理位置意愿', 0)}/15\n")
                f.write(f"    - 综合意愿: {student_dims.get('综合意愿', 0)}/35\n")

                pred   = record.get("预测结果", {})
                actual = record.get("真实标签", {})
                judge  = record.get("判定结果", {})
                f.write(f"\n[预测与判定]\n")
                f.write(f"  预测结果: {pred.get('预测说明', '未知')}\n")
                f.write(f"  真实情况: {actual.get('真实说明', '未知')}\n")
                f.write(f"  判定结果: {'✓ 正确' if judge.get('是否正确') else '✗ 错误'} ({judge.get('判定类型', '未知')})\n")

                reasoning = record.get("大模型思考过程", "未获取")
                f.write(f"\n[大模型思考过程]\n")
                if reasoning and reasoning != "未获取到思考过程":
                    for line in reasoning.split("\n"):
                        f.write(f"  {line}\n")
                else:
                    f.write(f"  {reasoning}\n")
                f.write("\n")

        logger.info(f"✓ 文本格式报告已保存: {filepath}")

    def print_report(self, eval_result: Dict):
        """在日志中打印评估报告摘要"""
        cfg = self.cfg
        logger.info(f"\n{'='*60}\n【综合评估报告】\n{'='*60}")

        metrics = eval_result["metrics"]
        config  = eval_result["config"]

        if "error" in metrics:
            logger.error(f"错误: {metrics['error']}")
            return

        logger.info(f"\n【配置参数】")
        logger.info(f"  最终分阈值: {config['threshold']}")
        logger.info(f"  学生拒绝阈值: {config.get('student_reject_threshold', cfg.STUDENT_REJECT_THRESHOLD)}")
        logger.info(f"  数据分割比例: {config['knowledge_ratio']:.0%} 知识库")

        logger.info(f"\n【总体结果】")
        logger.info(f"  总样本数: {metrics['total_samples']}")
        logger.info(f"  正确预测: {metrics['correct_predictions']}")
        logger.info(f"  准确率: {metrics['accuracy']:.2%}")

        logger.info(f"\n【正确类型分布】")
        for reason, count in sorted(metrics["reason_breakdown"].items(), key=lambda x: -x[1]):
            pct    = 100 * count / metrics["total_samples"]
            status = "✓" if reason in {"成功招录", "正确筛除", "预判拒绝"} else "✗"
            logger.info(f"  {status} {reason}: {count} ({pct:.1f}%)")

        correct_reasons = ["成功招录", "正确筛除", "预判拒绝"]
        cb = {r: metrics["reason_breakdown"].get(r, 0) for r in correct_reasons}
        logger.info(f"\n【正确预测明细】")
        logger.info(f"  成功招录: {cb['成功招录']} (预测接受 且 实际接受)")
        logger.info(f"  正确筛除: {cb['正确筛除']} (预测拒绝 且 未发邀请)")
        logger.info(f"  预判拒绝: {cb['预判拒绝']} (学生分<{cfg.STUDENT_REJECT_THRESHOLD} 且 发邀请后被拒)")

        cm = metrics["invited_confusion_matrix"]
        logger.info(f"\n【混淆矩阵】(仅收到邀请的学生)")
        logger.info(f"              预测接受  预测拒绝")
        logger.info(f"  实际接受    {cm['tp']:^8}  {cm['fn']:^8}")
        logger.info(f"  实际拒绝    {cm['fp']:^8}  {cm['tn']:^8}")

        logger.info(f"\n【性能指标】(仅收到邀请的学生)")
        logger.info(f"  精确率 (Precision): {metrics['precision']:.2%}")
        logger.info(f"  召回率 (Recall):    {metrics['recall']:.2%}")
        logger.info(f"  F1 分数:            {metrics['f1_score']:.2%}")

        logger.info(f"\n【指标说明】")
        logger.info(f"  准确率: 包含所有三种正确情况（成功招录+正确筛除+预判拒绝）")
        logger.info(f"  精确率: 预测接受中实际接受的比例")
        logger.info(f"  召回率: 实际接受中被正确预测的比例")


# ============================================================
# EvaluationRunner — 流程编排
# ============================================================
class EvaluationRunner:
    """
    流程编排器，将"加载数据 → 分割 → 构建知识库 → 评估 → 保存报告 → 生成图片"
    封装为两种可复用的运行模式：

    - run_combined()  : 8:2 全量分割评估
    - run_invited()   : 受邀学生 50%/50% 评估
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.splitter  = DataSplitter(seed=cfg.SEED)
        self.evaluator = CombinedEvaluator(cfg)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _load_data(self) -> List[Dict]:
        """加载学生数据，返回列表"""
        data_path = self.cfg.DATA_PATH or DEFAULT_DATA_FILE
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"数据文件不存在: {data_path}")
        with open(data_path, "r", encoding="utf-8") as f:
            students = json.load(f)
        logger.info(f"✓ 从 {data_path} 加载了 {len(students)} 条学生数据")
        return students

    def _setup_engines(self, knowledge_data: List[Dict], all_students: List[Dict]) -> bool:
        """构建知识库并创建推理引擎，返回是否成功"""
        self.evaluator.build_knowledge_base(knowledge_data, all_students)
        return self.evaluator.create_inference_engines()

    def _save_result(self, output_dir: str, prefix: str, timestamp: str,
                     eval_result: Dict, extra_info: Dict) -> str:
        """保存评估结果摘要 JSON，文件名含时间戳，返回文件路径"""
        os.makedirs(output_dir, exist_ok=True)
        result_path = os.path.join(output_dir, f"{prefix}_{timestamp}.json")
        save_data = {
            "timestamp": datetime.now().isoformat(),
            "config": eval_result["config"],
            "metrics": eval_result["metrics"],
            "model": self.cfg.MODEL,
            "top_k": self.cfg.TOP_K,
            "seed": self.cfg.SEED,
            **extra_info,
        }
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        logger.info(f"\n✓ 评估结果已保存到: {result_path}")
        return result_path

    def _generate_figures(self, eval_result: Dict, output_dir: str, timestamp: str, mode: str):
        """生成实验分析图片，保存到 output_dir/figures/"""
        logger.info("\n【生成实验分析图片】")
        figures_dir = os.path.join(output_dir, "figures")
        visualizer = ResultVisualizer(output_dir=figures_dir, cfg=self.cfg, timestamp=timestamp)
        visualizer.generate_all(eval_result, mode=mode)

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------
    def run_combined(self) -> Dict:
        """
        Combined 模式：对全量学生按 8:2 分层采样，评估 20% 测试集。
        """
        cfg = self.cfg
        logger.info(f"\n{'#'*60}")
        logger.info("【模式1】8:2 全量分割评估")
        logger.info(f"{'#'*60}")
        logger.info(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"数据分割: {cfg.KNOWLEDGE_RATIO:.0%} 知识库 / {1-cfg.KNOWLEDGE_RATIO:.0%} 评估集")
        logger.info(f"使用模型: {cfg.MODEL}, RAG检索数: {cfg.TOP_K}, 随机种子: {cfg.SEED}")

        logger.info("\n【第一步】加载数据")
        all_students = self._load_data()

        logger.info("\n【第二步】分割数据集 (8:2)")
        knowledge_data, eval_data = self.splitter.split_combined(
            all_students, knowledge_ratio=cfg.KNOWLEDGE_RATIO
        )

        logger.info("\n【第三步】构建知识库 & 推理引擎")
        if not self._setup_engines(knowledge_data, all_students):
            return {"error": "Ollama 环境检查失败"}

        logger.info("\n【第四步】执行评估")
        eval_result = self.evaluator.evaluate(eval_data, top_k=cfg.TOP_K)

        self.evaluator.print_report(eval_result)

        logger.info("\n【第五步】保存结果")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = cfg.output_dir_combined
        os.makedirs(output_dir, exist_ok=True)
        self._save_result(output_dir, "combined_evaluation_result", timestamp, eval_result, {})
        self.evaluator.save_detailed_report(output_dir, eval_result["metrics"], timestamp)

        logger.info("\n【第六步】生成图片")
        self._generate_figures(eval_result, output_dir, timestamp, mode="combined")

        logger.info(f"\n{'#'*60}\nCombined 评估完成! 结果保存至: {output_dir}\n{'#'*60}")
        return eval_result

    def run_invited(self) -> Dict:
        """
        Invited 模式：未受邀学生全部入知识库，受邀学生按 50%/50% 分割评估。
        """
        cfg = self.cfg
        logger.info(f"\n{'#'*60}")
        logger.info("【模式2】收到邀请学生评估（50%测试/50%知识库）")
        logger.info(f"{'#'*60}")
        logger.info(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"收到邀请学生分割: {cfg.INVITED_TEST_RATIO:.0%} 测试集 / {1-cfg.INVITED_TEST_RATIO:.0%} 知识库")
        logger.info(f"未收到邀请学生: 全部放入知识库")
        logger.info(f"使用模型: {cfg.MODEL}, RAG检索数: {cfg.TOP_K}, 随机种子: {cfg.SEED}")

        logger.info("\n【第一步】加载数据")
        all_students = self._load_data()

        logger.info("\n【第二步】分割数据集 (Invited 模式)")
        knowledge_data, eval_data = self.splitter.split_invited(
            all_students, test_ratio=cfg.INVITED_TEST_RATIO
        )

        logger.info("\n【第三步】构建知识库 & 推理引擎")
        if not self._setup_engines(knowledge_data, all_students):
            return {"error": "Ollama 环境检查失败"}

        logger.info("\n【第四步】执行评估")
        eval_result = self.evaluator.evaluate(eval_data, top_k=cfg.TOP_K)

        self.evaluator.print_report(eval_result)

        logger.info("\n【第五步】保存结果")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = cfg.output_dir_invited
        os.makedirs(output_dir, exist_ok=True)
        not_invited_count = sum(
            1 for s in all_students if s.get("教育部推免系统开放是否报考我院") != "是"
        )
        self._save_result(
            output_dir, "invited_student_evaluation_result", timestamp,
            eval_result, {
                "test_ratio": cfg.INVITED_TEST_RATIO,
                "data_split": {
                    "not_invited_to_knowledge": not_invited_count,
                    "knowledge_total": len(knowledge_data),
                    "eval_total": len(eval_data),
                },
            }
        )
        self.evaluator.save_detailed_report(output_dir, eval_result["metrics"], timestamp)

        logger.info("\n【第六步】生成图片")
        self._generate_figures(eval_result, output_dir, timestamp, mode="invited")

        logger.info(f"\n{'#'*60}\nInvited 评估完成! 结果保存至: {output_dir}\n{'#'*60}")
        return eval_result


class ResultVisualizer:
    """
    实验结果可视化器

    生成论文所需的实验分析图片，保存到指定目录供 LaTeX 论文使用。

    生成的图片列表：
    1.  confusion_matrix.png          - 混淆矩阵热力图
    2.  precision_recall_bar.png      - 精确率/召回率/F1 横向条形图
    3.  reason_breakdown.png          - 判定类型分布饼图
    4.  score_distribution.png        - 预测分数分布直方图
    5.  threshold_sensitivity.png     - 阈值敏感性分析折线图
    6.  teacher_score_radar.png       - 教师评分各维度雷达图
    7.  dimension_boxplot.png         - 各维度分数箱线图
    8.  score_scatter.png             - 总分散点图
    9.  teacher_vs_student_scatter.png - 教师分 vs 学生分散点图
    10. student_dimension_stacked.png  - 学生三维度堆叠条形图
    11. score_vs_dimensions.png        - 综合得分 vs 各维度散点矩阵
    12. metrics_comparison.png         - 两种模式指标对比（需同时传入两组结果）
    """

    # 默认决策阈值（与 Config 保持一致，可在实例化时覆盖）
    DEFAULT_THRESHOLD: int = 70
    DEFAULT_STUDENT_REJECT_THRESHOLD: int = 70

    def __init__(self, output_dir: str = os.path.join(PROJECT_ROOT, "output", "figures"),
                 cfg: Optional[Config] = None, timestamp: str = ""):
        self.output_dir = output_dir
        self.timestamp = timestamp
        self.threshold = cfg.THRESHOLD if cfg else self.DEFAULT_THRESHOLD
        self.student_reject_threshold = (
            cfg.STUDENT_REJECT_THRESHOLD if cfg else self.DEFAULT_STUDENT_REJECT_THRESHOLD
        )
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. 混淆矩阵热力图
    # ------------------------------------------------------------------
    def plot_confusion_matrix(self, cm: dict, title: str = "混淆矩阵", filename: str = "confusion_matrix.png"):
        """
        绘制混淆矩阵热力图
        
        Args:
            cm: {"tp": int, "fp": int, "fn": int, "tn": int}
            title: 图标题
            filename: 输出文件名
        """
        import matplotlib.pyplot as plt
        import numpy as np

        matrix = np.array([
            [cm.get("tp", 0), cm.get("fn", 0)],
            [cm.get("fp", 0), cm.get("tn", 0)]
        ])

        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
        plt.colorbar(im, ax=ax)

        classes = ["预测接受", "预测拒绝"]
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(classes, fontsize=11)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(["实际接受", "实际拒绝"], fontsize=11)

        thresh = matrix.max() / 2.0
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]),
                        ha="center", va="center", fontsize=14, fontweight="bold",
                        color="white" if matrix[i, j] > thresh else "black")

        ax.set_xlabel("预测标签", fontsize=12)
        ax.set_ylabel("真实标签", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

        # 标注 TP/FN/FP/TN
        labels = [["TP", "FN"], ["FP", "TN"]]
        for i in range(2):
            for j in range(2):
                ax.text(j + 0.38, i + 0.38, labels[i][j],
                        ha="center", va="center", fontsize=9,
                        color="gray", style="italic")

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        logger.info(f"  ✓ 混淆矩阵热力图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 2. 各指标对比柱状图（两种评估模式对比）
    # ------------------------------------------------------------------
    def plot_metrics_comparison(self,
                                combined_metrics: dict,
                                invited_metrics: dict,
                                filename: str = "metrics_comparison.png"):
        """
        绘制 Combined(8:2) 与 Invited(50%) 两种模式的指标对比分组柱状图
        """
        import matplotlib.pyplot as plt
        import numpy as np

        metrics_names = ["准确率", "精确率", "召回率", "F1分数"]
        keys = ["accuracy", "precision", "recall", "f1_score"]

        combined_vals = [combined_metrics.get(k, 0) * 100 for k in keys]
        invited_vals  = [invited_metrics.get(k, 0) * 100 for k in keys]

        x = np.arange(len(metrics_names))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 5))
        bars1 = ax.bar(x - width / 2, combined_vals, width,
                       label="Combined (8:2全量)", color="#4C72B0", alpha=0.85, edgecolor="white")
        bars2 = ax.bar(x + width / 2, invited_vals, width,
                       label="Invited (50%受邀)", color="#DD8452", alpha=0.85, edgecolor="white")

        # 数值标注
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)

        ax.set_xlabel("评估指标", fontsize=12)
        ax.set_ylabel("指标值 (%)", fontsize=12)
        ax.set_title("两种评估模式性能指标对比", fontsize=13, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_names, fontsize=11)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=10)
        ax.yaxis.grid(True, linestyle="--", alpha=0.6)
        ax.set_axisbelow(True)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        logger.info(f"  ✓ 指标对比柱状图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 3. 判定类型分布饼图
    # ------------------------------------------------------------------
    def plot_reason_breakdown(self, reason_breakdown: dict,
                              title: str = "预测判定类型分布",
                              filename: str = "reason_breakdown.png"):
        """
        绘制判定类型分布饼图（正确/错误分类着色）
        """
        import matplotlib.pyplot as plt

        correct_types = {"成功招录", "正确筛除", "预判拒绝"}
        labels, sizes, colors = [], [], []
        color_map = {
            "成功招录": "#2ecc71",
            "正确筛除": "#27ae60",
            "预判拒绝": "#1abc9c",
            "误判接受": "#e74c3c",
            "错过人才": "#c0392b",
            "评估错误": "#95a5a6",
        }

        for reason, count in sorted(reason_breakdown.items(), key=lambda x: -x[1]):
            labels.append(f"{reason}\n({count})")
            sizes.append(count)
            colors.append(color_map.get(reason, "#bdc3c7"))

        fig, ax = plt.subplots(figsize=(7, 5))
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors,
            autopct="%1.1f%%", startangle=140,
            pctdistance=0.75,
            wedgeprops={"edgecolor": "white", "linewidth": 1.5}
        )
        for autotext in autotexts:
            autotext.set_fontsize(9)
        for text in texts:
            text.set_fontsize(10)

        ax.set_title(title, fontsize=13, fontweight="bold", pad=15)

        # 图例说明正确/错误
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#2ecc71", label="正确预测（绿色系）"),
            Patch(facecolor="#e74c3c", label="错误预测（红色系）"),
        ]
        ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        logger.info(f"  ✓ 判定类型分布饼图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 4. 预测分数分布直方图
    # ------------------------------------------------------------------
    def plot_score_distribution(self, results: list,
                                threshold: int = None,
                                filename: str = "score_distribution.png"):
        """
        绘制预测分数分布直方图，区分正确/错误预测，标注阈值线
        """
        import matplotlib.pyplot as plt
        import numpy as np

        if threshold is None:
            threshold = self.threshold
        valid = [r for r in results if "error" not in r and "adjusted_score" in r]
        if not valid:
            logger.warning("  ⚠ 无有效分数数据，跳过分数分布图")
            return None

        correct_scores   = [r["adjusted_score"] for r in valid if r["is_correct"]]
        incorrect_scores = [r["adjusted_score"] for r in valid if not r["is_correct"]]

        fig, ax = plt.subplots(figsize=(8, 5))
        bins = range(0, 105, 5)

        ax.hist(correct_scores,   bins=bins, alpha=0.7, color="#2ecc71",
                label=f"正确预测 (n={len(correct_scores)})",  edgecolor="white")
        ax.hist(incorrect_scores, bins=bins, alpha=0.7, color="#e74c3c",
                label=f"错误预测 (n={len(incorrect_scores)})", edgecolor="white")

        ax.axvline(x=threshold, color="#2c3e50", linestyle="--", linewidth=2,
                   label=f"决策阈值 = {threshold}")
        ax.text(threshold + 1, ax.get_ylim()[1] * 0.9,
                f"阈值={threshold}", color="#2c3e50", fontsize=10)

        ax.set_xlabel("预测综合得分", fontsize=12)
        ax.set_ylabel("样本数量", fontsize=12)
        ax.set_title("预测分数分布（正确 vs 错误）", fontsize=13, fontweight="bold", pad=12)
        ax.legend(fontsize=10)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        logger.info(f"  ✓ 分数分布直方图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 5. 精确率/召回率/F1 横向条形图（单次评估）
    # ------------------------------------------------------------------
    def plot_prf_bar(self, metrics: dict,
                     title: str = "精确率 / 召回率 / F1 分数",
                     filename: str = "precision_recall_bar.png"):
        """
        绘制单次评估的 Precision / Recall / F1 横向条形图
        """
        import matplotlib.pyplot as plt
        import numpy as np

        labels = ["精确率\n(Precision)", "召回率\n(Recall)", "F1 分数\n(F1-Score)"]
        values = [
            metrics.get("precision", 0) * 100,
            metrics.get("recall", 0) * 100,
            metrics.get("f1_score", 0) * 100,
        ]
        colors = ["#4C72B0", "#55A868", "#C44E52"]

        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.barh(labels, values, color=colors, alpha=0.85,
                       edgecolor="white", height=0.5)

        for bar, val in zip(bars, values):
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=11, fontweight="bold")

        ax.set_xlim(0, 110)
        ax.set_xlabel("指标值 (%)", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.xaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

        # 标注准确率
        acc = metrics.get("accuracy", 0) * 100
        ax.text(0.98, 0.05, f"整体准确率: {acc:.1f}%",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, color="#555",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f0f0", alpha=0.8))

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        logger.info(f"  ✓ PRF 条形图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 6. 阈值敏感性分析折线图
    # ------------------------------------------------------------------
    def plot_threshold_sensitivity(self, results: list,
                                   filename: str = "threshold_sensitivity.png"):
        """
        绘制不同决策阈值下准确率/精确率/召回率/F1 的变化折线图
        """
        import matplotlib.pyplot as plt
        import numpy as np

        valid = [r for r in results if "error" not in r and "adjusted_score" in r]
        if not valid:
            logger.warning("  ⚠ 无有效数据，跳过阈值敏感性分析图")
            return None

        thresholds = list(range(50, 91, 5))
        accs, precs, recalls, f1s = [], [], [], []

        for thr in thresholds:
            total = len(valid)
            correct = 0
            tp = fp = fn = tn = 0

            for r in valid:
                score = r["adjusted_score"]
                student_total = r.get("student_total", 100)
                actual_invited  = r["actual_invited"]
                actual_accepted = r["actual_accepted"]

                predict_accept = score >= thr

                # 正确判定逻辑（与 is_correct_prediction 一致）
                if predict_accept and actual_accepted:
                    correct += 1
                elif not predict_accept and not actual_invited:
                    correct += 1
                elif (student_total < self.student_reject_threshold
                      and actual_invited and not actual_accepted):
                    correct += 1

                # 混淆矩阵（仅受邀学生）
                if actual_invited:
                    if predict_accept and actual_accepted:
                        tp += 1
                    elif predict_accept and not actual_accepted:
                        fp += 1
                    elif not predict_accept and actual_accepted:
                        fn += 1
                    else:
                        tn += 1

            acc  = correct / total if total > 0 else 0
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

            accs.append(acc * 100)
            precs.append(prec * 100)
            recalls.append(rec * 100)
            f1s.append(f1 * 100)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(thresholds, accs,    "o-",  color="#4C72B0", linewidth=2, label="准确率 (Accuracy)",   markersize=5)
        ax.plot(thresholds, precs,   "s--", color="#55A868", linewidth=2, label="精确率 (Precision)",  markersize=5)
        ax.plot(thresholds, recalls, "^-.", color="#C44E52", linewidth=2, label="召回率 (Recall)",     markersize=5)
        ax.plot(thresholds, f1s,     "D:",  color="#8172B2", linewidth=2, label="F1 分数",             markersize=5)

        # 标注当前阈值
        ax.axvline(x=self.threshold, color="#2c3e50", linestyle="--", linewidth=1.5,
                   label=f"当前阈值 = {self.threshold}")

        ax.set_xlabel("决策阈值", fontsize=12)
        ax.set_ylabel("指标值 (%)", fontsize=12)
        ax.set_title("决策阈值敏感性分析", fontsize=13, fontweight="bold", pad=12)
        ax.set_xticks(thresholds)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=10, loc="lower left")
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        logger.info(f"  ✓ 阈值敏感性分析图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 7. 教师评分各维度雷达图（平均分）
    # ------------------------------------------------------------------
    def plot_teacher_score_radar(self, results: list,
                                 filename: str = "teacher_score_radar.png"):
        """
        绘制教师评分各维度平均分雷达图（正确预测 vs 错误预测）
        """
        import matplotlib.pyplot as plt
        import numpy as np

        valid = [r for r in results if "error" not in r and "teacher_scores" in r]
        if not valid:
            logger.warning("  ⚠ 无教师评分数据，跳过雷达图")
            return None

        dims = ["院校水平", "学业成绩", "科研论文", "项目竞赛", "拒绝风险"]
        max_scores = [30, 30, 10, 10, 20]

        correct_group   = [r for r in valid if r["is_correct"]]
        incorrect_group = [r for r in valid if not r["is_correct"]]

        def avg_scores(group):
            if not group:
                return [0] * len(dims)
            return [
                sum(r["teacher_scores"].get(d, 0) for r in group) / len(group)
                for d in dims
            ]

        correct_vals   = avg_scores(correct_group)
        incorrect_vals = avg_scores(incorrect_group)

        # 归一化到 0-1
        correct_norm   = [v / m for v, m in zip(correct_vals, max_scores)]
        incorrect_norm = [v / m for v, m in zip(incorrect_vals, max_scores)]

        # 雷达图设置
        N = len(dims)
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
        angles += angles[:1]

        correct_norm   += correct_norm[:1]
        incorrect_norm += incorrect_norm[:1]

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

        ax.plot(angles, correct_norm,   "o-", color="#2ecc71", linewidth=2,
                label=f"正确预测 (n={len(correct_group)})")
        ax.fill(angles, correct_norm,   color="#2ecc71", alpha=0.2)

        ax.plot(angles, incorrect_norm, "s--", color="#e74c3c", linewidth=2,
                label=f"错误预测 (n={len(incorrect_group)})")
        ax.fill(angles, incorrect_norm, color="#e74c3c", alpha=0.2)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(dims, fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=8)
        ax.set_title("教师评分各维度分布\n（正确 vs 错误预测）",
                     fontsize=12, fontweight="bold", pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        logger.info(f"  ✓ 教师评分雷达图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 8. 各维度分数箱线图（教师5维度 + 学生3维度）
    # ------------------------------------------------------------------
    def plot_dimension_boxplot(self, results: list,
                               filename: str = "dimension_boxplot.png"):
        """
        绘制教师评分5维度和学生评分3维度的箱线图
        区分正确预测（绿色）和错误预测（红色）
        """
        import matplotlib.pyplot as plt
        import numpy as np

        valid = [r for r in results if "error" not in r and "teacher_scores" in r and "scores" in r]
        if not valid:
            logger.warning("  ⚠ 无有效维度数据，跳过箱线图")
            return None

        correct_group   = [r for r in valid if r["is_correct"]]
        incorrect_group = [r for r in valid if not r["is_correct"]]

        teacher_dims = ["院校水平", "学业成绩", "科研论文", "项目竞赛", "拒绝风险"]
        student_dims = ["院校层级", "综合竞争力", "地理位置意愿", "综合意愿"]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # ---- 左图：教师评分5维度 ----
        ax = axes[0]
        positions_c = np.arange(1, len(teacher_dims) + 1) - 0.2
        positions_e = np.arange(1, len(teacher_dims) + 1) + 0.2

        data_c = [[r["teacher_scores"].get(d, 0) for r in correct_group]   for d in teacher_dims]
        data_e = [[r["teacher_scores"].get(d, 0) for r in incorrect_group] for d in teacher_dims]

        bp1 = ax.boxplot(data_c, positions=positions_c, widths=0.35,
                         patch_artist=True, notch=False,
                         boxprops=dict(facecolor="#a8e6cf", color="#27ae60"),
                         medianprops=dict(color="#27ae60", linewidth=2),
                         whiskerprops=dict(color="#27ae60"),
                         capprops=dict(color="#27ae60"),
                         flierprops=dict(marker="o", color="#27ae60", markersize=4))
        if data_e and any(data_e):
            bp2 = ax.boxplot(data_e, positions=positions_e, widths=0.35,
                             patch_artist=True, notch=False,
                             boxprops=dict(facecolor="#ffb3b3", color="#e74c3c"),
                             medianprops=dict(color="#e74c3c", linewidth=2),
                             whiskerprops=dict(color="#e74c3c"),
                             capprops=dict(color="#e74c3c"),
                             flierprops=dict(marker="o", color="#e74c3c", markersize=4))

        ax.set_xticks(np.arange(1, len(teacher_dims) + 1))
        ax.set_xticklabels(teacher_dims, fontsize=10)
        ax.set_ylabel("得分", fontsize=11)
        ax.set_ylim(-1, 22)
        ax.set_title("教师评分各维度分布（院校/学业满分30，科研/项目满分10，风险满分20）", fontsize=10, fontweight="bold")
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#a8e6cf", edgecolor="#27ae60", label=f"正确预测 (n={len(correct_group)})"),
            Patch(facecolor="#ffb3b3", edgecolor="#e74c3c", label=f"错误预测 (n={len(incorrect_group)})"),
        ]
        ax.legend(handles=legend_elements, fontsize=9, loc="lower right")

        # ---- 右图：学生评分3维度 ----
        ax2 = axes[1]
        max_scores_s = {"院校层级": 25, "综合竞争力": 25, "地理位置意愿": 15, "综合意愿": 35}
        positions_c2 = np.arange(1, len(student_dims) + 1) - 0.2
        positions_e2 = np.arange(1, len(student_dims) + 1) + 0.2

        data_c2 = [[r["scores"].get(d, 0) for r in correct_group]   for d in student_dims]
        data_e2 = [[r["scores"].get(d, 0) for r in incorrect_group] for d in student_dims]

        ax2.boxplot(data_c2, positions=positions_c2, widths=0.35,
                    patch_artist=True,
                    boxprops=dict(facecolor="#a8e6cf", color="#27ae60"),
                    medianprops=dict(color="#27ae60", linewidth=2),
                    whiskerprops=dict(color="#27ae60"),
                    capprops=dict(color="#27ae60"),
                    flierprops=dict(marker="o", color="#27ae60", markersize=4))
        if data_e2 and any(data_e2):
            ax2.boxplot(data_e2, positions=positions_e2, widths=0.35,
                        patch_artist=True,
                        boxprops=dict(facecolor="#ffb3b3", color="#e74c3c"),
                        medianprops=dict(color="#e74c3c", linewidth=2),
                        whiskerprops=dict(color="#e74c3c"),
                        capprops=dict(color="#e74c3c"),
                        flierprops=dict(marker="o", color="#e74c3c", markersize=4))

        # 标注满分线
        for i, d in enumerate(student_dims, 1):
            ax2.hlines(max_scores_s[d], i - 0.4, i + 0.4,
                       colors="#aaa", linestyles=":", linewidth=1.2)
            ax2.text(i + 0.42, max_scores_s[d], f"满分{max_scores_s[d]}",
                     va="center", fontsize=7.5, color="#888")

        ax2.set_xticks(np.arange(1, len(student_dims) + 1))
        ax2.set_xticklabels(student_dims, fontsize=10)
        ax2.set_ylabel("得分", fontsize=11)
        ax2.set_ylim(-1, 55)
        ax2.set_title("学生评分各维度分布", fontsize=12, fontweight="bold")
        ax2.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax2.set_axisbelow(True)
        ax2.legend(handles=legend_elements, fontsize=9, loc="lower right")

        plt.suptitle("各评分维度分布对比（正确预测 vs 错误预测）",
                     fontsize=13, fontweight="bold", y=1.01)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        logger.info(f"  ✓ 维度箱线图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 9. 总分散点图（正确=绿点，错误=红点，含阈值线和抖动）
    # ------------------------------------------------------------------
    def plot_score_scatter(self, results: list,
                           threshold: int = None,
                           filename: str = "score_scatter.png"):
        """
        绘制总分散点图：
        - 横轴：样本序号（按分数排序）
        - 纵轴：综合得分
        - 绿色实心圆：正确预测
        - 红色叉号：错误预测
        - 虚线：决策阈值
        - 标注各判定类型
        """
        import matplotlib.pyplot as plt
        import numpy as np

        if threshold is None:
            threshold = self.threshold
        valid = [r for r in results if "error" not in r and "adjusted_score" in r]
        if not valid:
            logger.warning("  ⚠ 无有效数据，跳过散点图")
            return None

        # 按分数排序
        sorted_results = sorted(valid, key=lambda r: r["adjusted_score"])

        scores   = [r["adjusted_score"] for r in sorted_results]
        is_correct = [r["is_correct"]   for r in sorted_results]
        reasons  = [r["reason_type"]    for r in sorted_results]
        actual_accepted = [r["actual_accepted"] for r in sorted_results]

        # 颜色和标记映射
        reason_color = {
            "成功招录": "#27ae60",
            "正确筛除": "#2ecc71",
            "预判拒绝": "#1abc9c",
            "误判接受": "#e74c3c",
            "错过人才": "#c0392b",
            "评估错误": "#95a5a6",
        }
        reason_marker = {
            "成功招录": "o",
            "正确筛除": "^",
            "预判拒绝": "s",
            "误判接受": "X",
            "错过人才": "D",
            "评估错误": "p",
        }

        fig, ax = plt.subplots(figsize=(12, 5))

        # 按判定类型分组绘制，方便图例
        plotted_reasons = set()
        for idx, (score, reason) in enumerate(zip(scores, reasons)):
            color  = reason_color.get(reason, "#95a5a6")
            marker = reason_marker.get(reason, "o")
            label  = reason if reason not in plotted_reasons else None
            # 正确预测：实心，错误预测：空心边框加大
            if reason in {"成功招录", "正确筛除", "预判拒绝"}:
                ax.scatter(idx, score, c=color, marker=marker, s=80,
                           zorder=3, label=label, edgecolors="white", linewidths=0.5)
            else:
                ax.scatter(idx, score, c=color, marker=marker, s=100,
                           zorder=3, label=label, edgecolors=color, linewidths=1.5,
                           facecolors="none" if reason == "错过人才" else color)
            plotted_reasons.add(reason)

        # 阈值线
        ax.axhline(y=threshold, color="#2c3e50", linestyle="--", linewidth=1.8,
                   label=f"决策阈值 θ={threshold}", zorder=2)

        # 阈值区域着色
        ax.axhspan(threshold, 100, alpha=0.04, color="#27ae60")
        ax.axhspan(0, threshold, alpha=0.04, color="#e74c3c")
        ax.text(len(scores) * 0.98, threshold + 1.5, "预测接受区域",
                ha="right", fontsize=9, color="#27ae60", alpha=0.8)
        ax.text(len(scores) * 0.98, threshold - 3.5, "预测拒绝区域",
                ha="right", fontsize=9, color="#e74c3c", alpha=0.8)

        ax.set_xlabel("样本序号（按综合得分升序排列）", fontsize=11)
        ax.set_ylabel("综合得分", fontsize=11)
        ax.set_title("综合得分散点图（正确预测 vs 错误预测）", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlim(-1, len(scores))
        ax.set_ylim(0, 105)
        ax.legend(fontsize=9, loc="upper left", ncol=2,
                  framealpha=0.9, edgecolor="#ddd")
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        logger.info(f"  ✓ 总分散点图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 10. 教师分 vs 学生分 二维散点图（正确=绿，错误=红）
    # ------------------------------------------------------------------
    def plot_teacher_vs_student_scatter(self, results: list,
                                        filename: str = "teacher_vs_student_scatter.png"):
        """
        绘制教师评分 vs 学生评分的二维散点图
        - 绿色圆点：正确预测
        - 红色叉号：错误预测
        - 标注决策边界区域
        """
        import matplotlib.pyplot as plt
        import numpy as np

        valid = [r for r in results
                 if "error" not in r
                 and "teacher_score" in r
                 and "student_total" in r]
        if not valid:
            logger.warning("  ⚠ 无有效数据，跳过教师vs学生散点图")
            return None

        correct_group   = [r for r in valid if r["is_correct"]]
        incorrect_group = [r for r in valid if not r["is_correct"]]

        fig, ax = plt.subplots(figsize=(7, 6))

        # 正确预测：绿色圆点
        if correct_group:
            ax.scatter(
                [r["teacher_score"] for r in correct_group],
                [r["student_total"] for r in correct_group],
                c="#2ecc71", marker="o", s=90, alpha=0.85,
                edgecolors="white", linewidths=0.8,
                label=f"正确预测 (n={len(correct_group)})", zorder=3
            )
            # 标注判定类型
            for r in correct_group:
                short = {"成功招录": "✓招", "正确筛除": "✓筛", "预判拒绝": "✓拒"}.get(r["reason_type"], "✓")
                ax.annotate(short,
                            (r["teacher_score"], r["student_total"]),
                            textcoords="offset points", xytext=(4, 3),
                            fontsize=7, color="#27ae60", alpha=0.7)

        # 错误预测：红色叉号
        if incorrect_group:
            ax.scatter(
                [r["teacher_score"] for r in incorrect_group],
                [r["student_total"] for r in incorrect_group],
                c="#e74c3c", marker="X", s=110, alpha=0.85,
                edgecolors="white", linewidths=0.8,
                label=f"错误预测 (n={len(incorrect_group)})", zorder=3
            )
            for r in incorrect_group:
                short = {"误判接受": "✗误", "错过人才": "✗漏"}.get(r["reason_type"], "✗")
                ax.annotate(short,
                            (r["teacher_score"], r["student_total"]),
                            textcoords="offset points", xytext=(4, 3),
                            fontsize=7, color="#c0392b", alpha=0.7)

        # 参考线：教师分70分线（70%×100）和学生分40分线（低于40触发惩罚）
        ax.axvline(x=70, color="#4C72B0", linestyle=":", linewidth=1.5,
                   alpha=0.6, label="教师分参考线 (70)")
        ax.axhline(y=40, color="#8172B2", linestyle=":", linewidth=1.5,
                   alpha=0.6, label="学生分惩罚阈值 (40)")
        ax.axhline(y=self.student_reject_threshold, color="#C44E52", linestyle="--",
                   linewidth=1.5, alpha=0.6,
                   label=f"学生拒绝阈值 ({self.student_reject_threshold})")

        ax.set_xlabel("教师评估总分（满分100）", fontsize=11)
        ax.set_ylabel("学生评估小计（满分100）", fontsize=11)
        ax.set_title("教师评分 vs 学生评分分布\n（正确预测 vs 错误预测）",
                     fontsize=12, fontweight="bold", pad=12)
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=9, loc="upper left", framealpha=0.9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        logger.info(f"  ✓ 教师vs学生散点图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 11. 学生三维度得分堆叠条形图（按总分排序，正确/错误着色）
    # ------------------------------------------------------------------
    def plot_student_dimension_stacked(self, results: list,
                                       filename: str = "student_dimension_stacked.png"):
        """
        绘制每个样本的学生三维度得分堆叠条形图
        - 按综合得分升序排列
        - 正确预测样本：绿色系
        - 错误预测样本：红色系
        - 标注决策阈值对应的学生分参考线
        """
        import matplotlib.pyplot as plt
        import numpy as np

        valid = [r for r in results
                 if "error" not in r and "scores" in r and "adjusted_score" in r]
        if not valid:
            logger.warning("  ⚠ 无有效数据，跳过学生维度堆叠图")
            return None

        # 按综合得分排序
        sorted_r = sorted(valid, key=lambda r: r["adjusted_score"])
        n = len(sorted_r)

        dims = ["院校层级", "综合竞争力", "地理位置意愿", "综合意愿"]
        # 正确：绿色系四色；错误：红色系四色
        colors_correct   = ["#a8e6cf", "#56c596", "#2ecc71", "#27ae60"]
        colors_incorrect = ["#ffb3b3", "#ff6b6b", "#ff4444", "#e74c3c"]

        fig, ax = plt.subplots(figsize=(max(10, n * 0.55), 5))

        bottoms = np.zeros(n)
        for di, dim in enumerate(dims):
            vals = [r["scores"].get(dim, 0) for r in sorted_r]
            bar_colors = [
                colors_correct[di] if r["is_correct"] else colors_incorrect[di]
                for r in sorted_r
            ]
            ax.bar(range(n), vals, bottom=bottoms,
                   color=bar_colors, edgecolor="white", linewidth=0.4,
                   label=dim if di == 0 else f"_{dim}")
            bottoms += np.array(vals)

        # 在顶部标注综合得分
        for i, r in enumerate(sorted_r):
            ax.text(i, bottoms[i] + 0.5, str(r["adjusted_score"]),
                    ha="center", va="bottom", fontsize=7, color="#333")

        # 图例：维度 + 正确/错误
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=colors_correct[0],   label="院校层级（正确）"),
            Patch(facecolor=colors_correct[1],   label="综合竞争力（正确）"),
            Patch(facecolor=colors_correct[2],   label="地理位置意愿（正确）"),
            Patch(facecolor=colors_correct[3],   label="综合意愿（正确）"),
            Patch(facecolor=colors_incorrect[0], label="院校层级（错误）"),
            Patch(facecolor=colors_incorrect[1], label="综合竞争力（错误）"),
            Patch(facecolor=colors_incorrect[2], label="地理位置意愿（错误）"),
            Patch(facecolor=colors_incorrect[3], label="综合意愿（错误）"),
        ]
        ax.legend(handles=legend_elements, fontsize=8, loc="upper left",
                  ncol=2, framealpha=0.9)

        ax.set_xlabel("样本序号（按综合得分升序）", fontsize=11)
        ax.set_ylabel("学生评估各维度得分", fontsize=11)
        ax.set_title("学生评估四维度得分分布（正确预测 vs 错误预测）",
                     fontsize=12, fontweight="bold", pad=12)
        ax.set_xticks(range(n))
        ax.set_xticklabels([str(i + 1) for i in range(n)], fontsize=8)
        ax.set_ylim(0, 115)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        logger.info(f"  ✓ 学生维度堆叠图已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 12. 综合得分 vs 各细分维度 散点矩阵（4×2子图）
    # ------------------------------------------------------------------
    def plot_score_vs_dimensions(self, results: list,
                                 filename: str = "score_vs_dimensions.png"):
        """
        绘制综合得分 vs 各细分维度的散点图矩阵（4行×2列，共8个子图）
        - 教师5维度 + 学生3维度
        - 绿色圆点：正确预测，红色叉号：错误预测
        - 每个子图标注相关系数
        """
        import matplotlib.pyplot as plt
        import numpy as np

        valid = [r for r in results
                 if "error" not in r
                 and "adjusted_score" in r
                 and "teacher_scores" in r
                 and "scores" in r]
        if not valid:
            logger.warning("  ⚠ 无有效数据，跳过维度散点矩阵")
            return None

        teacher_dims = ["院校水平", "学业成绩", "科研论文", "项目竞赛", "拒绝风险"]
        student_dims = ["院校层级", "综合竞争力", "地理位置意愿", "综合意愿"]
        all_dims = [(d, "teacher") for d in teacher_dims] + [(d, "student") for d in student_dims]

        n_dims = len(all_dims)
        ncols = 2
        nrows = (n_dims + 1) // ncols  # 4行

        fig, axes = plt.subplots(nrows, ncols, figsize=(12, nrows * 3.2))
        axes = axes.flatten()

        correct_group   = [r for r in valid if r["is_correct"]]
        incorrect_group = [r for r in valid if not r["is_correct"]]

        for idx, (dim, dtype) in enumerate(all_dims):
            ax = axes[idx]

            def get_dim_score(r, d, dt):
                if dt == "teacher":
                    return r["teacher_scores"].get(d, 0)
                else:
                    return r["scores"].get(d, 0)

            # 正确预测
            if correct_group:
                xc = [get_dim_score(r, dim, dtype) for r in correct_group]
                yc = [r["adjusted_score"] for r in correct_group]
                ax.scatter(xc, yc, c="#2ecc71", marker="o", s=55, alpha=0.8,
                           edgecolors="white", linewidths=0.5, label="正确", zorder=3)

            # 错误预测
            if incorrect_group:
                xe = [get_dim_score(r, dim, dtype) for r in incorrect_group]
                ye = [r["adjusted_score"] for r in incorrect_group]
                ax.scatter(xe, ye, c="#e74c3c", marker="X", s=65, alpha=0.8,
                           edgecolors="white", linewidths=0.5, label="错误", zorder=3)

            # 计算相关系数
            all_x = [get_dim_score(r, dim, dtype) for r in valid]
            all_y = [r["adjusted_score"] for r in valid]
            if len(set(all_x)) > 1:
                corr = np.corrcoef(all_x, all_y)[0, 1]
                ax.text(0.97, 0.05, f"r = {corr:.2f}",
                        transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=9, color="#555",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#f5f5f5", alpha=0.8))

            # 阈值线
            ax.axhline(y=self.threshold, color="#2c3e50", linestyle="--",
                       linewidth=1.2, alpha=0.6)

            max_x = 25 if dtype == "student" and dim in ["院校层级", "综合竞争力"] else \
                    15 if dtype == "student" and dim == "地理位置意愿" else \
                    35 if dtype == "student" and dim == "综合意愿" else 20
            ax.set_xlim(-0.5, max_x + 0.5)
            ax.set_ylim(0, 105)
            ax.set_xlabel(f"{dim}（{'满分' + str(max_x) + '分'}）", fontsize=9)
            ax.set_ylabel("综合得分", fontsize=9)
            ax.set_title(f"综合得分 vs {dim}", fontsize=10, fontweight="bold")
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.set_axisbelow(True)
            if idx == 0:
                ax.legend(fontsize=8, loc="upper left")

        # 隐藏多余子图
        for idx in range(n_dims, len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle("综合得分与各评分维度的相关性分析",
                     fontsize=13, fontweight="bold", y=1.01)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        logger.info(f"  ✓ 维度相关性散点矩阵已保存: {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # 统一入口：生成所有图片
    # ------------------------------------------------------------------
    def generate_all(self, eval_result: dict, mode: str = "combined") -> list:
        """
        生成所有实验分析图片
        
        Args:
            eval_result: evaluate() 返回的结果字典
            mode: "combined" 或 "invited"，用于文件名前缀
        
        Returns:
            生成的图片路径列表
        """
        try:
            matplotlib.use("Agg")  # 非交互式后端，避免 GUI 依赖
        except Exception:
            pass  # 后端已设置或不支持切换，忽略

        logger.info(f"\n{'='*60}")
        logger.info(f"【生成实验分析图片】输出目录: {self.output_dir}")
        logger.info(f"{'='*60}")

        metrics = eval_result.get("metrics", {})
        results = eval_result.get("results", [])
        ts      = f"_{self.timestamp}" if self.timestamp else ""
        prefix  = f"{mode}{ts}_"
        saved_paths = []

        # 1. 混淆矩阵
        cm = metrics.get("invited_confusion_matrix", {})
        if any(cm.values()):
            path = self.plot_confusion_matrix(
                cm,
                title=f"混淆矩阵（{mode}模式，仅受邀学生）",
                filename=f"{prefix}confusion_matrix.png"
            )
            if path:
                saved_paths.append(path)

        # 2. PRF 条形图
        path = self.plot_prf_bar(
            metrics,
            title=f"精确率 / 召回率 / F1（{mode}模式）",
            filename=f"{prefix}precision_recall_bar.png"
        )
        if path:
            saved_paths.append(path)

        # 3. 判定类型分布饼图
        reason_breakdown = metrics.get("reason_breakdown", {})
        if reason_breakdown:
            path = self.plot_reason_breakdown(
                reason_breakdown,
                title=f"预测判定类型分布（{mode}模式）",
                filename=f"{prefix}reason_breakdown.png"
            )
            if path:
                saved_paths.append(path)

        # 4. 分数分布直方图（需要 results 列表）
        if results:
            path = self.plot_score_distribution(
                results,
                filename=f"{prefix}score_distribution.png"
            )
            if path:
                saved_paths.append(path)

            # 5. 阈值敏感性分析
            path = self.plot_threshold_sensitivity(
                results,
                filename=f"{prefix}threshold_sensitivity.png"
            )
            if path:
                saved_paths.append(path)

            # 6. 教师评分雷达图
            path = self.plot_teacher_score_radar(
                results,
                filename=f"{prefix}teacher_score_radar.png"
            )
            if path:
                saved_paths.append(path)

            # 7. 各维度分数箱线图（教师5维度 + 学生3维度）
            path = self.plot_dimension_boxplot(
                results,
                filename=f"{prefix}dimension_boxplot.png"
            )
            if path:
                saved_paths.append(path)

            # 8. 总分散点图（正确=绿点，错误=红点）
            path = self.plot_score_scatter(
                results,
                filename=f"{prefix}score_scatter.png"
            )
            if path:
                saved_paths.append(path)

            # 9. 教师分 vs 学生分 二维散点图
            path = self.plot_teacher_vs_student_scatter(
                results,
                filename=f"{prefix}teacher_vs_student_scatter.png"
            )
            if path:
                saved_paths.append(path)

            # 10. 学生三维度堆叠条形图
            path = self.plot_student_dimension_stacked(
                results,
                filename=f"{prefix}student_dimension_stacked.png"
            )
            if path:
                saved_paths.append(path)

            # 11. 综合得分 vs 各细分维度散点矩阵
            path = self.plot_score_vs_dimensions(
                results,
                filename=f"{prefix}score_vs_dimensions.png"
            )
            if path:
                saved_paths.append(path)

        logger.info(f"\n✓ 共生成 {len(saved_paths)} 张图片，保存至: {self.output_dir}")
        logger.info("  图片列表（可直接用于 LaTeX \\includegraphics）:")
        for p in saved_paths:
            logger.info(f"    {p}")

        return saved_paths

    # ------------------------------------------------------------------
    # 两种模式对比图（需要同时传入两组结果）
    # ------------------------------------------------------------------
    def generate_comparison(self, combined_result: dict, invited_result: dict) -> str:
        """
        生成两种评估模式的指标对比图。

        Args:
            combined_result: EvaluationRunner.run_combined() 的返回值
            invited_result:  EvaluationRunner.run_invited() 的返回值

        Returns:
            图片保存路径
        """
        combined_metrics = combined_result.get("metrics", {})
        invited_metrics  = invited_result.get("metrics", {})
        return self.plot_metrics_comparison(
            combined_metrics,
            invited_metrics,
            filename="metrics_comparison_both.png"
        )


def _print_comparison_table(combined_metrics: Dict, invited_metrics: Dict):
    """打印两种评估模式的对比表格"""
    logger.info(f"\n{'#'*60}\n【两种评估模式对比总结】\n{'#'*60}")
    rows = [
        ("测试样本数", "total_samples",       "{}",    "{}"),
        ("正确预测数", "correct_predictions",  "{}",    "{}"),
        ("准确率",    "accuracy",             "{:.2%}", "{:.2%}"),
        ("精确率",    "precision",            "{:.2%}", "{:.2%}"),
        ("召回率",    "recall",               "{:.2%}", "{:.2%}"),
        ("F1分数",    "f1_score",             "{:.2%}", "{:.2%}"),
    ]
    logger.info(f"\n┌{'─'*58}┐")
    logger.info(f"│ {'指标':<20} │ {'Combined(8:2)':<15} │ {'Invited(50%)':<15} │")
    logger.info(f"├{'─'*58}┤")
    for label, key, fmt_c, fmt_i in rows:
        cv = combined_metrics.get(key, 0)
        iv = invited_metrics.get(key, 0)
        logger.info(f"│ {label:<18} │ {fmt_c.format(cv):<15} │ {fmt_i.format(iv):<15} │")
    logger.info(f"└{'─'*58}┘")


def main():
    """
    主入口。

    修改下方 Config 实例的属性来调整运行参数，无需改动其他代码。

    RUN_MODE 可选值：
      "combined" — 仅运行 8:2 全量分割评估
      "invited"  — 仅运行受邀学生 50%/50% 评估
      "both"     — 串行运行两种模式并打印对比表格
    """
    # ── 在此修改配置 ──────────────────────────────────────────
    cfg = Config()
    cfg.RUN_MODE = "both"          # 运行模式: "combined" / "invited" / "both"
    cfg.MODEL    = "qwen3:8b"      # 大模型名称（需先 `ollama pull` 拉取）
    cfg.TOP_K    = 3               # RAG 每次检索的相似案例数
    cfg.SEED     = 42              # 随机种子（保证数据划分可复现）
    # cfg.DATA_PATH = "/path/to/data.json"  # 自定义数据路径（默认 ../data/data.json）
    # ─────────────────────────────────────────────────────────

    logger.info("\n【综合评估系统】")
    logger.info(f"  运行模式: {cfg.RUN_MODE}")
    logger.info(f"  判定规则: 学生分<{cfg.STUDENT_PENALTY_THRESHOLD}→总分×0.8 | "
                f"分≥{cfg.THRESHOLD}预测接受 | "
                f"学生分<{cfg.STUDENT_REJECT_THRESHOLD}且被拒→预判拒绝")

    runner  = EvaluationRunner(cfg)
    results: Dict[str, Dict] = {}

    if cfg.RUN_MODE in ("combined", "both"):
        results["combined"] = runner.run_combined()

    if cfg.RUN_MODE in ("invited", "both"):
        results["invited"] = runner.run_invited()

    if cfg.RUN_MODE == "both" and "combined" in results and "invited" in results:
        _print_comparison_table(
            results["combined"].get("metrics", {}),
            results["invited"].get("metrics", {}),
        )
        # 生成两种模式对比图
        visualizer = ResultVisualizer(cfg=cfg)
        visualizer.generate_comparison(results["combined"], results["invited"])
        logger.info("\n全部评估完成!")

    return results


if __name__ == "__main__":
    main()
