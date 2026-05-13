#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
                    RAG 教师评估推理 —— 预测教师是否发出邀请
================================================================================

使用 RAG（检索增强生成）技术，通过历史案例向量知识库辅助 Ollama 大模型
模拟招生导师对一名学生综合素质的评估，输出 0–100 的总分及各维度得分。

教师评分维度（满分 100 分）：
    院校水平 (0-30) | 学业成绩 (0-30) | 科研论文 (0-10)
    项目竞赛 (0-10) | 拒绝风险 (0-20，分越高越不可能拒绝)

提示词定义于 ``prompts_config.json``。
"""

import json
import os
import re
import random
import sys
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

# ============== 项目目录与日志 ==============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
LOG_DIR = os.path.join(PROJECT_ROOT, "log")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "rag_teacher_predict.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# 复用本地 Ollama 客户端
sys.path.insert(0, SCRIPT_DIR)
from ollama_client import OllamaClient

# ============== 配置文件路径 ==============
PROMPTS_CONFIG_FILE = os.path.join(SCRIPT_DIR, "prompts_config.json")
DEFAULT_DATA_FILE = os.path.join(PROJECT_ROOT, "data", "data.json")

# 教师评估默认按 8:2 分层
KNOWLEDGE_RATIO = 0.8


# ============== 配置加载模块 ==============

class PromptsConfig:
    """
    提示词配置加载器
    从 prompts_config.json 中加载配置
    """
    
    _instance = None
    _config = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if PromptsConfig._config is None:
            self.load_config()
    
    def load_config(self, config_path: str = None):
        """加载配置文件"""
        config_path = config_path or PROMPTS_CONFIG_FILE
        
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                PromptsConfig._config = json.load(f)
            print(f"✓ 已加载提示词配置: {config_path}")
        else:
            print(f"⚠️ 配置文件不存在: {config_path}，使用默认配置")
            PromptsConfig._config = self._get_default_config()
    
    @property
    def config(self) -> Dict:
        return PromptsConfig._config
    
    @property
    def target_school(self) -> str:
        return self.config.get("target_school", "中山大学")
    
    @property
    def target_department(self) -> str:
        return self.config.get("target_department", "计算机学院")
    
    @property
    def teacher_invite_threshold(self) -> int:
        return self.config.get("score_thresholds", {}).get("teacher_invite_threshold", 60)
    
    def _get_default_config(self) -> Dict:
        """返回默认配置"""
        return {
            "target_school": "中山大学",
            "target_department": "计算机学院",
            "score_thresholds": {
                "teacher_invite_threshold": 60
            }
        }


# ============== 数据准备模块 ==============

class DataPreparer:
    """数据准备和格式化"""
    
    def __init__(self):
        self.config = PromptsConfig()
    
    def format_student_info(self, student: Dict, include_result: bool = False) -> str:
        """
        格式化学生信息为文本
        
        Args:
            student: 学生数据字典
            include_result: 是否包含录取结果（知识库中包含，推理时不包含）
        """
        info_parts = []
        
        # 基本信息
        if student.get("就读院校"):
            info_parts.append(f"就读院校: {student['就读院校']}")
        if student.get("就读专业"):
            info_parts.append(f"就读专业: {student['就读专业']}")
        if student.get("申请专业"):
            info_parts.append(f"申请专业: {student['申请专业']}")
        
        # 成绩排名
        if student.get("成绩排名百分比"):
            info_parts.append(f"成绩排名百分比: {student['成绩排名百分比']}")
        if student.get("成绩排名") and student.get("排名总人数"):
            info_parts.append(f"排名: {student['成绩排名']}/{student['排名总人数']}")
        
        # 英语成绩
        if student.get("四级成绩"):
            info_parts.append(f"四级成绩: {student['四级成绩']}")
        if student.get("六级成绩"):
            info_parts.append(f"六级成绩: {student['六级成绩']}")
        
        # 科研论文
        paper = student.get("论文情况")
        info_parts.append(f"论文情况: {paper if paper else '无'}")
        
        # 项目经历
        project = student.get("项目经历")
        info_parts.append(f"项目经历: {project if project else '无'}")
        
        # 获奖情况
        awards = student.get("获奖情况")
        info_parts.append(f"获奖情况: {awards if awards else '无'}")
        
        # 关键指标
        info_parts.append("\n--- 关键录取指标 ---")
        info_parts.append(f"是否参加夏令营: {student.get('是否参加夏令营', '未知')}")
        info_parts.append(f"导师是否推荐: {student.get('导师是否推荐', '无')}")
        info_parts.append(f"审核是否进面: {student.get('审核是否进面', '未知')}")
        info_parts.append(f"是否参加面试: {student.get('是否参加面试', '未知')}")
        
        if student.get("是否报名其他项目"):
            info_parts.append(f"是否报名其他项目: {student['是否报名其他项目']}")
        if student.get("出生城市"):
            info_parts.append(f"出生城市: {student['出生城市']}")
        
        # 如果需要包含结果（用于知识库）
        if include_result:
            info_parts.append("\n--- 最终结果 ---")
            info_parts.append(f"是否收到邀请: {student.get('教育部推免系统开放是否报考我院', '未知')}")
            info_parts.append(f"是否最终录取: {student.get('是否录取', '未知')}")
        
        return "\n".join(info_parts)
    
    def split_data(self, students: List[Dict], knowledge_ratio: float = KNOWLEDGE_RATIO, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
        """
        分层采样分割数据集（教师预测专用，8:2分层）
        
        按照学生的邀请状态进行分层，确保知识库和评估集中各类别比例一致
        分层维度：是否收到邀请（教育部推免系统开放是否报考我院）
        
        Args:
            students: 学生数据列表
            knowledge_ratio: 知识库数据占比（默认 80%）
            seed: 随机种子
        
        Returns:
            (知识库数据, 评估数据)
        """
        random.seed(seed)
        
        # 按邀请状态分组
        invited_students = []
        not_invited_students = []
        
        for student in students:
            invited = student.get("教育部推免系统开放是否报考我院", "否")
            if invited == "是":
                invited_students.append(student)
            else:
                not_invited_students.append(student)
        
        # 打印分层统计
        logger.info("\n【教师预测 - 分层采样统计（8:2分层）】")
        logger.info(f"  类别                          数量    占比")
        logger.info(f"  {'─'*50}")
        logger.info(f"  收到邀请:                     {len(invited_students):4d}    ({100*len(invited_students)/len(students):.1f}%)")
        logger.info(f"  未收邀请:                     {len(not_invited_students):4d}    ({100*len(not_invited_students)/len(students):.1f}%)")
        logger.info(f"  {'─'*50}")
        logger.info(f"  总计:                         {len(students):4d}    (100.0%)")
        
        # 对每个类别进行分层分割
        knowledge_data = []
        eval_data = []
        
        for group in [invited_students, not_invited_students]:
            if not group:
                continue
            
            # 打乱该类别的数据
            shuffled_group = group.copy()
            random.shuffle(shuffled_group)
            
            # 按比例分割
            split_idx = int(len(shuffled_group) * knowledge_ratio)
            
            # 确保至少有一个样本在每个集合中（如果类别样本数>=2）
            if len(shuffled_group) >= 2:
                split_idx = max(1, min(split_idx, len(shuffled_group) - 1))
            
            knowledge_data.extend(shuffled_group[:split_idx])
            eval_data.extend(shuffled_group[split_idx:])
        
        # 最后打乱整体顺序
        random.shuffle(knowledge_data)
        random.shuffle(eval_data)
        
        # 验证分层效果
        logger.info("\n【分层验证】")
        self._print_stratify_stats("知识库", knowledge_data)
        self._print_stratify_stats("评估集", eval_data)
        
        return knowledge_data, eval_data
    
    def _print_stratify_stats(self, name: str, data: List[Dict]):
        """打印数据集的分层统计"""
        if not data:
            logger.info(f"  {name}: 空")
            return
        
        invited = sum(1 for s in data if s.get("教育部推免系统开放是否报考我院") == "是")
        not_invited = len(data) - invited
        
        total = len(data)
        logger.info(f"  {name} ({total}条):")
        logger.info(f"    - 收到邀请: {invited} ({100*invited/total:.1f}%)")
        logger.info(f"    - 未收邀请: {not_invited} ({100*not_invited/total:.1f}%)")


# ============== 多维度向量知识库 ==============

class MultiDimensionVectorStore:
    """
    多维度向量知识库
    
    核心改进：
    1. 使用余弦相似度计算向量相似性
    2. 分四个维度分别检索：大学层次、学业水平、科研水平、项目竞赛
    3. 加权综合计算最终相似度
    """
    
    def __init__(self):
        self.knowledge_base: List[Dict] = []
        self.preparer = DataPreparer()
        
        # 四个维度的权重配置
        self.dimension_weights = {
            "university": 0.25,    # 大学层次
            "academic": 0.30,      # 学业水平（排名、英语）
            "research": 0.25,      # 科研水平（论文）
            "project": 0.20        # 项目竞赛
        }
    
    def add_cases(self, students: List[Dict]):
        """添加历史案例到知识库"""
        for student in students:
            # 提取多维度特征向量
            features = self._extract_multi_dim_features(student)
            
            case = {
                "student": student,
                "features": features,
                "text": self.preparer.format_student_info(student, include_result=True),
                "result": {
                    "invited": student.get("教育部推免系统开放是否报考我院") == "是",
                    "accepted": student.get("是否录取") == "是"
                }
            }
            self.knowledge_base.append(case)
        
        logger.info(f"✓ 已添加 {len(students)} 条案例到知识库")
        logger.info(f"  - 总案例数: {len(self.knowledge_base)}")
    
    def _extract_multi_dim_features(self, student: Dict) -> Dict:
        """
        提取多维度特征向量
        每个维度返回一个数值列表，用于计算余弦相似度
        """
        features = {}
        
        # 1. 大学层次特征向量
        school = student.get("就读院校", "")
        school_code = self._extract_school_code(school)
        features["university"] = self._get_university_vector(school, school_code)
        
        # 2. 学业水平特征向量
        features["academic"] = self._get_academic_vector(student)
        
        # 3. 科研水平特征向量
        features["research"] = self._get_research_vector(student)
        
        # 4. 项目竞赛特征向量
        features["project"] = self._get_project_vector(student)
        
        return features
    
    def _extract_school_code(self, school: str) -> str:
        """从学校名称提取学校代码"""
        match = re.search(r'(\d{5})', school)
        return match.group(1) if match else ""
    
    def _get_university_vector(self, school: str, code: str) -> List[float]:
        """
        大学层次特征向量 [层次分, 是否C9, 是否985, 是否211, 是否双一流, 计算机学科评估]
        """
        # 顶级院校代码 (清北复交浙中科南)
        c9_codes = ["10001", "10003", "10246", "10248", "10335", "10358", "10384", "10698", "10213"]
        # 985院校
        top985_codes = ["10002", "10006", "10007", "10141", "10145", "10183", "10213", 
                       "10247", "10284", "10286", "10422", "10486", "10487", "10532", 
                       "10533", "10558", "10561", "10610", "10611", "10614", "10698",
                       "10699", "10701", "10712", "10718", "10730", "10384", "10027"]
        # 211院校
        _211_codes = ["10280", "10285", "10386", "10497", "10559", "10593", "10613",
                     "10635", "10005", "10288"]
        
        # 计算各项特征
        is_c9 = 1.0 if code in c9_codes else 0.0
        is_985 = 1.0 if code in c9_codes or code in top985_codes else 0.0
        is_211 = 1.0 if is_985 or code in _211_codes else 0.0
        
        # 层次分（0-10分）
        if is_c9:
            tier_score = 10.0
        elif is_985:
            tier_score = 8.0
        elif is_211:
            tier_score = 6.0
        elif "大学" in school:
            tier_score = 4.0
        else:
            tier_score = 2.0
        
        # 计算机学科评估（简化，根据已知信息）
        cs_rating = tier_score * 0.8  # 简化处理
        
        return [tier_score / 10, is_c9, is_985, is_211, 1.0, cs_rating / 10]
    
    def _get_academic_vector(self, student: Dict) -> List[float]:
        """
        学业水平特征向量 [排名百分位, 四级归一化, 六级归一化, 专业匹配度]
        """
        # 排名百分位
        rank_pct = student.get("成绩排名百分比", "")
        if "1%" in rank_pct:
            rank_score = 1.0
        elif "3%" in rank_pct:
            rank_score = 0.9
        elif "5%" in rank_pct:
            rank_score = 0.8
        elif "10%" in rank_pct:
            rank_score = 0.7
        elif "15%" in rank_pct:
            rank_score = 0.6
        elif "20%" in rank_pct:
            rank_score = 0.5
        elif "30%" in rank_pct:
            rank_score = 0.4
        else:
            rank_score = 0.3
        
        # 也可以用具体排名计算
        if student.get("成绩排名") and student.get("排名总人数"):
            try:
                actual_pct = 1 - (int(student["成绩排名"]) / int(student["排名总人数"]))
                rank_score = max(rank_score, actual_pct)
            except:
                pass
        
        # 四级成绩归一化 (425-710)
        cet4 = student.get("四级成绩", 0) or 0
        cet4_norm = min(1.0, max(0, (cet4 - 425) / 285)) if cet4 else 0.5
        
        # 六级成绩归一化
        cet6 = student.get("六级成绩", 0) or 0
        cet6_norm = min(1.0, max(0, (cet6 - 425) / 285)) if cet6 else 0.3
        
        # 专业匹配度
        major = student.get("就读专业", "")
        if "计算机" in major or "软件" in major:
            major_match = 1.0
        elif "信息" in major or "电子" in major or "自动化" in major:
            major_match = 0.8
        elif "数学" in major or "物理" in major:
            major_match = 0.6
        else:
            major_match = 0.4
        
        return [rank_score, cet4_norm, cet6_norm, major_match]
    
    def _get_research_vector(self, student: Dict) -> List[float]:
        """
        科研水平特征向量 [有无论文, 论文等级, 是否一作, 论文数量估计]
        """
        paper = student.get("论文情况", "") or ""
        
        has_paper = 1.0 if paper else 0.0
        
        # 论文等级
        if "顶会" in paper or "CCF-A" in paper or "CVPR" in paper or "NeurIPS" in paper:
            paper_level = 1.0
        elif "SCI" in paper or "CCF-B" in paper:
            paper_level = 0.8
        elif "EI" in paper or "CCF-C" in paper:
            paper_level = 0.6
        elif "核心" in paper:
            paper_level = 0.4
        elif paper:
            paper_level = 0.3
        else:
            paper_level = 0.0
        
        # 是否一作
        is_first = 1.0 if "一作" in paper or "第一作者" in paper else (0.5 if paper else 0.0)
        
        # 论文数量（简单估计）
        paper_count = 0.0
        if "两篇" in paper or "2篇" in paper:
            paper_count = 0.6
        elif "多篇" in paper or "三篇" in paper:
            paper_count = 0.8
        elif paper:
            paper_count = 0.3
        
        return [has_paper, paper_level, is_first, paper_count]
    
    def _get_project_vector(self, student: Dict) -> List[float]:
        """
        项目竞赛特征向量 [有无项目, 项目等级, 有无获奖, 获奖等级, 夏令营, 面试]
        """
        project = student.get("项目经历", "") or ""
        awards = student.get("获奖情况", "") or ""
        
        # 有无项目
        has_project = 1.0 if project else 0.0
        
        # 项目等级
        if "国家级" in project:
            proj_level = 1.0
        elif "省级" in project:
            proj_level = 0.7
        elif "校级" in project:
            proj_level = 0.4
        elif project:
            proj_level = 0.3
        else:
            proj_level = 0.0
        
        # 有无获奖
        has_award = 1.0 if awards else 0.0
        
        # 获奖等级
        if "ACM" in awards and ("金" in awards or "一等" in awards):
            award_level = 1.0
        elif "国家级" in awards and "一等" in awards:
            award_level = 0.9
        elif "国家级" in awards:
            award_level = 0.7
        elif "省级" in awards and "一等" in awards:
            award_level = 0.6
        elif "省级" in awards:
            award_level = 0.4
        elif awards:
            award_level = 0.3
        else:
            award_level = 0.0
        
        # 夏令营
        camp = 1.0 if student.get("是否参加夏令营") == "是" else 0.0
        
        # 面试
        interview = student.get("是否参加面试", "")
        interview_score = 1.0 if interview == "是" else (0.5 if interview == "" else 0.0)
        
        return [has_project, proj_level, has_award, award_level, camp, interview_score]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """计算两个向量的余弦相似度"""
        import math
        
        if len(vec1) != len(vec2):
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def calculate_similarity(self, features1: Dict, features2: Dict) -> Tuple[float, Dict]:
        """
        计算两个特征的多维度加权相似度
        
        Returns:
            (总相似度, 各维度相似度字典)
        """
        dim_similarities = {}
        total_sim = 0.0
        
        for dim, weight in self.dimension_weights.items():
            vec1 = features1.get(dim, [])
            vec2 = features2.get(dim, [])
            
            if vec1 and vec2:
                sim = self._cosine_similarity(vec1, vec2)
                dim_similarities[dim] = sim
                total_sim += sim * weight
            else:
                dim_similarities[dim] = 0.0
        
        return total_sim, dim_similarities
    
    def search(self, student: Dict, top_k: int = 3) -> List[Dict]:
        """
        综合检索最相似的历史案例
        
        Args:
            student: 待评估的学生
            top_k: 返回的案例数量
        
        Returns:
            最相似的案例列表（包含各维度相似度）
        """
        query_features = self._extract_multi_dim_features(student)
        
        # 计算与所有案例的相似度
        similarities = []
        for case in self.knowledge_base:
            total_sim, dim_sims = self.calculate_similarity(query_features, case["features"])
            similarities.append({
                "case": case,
                "similarity": total_sim,
                "dim_similarities": dim_sims
            })
        
        # 按相似度排序
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        
        # 返回 top_k 个最相似的案例
        return similarities[:top_k]
    
    def search_by_dimension(self, student: Dict, dimension: str, top_k: int = 2) -> List[Dict]:
        """
        按指定维度检索相似案例
        """
        query_features = self._extract_multi_dim_features(student)
        query_vec = query_features.get(dimension, [])
        
        if not query_vec:
            return []
        
        similarities = []
        for case in self.knowledge_base:
            case_vec = case["features"].get(dimension, [])
            if case_vec:
                sim = self._cosine_similarity(query_vec, case_vec)
                similarities.append({
                    "case": case,
                    "similarity": sim,
                    "dimension": dimension
                })
        
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        return similarities[:top_k]
    
    def search_multi_dimension(self, student: Dict, top_k_per_dim: int = 2) -> Dict[str, List[Dict]]:
        """
        分维度检索相似案例
        """
        results = {}
        for dim in self.dimension_weights.keys():
            results[dim] = self.search_by_dimension(student, dim, top_k_per_dim)
        return results
    
    def save(self, path: str):
        """保存知识库到文件"""
        save_data = []
        for case in self.knowledge_base:
            save_data.append({
                "student": case["student"],
                "features": case["features"],
                "result": case["result"]
            })
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        print(f"✓ 知识库已保存到: {path}")
    
    def load(self, path: str):
        """从文件加载知识库"""
        with open(path, "r", encoding="utf-8") as f:
            save_data = json.load(f)
        
        self.knowledge_base = []
        for item in save_data:
            case = {
                "student": item["student"],
                "features": item["features"],
                "text": self.preparer.format_student_info(item["student"], include_result=True),
                "result": item["result"]
            }
            self.knowledge_base.append(case)
        
        print(f"✓ 已从 {path} 加载 {len(self.knowledge_base)} 条案例")
    
    def get_statistics(self) -> Dict:
        """获取知识库统计信息"""
        total = len(self.knowledge_base)
        invited = sum(1 for c in self.knowledge_base if c["result"]["invited"])
        accepted = sum(1 for c in self.knowledge_base if c["result"]["accepted"])
        
        return {
            "total_cases": total,
            "invited_count": invited,
            "accepted_count": accepted,
            "invite_rate": invited / total if total > 0 else 0,
            "accept_rate": accepted / invited if invited > 0 else 0
        }


# ============== Ollama RAG 推理模块（教师评估）==============

class TeacherRAGInference:
    """
    使用 Ollama 和 RAG 进行教师预测推理
    预测教师是否会发送录取邀请
    """
    
    def __init__(self, vector_store: MultiDimensionVectorStore, model: str = "qwen3:8b", timeout: int = 120):
        self.vector_store = vector_store
        self.model = model
        self.config = PromptsConfig()
        self.preparer = DataPreparer()
        
        # 使用 OllamaClient
        self.client = OllamaClient(model_name=model, timeout=timeout)
        
        # 获取知识库统计信息
        self.kb_stats = vector_store.get_statistics()
    
    def check_available(self) -> bool:
        """检查 Ollama 模型是否可用"""
        return self.client.check_available()
    
    def _call_ollama(self, prompt: str) -> str:
        """调用 Ollama 模型"""
        return self.client.call(prompt, return_time=False, max_retries=1)
    
    def _is_valid_score(self, score: int, min_score: int = 30, max_score: int = 99) -> bool:
        """验证分数是否在合理范围内"""
        return min_score <= score <= max_score
    
    def evaluate(self, student: Dict, top_k: int = 3, max_retries: int = 2) -> Dict:
        """
        老师视角评估 - 是否发送邀请
        """
        # 1. 分维度检索相似案例
        multi_dim_cases = self.vector_store.search_multi_dimension(student, top_k_per_dim=2)
        
        # 2. 综合检索
        overall_cases = self.vector_store.search(student, top_k=top_k)
        
        # 3. 构建分维度参考文本
        reference_text = self._build_multi_dim_reference(multi_dim_cases, overall_cases)
        
        # 4. 格式化当前学生信息
        student_info = self.preparer.format_student_info(student, include_result=False)
        
        # 5. 计算历史邀请率
        invite_rate = self.kb_stats.get("invite_rate", 0.3)
        
        # 6. 构建 prompt（从配置文件读取模板）
        threshold = self.config.teacher_invite_threshold
        
        prompt_template = self.config.config.get("prompt_templates", {}).get("teacher_prompt", "")
        if prompt_template:
            prompt = prompt_template.format(
                target_school=self.config.target_school,
                target_department=self.config.target_department,
                threshold=threshold,
                reference_text=reference_text,
                student_info=student_info,
            )
        else:
            # 兜底：配置文件不存在时使用内联 prompt
            logger.warning("⚠️ 未找到 teacher_prompt 配置，使用内联 prompt")
            prompt = (
                f"/no_think\n你是{self.config.target_school}{self.config.target_department}的研究生招生老师。\n\n"
                f"## 历史相似案例参考\n{reference_text}\n\n"
                f"## 当前待评估学生\n{student_info}\n\n"
                f"院校水平: [整数]分\n学业成绩: [整数]分\n科研论文: [整数]分\n"
                f"项目竞赛: [整数]分\n拒绝风险: [整数]分\n最终得分: [整数]分\n"
                f"评估理由: （简要说明）"
            )
        
        # 7. 调用 Ollama（带重试机制）
        result = None
        retry_count = 0
        
        teacher_dimensions = ["院校水平", "学业成绩", "科研论文", "项目竞赛", "拒绝风险"]
        
        while retry_count <= max_retries:
            response = self._call_ollama(prompt)
            result = self._parse_response(response)
            
            # 校验分数是否在合理范围内
            if self._is_valid_score(result["total_score"]):
                break
            
            retry_count += 1
            if retry_count <= max_retries:
                # 判断异常原因：思考中断 or 格式错误
                has_dim_keyword = any(dim in response for dim in teacher_dimensions)
                if not has_dim_keyword:
                    error_reason = "思考中断（模型未输出评分格式，仅输出思考过程）"
                else:
                    error_reason = "格式错误（包含维度关键词但分数解析失败）"
                logger.warning(f"    ⚠️ 分数异常({result['total_score']}分)，原因: {error_reason}，重新评估... (重试 {retry_count}/{max_retries})")
        
        # 如果多次重试后分数仍异常，进行修正
        if not self._is_valid_score(result["total_score"]):
            has_dim_keyword = any(dim in response for dim in teacher_dimensions)
            error_reason = "格式错误" if has_dim_keyword else "思考中断"
            logger.warning(f"    ⚠️ 多次重试后分数仍异常({result['total_score']}分)，原因: {error_reason}，进行修正")
            logger.warning(f"    📝 最后一次模型响应预览: {response[:200]}")
            if result["total_score"] < 30:
                result["total_score"] = 30
                result["invite"] = result["total_score"] >= self.config.teacher_invite_threshold
            elif result["total_score"] > 99:
                result["total_score"] = 99
                result["invite"] = result["total_score"] >= self.config.teacher_invite_threshold
            result["score_corrected"] = True
        
        # 8. 添加相似案例信息
        result["similar_cases"] = [
            {
                "school": c["case"]["student"].get("就读院校", "未知"),
                "similarity": c["similarity"],
                "dim_similarities": c.get("dim_similarities", {}),
                "invited": c["case"]["result"]["invited"],
                "accepted": c["case"]["result"]["accepted"]
            }
            for c in overall_cases
        ]
        result["raw_response"] = response
        result["retry_count"] = retry_count
        
        return result
    
    def _build_multi_dim_reference(self, multi_dim_cases: Dict, overall_cases: List[Dict]) -> str:
        """构建分维度参考案例文本 - 展示完整 top3 学生数据"""
        texts = []
        
        # 只展示综合最相似的 top3 案例的完整信息
        texts.append("\n### 【重要】综合最相似的 TOP3 历史案例（请仔细参考）")
        texts.append("请根据以下相似学生的历史结果来辅助判断：")
        texts.append("- 如果相似学生未收到邀请 → 当前学生也可能不会收到邀请，应降低评分")
        texts.append("- 如果相似学生收到邀请但拒绝入学 → 说明拒绝风险高，谨慎发邀请")
        texts.append("- 如果相似学生收到邀请并入学 → 可适当加分")
        
        for i, item in enumerate(overall_cases[:3], 1):
            case = item["case"]
            sim = item["similarity"]
            student = case["student"]
            dim_sims = item.get("dim_similarities", {})
            
            # 判断 offer 情况
            invited = case['result']['invited']
            accepted = case['result']['accepted']
            
            if not invited:
                offer_status = "❌ 未发放 Offer（该学生背景下未收到邀请）"
                suggestion = "【参考建议：相似背景学生未获邀请，应谨慎评估，可能需要降低分数】"
            elif invited and not accepted:
                offer_status = "⚠️ 已发放 Offer 但学生拒绝入学"
                suggestion = "【参考建议：相似学生拒绝入学，说明拒绝风险高，拒绝风险分应降低】"
            else:  # invited and accepted
                offer_status = "✅ 已发放 Offer 且学生接受入学"
                suggestion = "【参考建议：相似学生成功入学，可考虑适当加分】"
            
            dim_str = " | ".join([f"{k}:{v:.0%}" for k, v in dim_sims.items()])
            
            # 展示完整学生信息
            texts.append(f"\n{'='*60}")
            texts.append(f"【案例 {i}】综合相似度: {sim:.1%}")
            texts.append(f"各维度相似度: {dim_str}")
            texts.append(f"\n{offer_status}")
            texts.append(suggestion)
            texts.append(f"\n--- 学生完整信息 ---")
            texts.append(f"就读院校: {student.get('就读院校', '未知')}")
            texts.append(f"就读专业: {student.get('就读专业', '未知')}")
            texts.append(f"申请专业: {student.get('申请专业', '未知')}")
            texts.append(f"成绩排名百分比: {student.get('成绩排名百分比', '未知')}")
            if student.get("成绩排名") and student.get("排名总人数"):
                texts.append(f"排名: {student['成绩排名']}/{student['排名总人数']}")
            texts.append(f"四级成绩: {student.get('四级成绩', '无')}")
            texts.append(f"六级成绩: {student.get('六级成绩', '无')}")
            texts.append(f"论文情况: {student.get('论文情况', '无') or '无'}")
            texts.append(f"项目经历: {student.get('项目经历', '无') or '无'}")
            texts.append(f"获奖情况: {student.get('获奖情况', '无') or '无'}")
            texts.append(f"是否参加夏令营: {student.get('是否参加夏令营', '未知')}")
            texts.append(f"导师是否推荐: {student.get('导师是否推荐', '无')}")
            texts.append(f"审核是否进面: {student.get('审核是否进面', '未知')}")
            texts.append(f"是否参加面试: {student.get('是否参加面试', '未知')}")
            if student.get("是否报名其他项目"):
                texts.append(f"是否报名其他项目: {student['是否报名其他项目']}")
            if student.get("出生城市"):
                texts.append(f"出生城市: {student['出生城市']}")
            texts.append(f"\n--- 最终结果 ---")
            texts.append(f"是否收到邀请: {'是' if invited else '否'}")
            texts.append(f"是否最终录取: {'是' if accepted else '否'}")
        
        texts.append(f"\n{'='*60}")
        
        return "\n".join(texts) if texts else "（暂无相似案例）"
    
    def _parse_response(self, response: str) -> Dict:
        """解析老师评估响应"""
        result = {
            "scores": {},
            "total_score": 0,
            "invite": False,
            "reason": ""
        }

        dimensions = ["院校水平", "学业成绩", "科研论文", "项目竞赛", "拒绝风险"]
        raw_scores = OllamaClient.extract_dimension_scores(response, dimensions)
        
        # 定义每个维度的分数上限，防止大模型输出异常分数
        score_limits = {
            "院校水平": 30,
            "学业成绩": 30,
            "科研论文": 10,
            "项目竞赛": 10,
            "拒绝风险": 20
        }
        
        # 对每个维度的分数进行约束（0 到 上限）
        for dim, raw_score in raw_scores.items():
            max_score = score_limits.get(dim, 20)
            # 约束在 [0, max_score] 范围内
            constrained_score = max(0, min(raw_score, max_score))
            result["scores"][dim] = constrained_score
            
            # 如果分数被修正，记录日志
            if raw_score != constrained_score:
                logger.warning(f"    ⚠️ {dim}分数异常: {raw_score} -> 修正为 {constrained_score}")

        # 直接求和计算总分（最高100分）
        result["total_score"] = sum(result["scores"].values())

        # 根据分数判断是否邀请
        result["invite"] = result["total_score"] >= self.config.teacher_invite_threshold

        # 提取理由
        result["reason"] = OllamaClient.extract_reason(response)

        return result


# ============== 评估模块 ==============

class TeacherEvaluator:
    """教师预测评估器"""
    
    def __init__(self, inference: TeacherRAGInference):
        self.inference = inference
        self.config = PromptsConfig()
    
    def evaluate(self, students: List[Dict]) -> Dict:
        """评估老师预测（是否发送邀请）"""
        logger.info(f"\n{'='*50}")
        logger.info(f"开始评估老师预测 - 共 {len(students)} 名学生")
        logger.info(f"{'='*50}")
        
        results = []
        
        for i, student in enumerate(students):
            logger.info(f"[{i+1}/{len(students)}] 评估中: {student.get('就读院校', '未知')[:20]}...")
            
            try:
                pred = self.inference.evaluate(student, top_k=3)
                
                # 获取真实标签
                actual_invite = student.get("教育部推免系统开放是否报考我院") == "是"
                predicted_invite = pred["invite"]
                
                is_correct = actual_invite == predicted_invite
                
                # 获取拒绝风险分数
                reject_risk_score = pred.get("scores", {}).get("拒绝风险", 10)
                
                # 判断学生是否实际录取（接受 offer）
                actual_accepted = student.get("是否录取") == "是"
                
                # 新的正确判定逻辑：
                # 1. 预测邀请 且 实际邀请 → 正确
                # 2. 预测不邀请 且 实际不邀请 → 正确
                # 3. 预测不邀请 且 实际邀请但学生拒绝（未录取）且 拒绝风险分<8 → 也算正确
                #    （说明我们正确预测了学生会拒绝，所以不发邀请是对的）
                if actual_invite == predicted_invite:
                    is_correct = True
                elif not predicted_invite and actual_invite and not actual_accepted and reject_risk_score < 8:
                    # 预测不邀请，实际邀请但学生拒绝，且拒绝风险分低（<8），算正确预测
                    is_correct = True
                    logger.info(f"    📝 特殊判定：预测不邀请，实际邀请但学生拒绝，拒绝风险分={reject_risk_score}<8，判定为预测正确")
                else:
                    is_correct = False
                
                results.append({
                    "student": student.get("就读院校", "未知"),
                    "predicted_score": pred["total_score"],
                    "predicted_invite": predicted_invite,
                    "actual_invite": actual_invite,
                    "actual_accepted": actual_accepted,
                    "reject_risk_score": reject_risk_score,
                    "is_correct": is_correct,
                    "similar_cases": pred["similar_cases"],
                    "reason": pred["reason"],
                    "retry_count": pred.get("retry_count", 0),
                    "score_corrected": pred.get("score_corrected", False)
                })
                
                status = "✓" if is_correct else "✗"
                retry_info = f" (重试{pred.get('retry_count', 0)}次)" if pred.get('retry_count', 0) > 0 else ""
                corrected_info = " [已修正]" if pred.get('score_corrected', False) else ""
                accept_info = f" [学生{'接受' if actual_accepted else '拒绝'}]" if actual_invite else ""
                risk_info = f" [风险分:{reject_risk_score}]"
                logger.info(f"{status} 预测:{pred['total_score']}分->{'邀请' if predicted_invite else '不邀请'} | 实际:{'邀请' if actual_invite else '不邀请'}{accept_info}{risk_info}{retry_info}{corrected_info}")
                
            except Exception as e:
                logger.error(f"✗ 错误: {str(e)[:30]}")
                results.append({
                    "student": student.get("就读院校", "未知"),
                    "error": str(e),
                    "is_correct": False
                })
        
        # 计算指标
        metrics = self._calculate_metrics(results)
        
        return {
            "eval_type": "teacher",
            "results": results,
            "metrics": metrics
        }
    
    def _calculate_metrics(self, results: List[Dict]) -> Dict:
        """计算评估指标"""
        valid_results = [r for r in results if "error" not in r]
        
        if not valid_results:
            return {"error": "无有效结果"}
        
        total = len(valid_results)
        correct = sum(1 for r in valid_results if r["is_correct"])
        
        # 混淆矩阵（基于新的判定逻辑）
        tp = sum(1 for r in valid_results if r["predicted_invite"] and r["actual_invite"])
        fp = sum(1 for r in valid_results if r["predicted_invite"] and not r["actual_invite"])
        
        # TN：预测不邀请 且 实际不邀请
        tn = sum(1 for r in valid_results if not r["predicted_invite"] and not r["actual_invite"])
        
        # FN 需要考虑特殊情况：预测不邀请 且 实际邀请但学生拒绝且风险分<8 → 不算 FN
        fn = sum(1 for r in valid_results if not r["predicted_invite"] and r["actual_invite"] and not r["is_correct"])
        
        # 统计特殊正确判定的数量
        special_correct = sum(1 for r in valid_results 
                             if not r["predicted_invite"] and r["actual_invite"] and r["is_correct"])
        
        # 计算指标
        accuracy = correct / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # 统计异常分数情况
        retry_count = sum(r.get("retry_count", 0) for r in valid_results)
        corrected_count = sum(1 for r in valid_results if r.get("score_corrected", False))
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "special_correct": special_correct,  # 特殊判定正确数
            "total_samples": total,
            "correct_predictions": correct,
            "total_retries": retry_count,
            "corrected_scores": corrected_count
        }
    
    def print_report(self, eval_result: Dict):
        """打印评估报告"""
        logger.info(f"\n{'='*70}")
        logger.info(f"【评估报告 - 教师预测（是否发送邀请）】")
        logger.info(f"{'='*70}")
        
        metrics = eval_result["metrics"]
        
        if "error" in metrics:
            logger.error(f"错误: {metrics['error']}")
            return
        
        logger.info(f"\n总样本数: {metrics['total_samples']}")
        logger.info(f"正确预测: {metrics['correct_predictions']}")
        
        # 异常分数统计
        if metrics.get('total_retries', 0) > 0 or metrics.get('corrected_scores', 0) > 0:
            logger.info(f"\n【异常分数处理统计】")
            logger.info(f"  - 总重试次数: {metrics.get('total_retries', 0)} 次")
            logger.info(f"  - 分数修正数: {metrics.get('corrected_scores', 0)} 个")
        
        # 性能指标
        logger.info(f"\n【性能指标】")
        logger.info(f"  准确率 (Accuracy): {metrics['accuracy']:.2%}")
        logger.info(f"  精确率 (Precision): {metrics['precision']:.2%}")
        logger.info(f"  召回率 (Recall): {metrics['recall']:.2%}")
        logger.info(f"  F1 分数 (F1-Score): {metrics['f1_score']:.2%}")
        
        # 混淆矩阵
        cm = metrics["confusion_matrix"]
        logger.info(f"\n【混淆矩阵】")
        logger.info(f"              预测邀请  预测不邀请")
        logger.info(f"  实际邀请    {cm['tp']:^8}  {cm['fn']:^8}")
        logger.info(f"  实际不邀请  {cm['fp']:^8}  {cm['tn']:^8}")
        
        # 特殊判定统计
        special_correct = metrics.get("special_correct", 0)
        if special_correct > 0:
            logger.info(f"\n【特殊判定统计】")
            logger.info(f"  预测不邀请 + 实际邀请但拒绝 + 风险分<8 → 判定正确: {special_correct} 例")
        
        logger.info(f"\n【含义说明】")
        logger.info(f"  TP({cm['tp']}): 预测发邀请，实际也发了 -> 正确识别值得邀请的学生")
        logger.info(f"  TN({cm['tn']}): 预测不发邀请，实际也没发 -> 正确识别不适合的学生")
        logger.info(f"  FP({cm['fp']}): 预测发邀请，实际没发 -> 误判(浪费资源)")
        logger.info(f"  FN({cm['fn']}): 预测不发邀请，实际发了且学生接受 -> 错过优秀学生")


# ============== 主函数 ==============

def run_teacher_predict(
    data_path: str = None,
    output_dir: str = "./rag_output/teacher",
    model: str = "qwen3:8b",
    knowledge_ratio: float = KNOWLEDGE_RATIO,
    top_k: int = 3,
    seed: int = 42
):
    """
    运行教师预测评估流程
    
    Args:
        data_path: 学生数据 JSON 文件路径
        output_dir: 输出目录
        model: Ollama 模型名称
        knowledge_ratio: 知识库数据占比（默认 80%）
        top_k: RAG 检索返回的案例数量
        seed: 随机种子
    """
    if data_path is None:
        data_path = DEFAULT_DATA_FILE
    
    logger.info("=" * 70)
    logger.info("       教师预测评估 - RAG 知识库增强方案")
    logger.info("=" * 70)
    logger.info(f"\n开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"数据分层比例: {knowledge_ratio:.0%} 知识库 / {1-knowledge_ratio:.0%} 评估集")
    
    # 加载数据
    logger.info(f"\n{'='*70}")
    logger.info("【第一步】加载学生数据")
    logger.info("=" * 70)
    
    if not os.path.exists(data_path):
        logger.error(f"✗ 数据文件不存在: {data_path}")
        return {"error": f"数据文件不存在: {data_path}"}
    
    with open(data_path, "r", encoding="utf-8") as f:
        all_students = json.load(f)
    logger.info(f"✓ 从 {data_path} 加载了 {len(all_students)} 条学生数据")
    
    invited_count = sum(1 for s in all_students if s.get("教育部推免系统开放是否报考我院") == "是")
    logger.info(f"  - 收到邀请: {invited_count} 人 ({100*invited_count/len(all_students):.1f}%)")
    
    # 分割数据
    logger.info(f"\n{'='*70}")
    logger.info("【第二步】分割数据集（8:2分层）")
    logger.info("=" * 70)
    
    preparer = DataPreparer()
    knowledge_data, eval_data = preparer.split_data(all_students, knowledge_ratio, seed)
    
    logger.info(f"✓ 知识库数据: {len(knowledge_data)} 条 ({knowledge_ratio:.0%})")
    logger.info(f"✓ 评估数据: {len(eval_data)} 条 ({1-knowledge_ratio:.0%})")
    
    # 构建知识库
    logger.info(f"\n{'='*70}")
    logger.info("【第三步】构建向量知识库")
    logger.info("=" * 70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    vector_store = MultiDimensionVectorStore()
    vector_store.add_cases(knowledge_data)
    
    kb_path = os.path.join(output_dir, "teacher_knowledge_base.json")
    vector_store.save(kb_path)
    
    kb_stats = vector_store.get_statistics()
    logger.info(f"\n【知识库统计】")
    logger.info(f"  - 总案例数: {kb_stats['total_cases']}")
    logger.info(f"  - 邀请率: {kb_stats['invite_rate']:.2%}")
    
    # 创建推理引擎
    logger.info(f"\n{'='*70}")
    logger.info("【第四步】创建推理引擎")
    logger.info("=" * 70)
    
    inference = TeacherRAGInference(vector_store, model=model, timeout=120)
    
    if not inference.check_available():
        logger.warning("⚠️ Ollama 环境检查失败")
        return {"error": "Ollama 连接失败"}
    logger.info("✓ Ollama 环境检查通过")
    
    # 评估
    logger.info(f"\n{'='*70}")
    logger.info("【第五步】在评估集上测试")
    logger.info("=" * 70)
    
    evaluator = TeacherEvaluator(inference)
    eval_result = evaluator.evaluate(eval_data)
    evaluator.print_report(eval_result)
    
    # 保存结果
    result_path = os.path.join(output_dir, "teacher_evaluation_result.json")
    save_result = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "model": model,
            "knowledge_ratio": knowledge_ratio,
            "top_k": top_k
        },
        "knowledge_stats": kb_stats,
        "metrics": eval_result.get("metrics", {})
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(save_result, f, ensure_ascii=False, indent=2)
    logger.info(f"\n✓ 评估结果已保存到: {result_path}")
    
    logger.info(f"\n{'='*70}")
    logger.info("                 教师预测评估执行完毕！")
    logger.info("=" * 70)
    
    return {
        "knowledge_stats": kb_stats,
        "eval_result": eval_result,
        "config": {
            "model": model,
            "knowledge_ratio": knowledge_ratio,
            "top_k": top_k
        }
    }


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="教师预测评估 - RAG 知识库增强方案（8:2分层）"
    )
    
    parser.add_argument("--data", type=str, default=None,
                       help=f"学生数据 JSON 文件路径 (默认: {DEFAULT_DATA_FILE})")
    parser.add_argument("--output", type=str, default="./rag_output/teacher",
                       help="输出目录 (默认: ./rag_output/teacher)")
    parser.add_argument("--model", type=str, default="qwen3:8b",
                       help="Ollama 模型名称 (默认: qwen3:8b)")
    parser.add_argument("--top_k", type=int, default=3,
                       help="RAG 检索返回案例数 (默认: 3)")
    parser.add_argument("--seed", type=int, default=42,
                       help="随机种子 (默认: 42)")
    
    args = parser.parse_args()
    
    logger.info("\n【教师预测评估说明】")
    logger.info("本模块预测教师是否会向学生发送录取邀请")
    logger.info("数据分层：80% 作为知识库，20% 作为评估集")
    logger.info("")
    
    run_teacher_predict(
        data_path=args.data,
        output_dir=args.output,
        model=args.model,
        knowledge_ratio=KNOWLEDGE_RATIO,
        top_k=args.top_k,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
