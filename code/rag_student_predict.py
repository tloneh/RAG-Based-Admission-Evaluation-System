#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
                    RAG 学生评估推理 —— 预测学生是否接受 Offer
================================================================================

使用 RAG（检索增强生成）技术，通过历史案例向量知识库辅助 Ollama 大模型
预测一名学生在收到录取邀请后是否会选择接受。

学生评分体系（满分 100 分，全部由大模型综合评估）：
    1. 院校层级       (0-25 分) — 本科院校相对目标院校的层级
    2. 综合竞争力     (0-25 分) — 学业 / 科研 / 竞赛能力（竞争力越强越可能拒绝）
    3. 地理位置意愿   (0-15 分) — 地域偏好
    4. 综合意愿       (0-35 分) — 综合接受意愿（不含地域）

最终总分 = 教师评估 × 70% + 学生评估 × 30%

提示词定义于 ``prompts_config.json``（与教师评估共用）。
"""

import json
import os
import re
import random
import sys
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime

# ============== 项目目录与日志 ==============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
LOG_DIR = os.path.join(PROJECT_ROOT, "log")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "rag_student_predict.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)
THRESHOLD = 60

sys.path.insert(0, SCRIPT_DIR)
# 复用本地 Ollama 客户端
from ollama_client import OllamaClient
from rag_teacher_predict import TeacherRAGInference, MultiDimensionVectorStore as TeacherVectorStore

# ============== 配置文件路径 ==============
PROMPTS_CONFIG_FILE = os.path.join(SCRIPT_DIR, "prompts_config.json")
DEFAULT_DATA_FILE = os.path.join(PROJECT_ROOT, "data", "data.json")
SCHOOL_LEVEL_MAPPING_FILE = os.path.join(PROJECT_ROOT, "data", "school_level_mapping.json")

# 学生预测使用 5:5 分层
KNOWLEDGE_RATIO = 0.5

# 权重配置
TEACHER_WEIGHT = 0.7  # 教师评估权重 70%
STUDENT_WEIGHT = 0.3  # 学生评估权重 30%


# ============== 配置加载模块 ==============

class PromptsConfig:
    """提示词配置加载器"""
    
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
    def student_accept_threshold(self) -> int:
        # 统一使用全局变量 THRESHOLD
        return THRESHOLD
    
    def _get_default_config(self) -> Dict:
        return {
            "target_school": "中山大学",
            "target_department": "计算机学院"
        }


# ============== 数据准备模块 ==============

class DataPreparer:
    """数据准备和格式化"""
    
    def __init__(self):
        self.config = PromptsConfig()
    
    def format_student_info(self, student: Dict, include_result: bool = False) -> str:
        """格式化学生信息为文本"""
        info_parts = []
        
        if student.get("就读院校"):
            info_parts.append(f"就读院校: {student['就读院校']}")
        if student.get("就读专业"):
            info_parts.append(f"就读专业: {student['就读专业']}")
        if student.get("申请专业"):
            info_parts.append(f"申请专业: {student['申请专业']}")
        if student.get("成绩排名百分比"):
            info_parts.append(f"成绩排名百分比: {student['成绩排名百分比']}")
        if student.get("成绩排名") and student.get("排名总人数"):
            info_parts.append(f"排名: {student['成绩排名']}/{student['排名总人数']}")
        if student.get("四级成绩"):
            info_parts.append(f"四级成绩: {student['四级成绩']}")
        if student.get("六级成绩"):
            info_parts.append(f"六级成绩: {student['六级成绩']}")
        
        paper = student.get("论文情况")
        info_parts.append(f"论文情况: {paper if paper else '无'}")
        project = student.get("项目经历")
        info_parts.append(f"项目经历: {project if project else '无'}")
        awards = student.get("获奖情况")
        info_parts.append(f"获奖情况: {awards if awards else '无'}")
        
        info_parts.append("\n--- 关键录取指标 ---")
        info_parts.append(f"是否参加夏令营: {student.get('是否参加夏令营', '未知')}")
        info_parts.append(f"导师是否推荐: {student.get('导师是否推荐', '无')}")
        info_parts.append(f"审核是否进面: {student.get('审核是否进面', '未知')}")
        info_parts.append(f"是否参加面试: {student.get('是否参加面试', '未知')}")
        
        if student.get("是否报名其他项目"):
            info_parts.append(f"是否报名其他项目: {student['是否报名其他项目']}")
        if student.get("出生城市"):
            info_parts.append(f"出生城市: {student['出生城市']}")
        
        if include_result:
            info_parts.append("\n--- 最终结果 ---")
            info_parts.append(f"是否收到邀请: {student.get('教育部推免系统开放是否报考我院', '未知')}")
            info_parts.append(f"是否最终录取: {student.get('是否录取', '未知')}")
        
        return "\n".join(info_parts)
    
    def split_data(self, students: List[Dict], knowledge_ratio: float = KNOWLEDGE_RATIO, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
        """
        分层采样分割数据集（学生预测专用，5:5分层）
        
        只对收到邀请的学生进行分层，按录取状态分层
        """
        random.seed(seed)
        
        # 只筛选收到邀请的学生
        invited_students = [s for s in students if s.get("教育部推免系统开放是否报考我院") == "是"]
        
        # 按录取状态分组
        accepted_students = [s for s in invited_students if s.get("是否录取") == "是"]
        rejected_students = [s for s in invited_students if s.get("是否录取") != "是"]
        
        logger.info("\n【学生预测 - 分层采样统计（5:5分层）】")
        logger.info(f"  只对收到邀请的学生进行预测")
        logger.info(f"  {'─'*50}")
        logger.info(f"  收到邀请总数:                 {len(invited_students):4d}")
        logger.info(f"    - 接受offer(录取):         {len(accepted_students):4d}    ({100*len(accepted_students)/len(invited_students) if invited_students else 0:.1f}%)")
        logger.info(f"    - 拒绝offer(未录取):       {len(rejected_students):4d}    ({100*len(rejected_students)/len(invited_students) if invited_students else 0:.1f}%)")
        
        # 分层分割
        knowledge_data = []
        eval_data = []
        
        for group in [accepted_students, rejected_students]:
            if not group:
                continue
            
            shuffled_group = group.copy()
            random.shuffle(shuffled_group)
            
            split_idx = int(len(shuffled_group) * knowledge_ratio)
            if len(shuffled_group) >= 2:
                split_idx = max(1, min(split_idx, len(shuffled_group) - 1))
            
            knowledge_data.extend(shuffled_group[:split_idx])
            eval_data.extend(shuffled_group[split_idx:])
        
        random.shuffle(knowledge_data)
        random.shuffle(eval_data)
        
        logger.info("\n【分层验证】")
        self._print_stratify_stats("知识库", knowledge_data)
        self._print_stratify_stats("评估集", eval_data)
        
        return knowledge_data, eval_data
    
    def _print_stratify_stats(self, name: str, data: List[Dict]):
        if not data:
            logger.info(f"  {name}: 空")
            return
        
        accepted = sum(1 for s in data if s.get("是否录取") == "是")
        rejected = len(data) - accepted
        total = len(data)
        logger.info(f"  {name} ({total}条):")
        logger.info(f"    - 接受offer: {accepted} ({100*accepted/total:.1f}%)")
        logger.info(f"    - 拒绝offer: {rejected} ({100*rejected/total:.1f}%)")


# ============== 向量知识库 ==============

class StudentVectorStore:
    """学生预测专用向量知识库"""
    
    def __init__(self):
        self.knowledge_base: List[Dict] = []
        self.preparer = DataPreparer()
        self.dimension_weights = {
            "university": 0.25,
            "academic": 0.30,
            "research": 0.25,
            "project": 0.20
        }
    
    def add_cases(self, students: List[Dict]):
        for student in students:
            features = self._extract_features(student)
            case = {
                "student": student,
                "features": features,
                "text": self.preparer.format_student_info(student, include_result=True),
                "result": {
                    "invited": True,  # 只存储收到邀请的学生
                    "accepted": student.get("是否录取") == "是"
                }
            }
            self.knowledge_base.append(case)
        
        logger.info(f"✓ 已添加 {len(students)} 条案例到知识库")
    
    def _extract_features(self, student: Dict) -> Dict:
        return {
            "university": self._get_university_vector(student),
            "academic": self._get_academic_vector(student),
            "research": self._get_research_vector(student),
            "project": self._get_project_vector(student)
        }
    
    def _get_university_vector(self, student: Dict) -> List[float]:
        school = student.get("就读院校", "")
        code = re.search(r'(\d{5})', school)
        code = code.group(1) if code else ""
        
        c9_codes = ["10001", "10003", "10246", "10248", "10335", "10358", "10384", "10698", "10213"]
        top985_codes = ["10002", "10006", "10007", "10141", "10145", "10183", "10213", 
                       "10247", "10284", "10286", "10422", "10486", "10487", "10532", 
                       "10533", "10558", "10561", "10610", "10611", "10614", "10698",
                       "10699", "10701", "10712", "10718", "10730", "10384", "10027"]
        _211_codes = ["10280", "10285", "10386", "10497", "10559", "10593", "10613", "10635", "10005", "10288"]
        
        is_c9 = 1.0 if code in c9_codes else 0.0
        is_985 = 1.0 if code in c9_codes or code in top985_codes else 0.0
        is_211 = 1.0 if is_985 or code in _211_codes else 0.0
        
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
        
        return [tier_score / 10, is_c9, is_985, is_211, 1.0, tier_score * 0.08]
    
    def _get_academic_vector(self, student: Dict) -> List[float]:
        rank_pct = student.get("成绩排名百分比", "")
        rank_map = {"1%": 1.0, "3%": 0.9, "5%": 0.8, "10%": 0.7, "15%": 0.6, "20%": 0.5, "30%": 0.4}
        rank_score = 0.3
        for key, val in rank_map.items():
            if key in rank_pct:
                rank_score = val
                break
        
        cet4 = student.get("四级成绩", 0) or 0
        cet4_norm = min(1.0, max(0, (cet4 - 425) / 285)) if cet4 else 0.5
        cet6 = student.get("六级成绩", 0) or 0
        cet6_norm = min(1.0, max(0, (cet6 - 425) / 285)) if cet6 else 0.3
        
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
        paper = student.get("论文情况", "") or ""
        has_paper = 1.0 if paper else 0.0
        
        if "顶会" in paper or "CCF-A" in paper:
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
        
        is_first = 1.0 if "一作" in paper or "第一作者" in paper else (0.5 if paper else 0.0)
        paper_count = 0.6 if ("两篇" in paper or "2篇" in paper) else (0.8 if "多篇" in paper else (0.3 if paper else 0.0))
        
        return [has_paper, paper_level, is_first, paper_count]
    
    def _get_project_vector(self, student: Dict) -> List[float]:
        project = student.get("项目经历", "") or ""
        awards = student.get("获奖情况", "") or ""
        
        has_project = 1.0 if project else 0.0
        proj_level = 1.0 if "国家级" in project else (0.7 if "省级" in project else (0.4 if "校级" in project else (0.3 if project else 0.0)))
        
        has_award = 1.0 if awards else 0.0
        if "ACM" in awards and ("金" in awards or "一等" in awards):
            award_level = 1.0
        elif "国家级" in awards and "一等" in awards:
            award_level = 0.9
        elif "国家级" in awards:
            award_level = 0.7
        elif "省级" in awards:
            award_level = 0.5
        elif awards:
            award_level = 0.3
        else:
            award_level = 0.0
        
        camp = 1.0 if student.get("是否参加夏令营") == "是" else 0.0
        interview = student.get("是否参加面试", "")
        interview_score = 1.0 if interview == "是" else (0.5 if interview == "" else 0.0)
        
        return [has_project, proj_level, has_award, award_level, camp, interview_score]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        import math
        if len(vec1) != len(vec2):
            return 0.0
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))
        return dot_product / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0.0
    
    def search(self, student: Dict, top_k: int = 3) -> List[Dict]:
        query_features = self._extract_features(student)
        similarities = []
        
        for case in self.knowledge_base:
            total_sim = 0.0
            dim_sims = {}
            for dim, weight in self.dimension_weights.items():
                vec1 = query_features.get(dim, [])
                vec2 = case["features"].get(dim, [])
                if vec1 and vec2:
                    sim = self._cosine_similarity(vec1, vec2)
                    dim_sims[dim] = sim
                    total_sim += sim * weight
            
            similarities.append({
                "case": case,
                "similarity": total_sim,
                "dim_similarities": dim_sims
            })
        
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        return similarities[:top_k]
    
    def search_multi_dimension(self, student: Dict, top_k_per_dim: int = 2) -> Dict[str, List[Dict]]:
        query_features = self._extract_features(student)
        results = {}
        
        for dim in self.dimension_weights.keys():
            query_vec = query_features.get(dim, [])
            if not query_vec:
                results[dim] = []
                continue
            
            similarities = []
            for case in self.knowledge_base:
                case_vec = case["features"].get(dim, [])
                if case_vec:
                    sim = self._cosine_similarity(query_vec, case_vec)
                    similarities.append({"case": case, "similarity": sim})
            
            similarities.sort(key=lambda x: x["similarity"], reverse=True)
            results[dim] = similarities[:top_k_per_dim]
        
        return results
    
    def get_statistics(self) -> Dict:
        total = len(self.knowledge_base)
        accepted = sum(1 for c in self.knowledge_base if c["result"]["accepted"])
        return {
            "total_cases": total,
            "accepted_count": accepted,
            "accept_rate": accepted / total if total > 0 else 0
        }
    
    def save(self, path: str):
        save_data = [{"student": c["student"], "features": c["features"], "result": c["result"]} for c in self.knowledge_base]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        print(f"✓ 知识库已保存到: {path}")
    
    def load(self, path: str):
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


# ============== 学生预测推理模块 ==============

class StudentRAGInference:
    """学生预测推理：预测学生是否会接受 offer"""
    
    def __init__(self, vector_store: StudentVectorStore, teacher_vector_store: TeacherVectorStore = None, model: str = "qwen3:8b", timeout: int = 120):
        self.vector_store = vector_store
        self.model = model
        self.config = PromptsConfig()
        self.preparer = DataPreparer()
        self.client = OllamaClient(model_name=model, timeout=timeout)
        self.kb_stats = vector_store.get_statistics()
        self.school_mapping = self._load_school_mapping()
        
        # 教师评估推理引擎（用于获取教师评估分数）
        self.teacher_inference = None
        if teacher_vector_store:
            self.teacher_inference = TeacherRAGInference(teacher_vector_store, model=model, timeout=timeout)
    
    def _load_school_mapping(self) -> Dict:
        """加载学校水平映射表"""
        if os.path.exists(SCHOOL_LEVEL_MAPPING_FILE):
            with open(SCHOOL_LEVEL_MAPPING_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                logger.info(f"✓ 已加载学校映射表: {len(data.get('schools', {}))} 所高校")
                return data.get("schools", {})
        else:
            logger.warning(f"⚠️ 学校映射表不存在: {SCHOOL_LEVEL_MAPPING_FILE}")
            return {}
    
    def _get_school_level_info(self, school_name: str) -> str:
        """根据学校名称获取层级信息"""
        # 从学校名称中提取编号
        code = re.search(r'(\d{5})', school_name)
        code = code.group(1) if code else ""
        
        if code and code in self.school_mapping:
            info = self.school_mapping[code]
            level = info.get("level", "未知")
            is_985 = "是" if info.get("is_985") else "否"
            is_211 = "是" if info.get("is_211") else "否"
            is_double_first = "是" if info.get("is_double_first") else "否"
            return f"【院校层级: {level}】985: {is_985}, 211: {is_211}, 双一流: {is_double_first}"
        else:
            # 尝试通过关键词匹配
            for code, info in self.school_mapping.items():
                if info.get("name") and info["name"] in school_name:
                    level = info.get("level", "未知")
                    is_985 = "是" if info.get("is_985") else "否"
                    is_211 = "是" if info.get("is_211") else "否"
                    is_double_first = "是" if info.get("is_double_first") else "否"
                    return f"【院校层级: {level}】985: {is_985}, 211: {is_211}, 双一流: {is_double_first}"
            return "【院校层级: 未知】"
    
    def check_available(self) -> bool:
        return self.client.check_available()
    
    def _call_ollama(self, prompt: str) -> str:
        return self.client.call(prompt, return_time=False, max_retries=1)
    
    def _is_valid_score(self, score: int, min_score: int = 40, max_score: int = 99) -> bool:
        return min_score <= score <= max_score
    
    def _calculate_school_level_score(self, student: Dict) -> int:
        """
        代码计算院校层级分数 (0-25分)
        
        【数据分析依据】：
        - 拒绝offer学生中C9/985占比77.4%，接受offer学生中占63.3%
        - 顶尖院校学生拒绝率较高，但不应给0分（过于极端）
        - 其他院校学生接受率更高(33.3% vs 19.4%)，应给予更高分数
        - 优化：确保所有学生都有基础分，避免评分过于极端
        """
        school_name = student.get("就读院校", "")
        code = re.search(r'(\d{5})', school_name)
        code = code.group(1) if code else ""
        
        if code and code in self.school_mapping:
            level = self.school_mapping[code].get("level", "未知")
        else:
            # 尝试关键词匹配
            level = "未知"
            for c, info in self.school_mapping.items():
                if info.get("name") and info["name"] in school_name:
                    level = info.get("level", "未知")
                    break
        
        # 根据层级给分（0-25分范围）
        # 【优化】：给所有层级一个合理的基础分，避免过于极端
        # C9/985虽然拒绝率高，但仍有约40%接受，不应给极低分
        level_scores = {
            "C9": 3,
            "顶尖985": 6,      # 顶尖985拒绝率高，低于普通985
            "普通985": 12,     # 普通985仍有约50%接受，给中等分
            "强势211": 20,
            "普通211": 25,
            "双一流": 23,      # 双一流略低于普通211
            "普通本科": 22,
            "未知": 12
        }
        
        return level_scores.get(level, 12)
    
    def _calculate_competition_score(self, teacher_scores: Dict) -> int:
        """
        代码计算综合竞争力分数 (0-25分)
        
        【数据分析依据】：
        - 论文情况：接受30% vs 拒绝32.3%，差异不大
        - 获奖情况：两组都是100%，需要看获奖质量
        - 竞争力越强，选择越多，越可能拒绝
        - 【优化】：避免给0分，确保有基础分
        """
        # 获取三项分数及其满分
        academic = teacher_scores.get("学业成绩", 0)  # 满分20
        research = teacher_scores.get("科研论文", 0)  # 满分20
        project = teacher_scores.get("项目竞赛", 0)   # 满分20
        
        # 计算各项百分比
        academic_pct = academic / 20 if academic else 0
        research_pct = research / 20 if research else 0
        project_pct = project / 20 if project else 0
        
        # 统计等级
        top_count = 0      # 顶级 (>=85%)
        excellent_count = 0  # 优秀 (>=70%)
        good_count = 0     # 良好 (>=50%)
        
        for pct in [academic_pct, research_pct, project_pct]:
            if pct >= 0.85:
                top_count += 1
            elif pct >= 0.70:
                excellent_count += 1
            elif pct >= 0.50:
                good_count += 1
        
        # 根据竞争力等级给分（0-25分范围）
        # 【优化】：竞争力强的学生也给予基础分，避免过于极端
        # 即使竞争力很强，仍有一定概率接受
        if top_count >= 2:
            # 两项及以上顶级 -> 极强竞争力，大概率拒绝
            return 4
        elif top_count == 1 and excellent_count >= 1:
            # 一项顶级+一项优秀 -> 很强竞争力
            return 9
        elif top_count == 1:
            # 一项顶级 -> 较强竞争力
            return 14
        elif excellent_count >= 2:
            # 两项优秀 -> 中上竞争力
            return 19
        elif excellent_count == 1:
            # 一项优秀 -> 中等竞争力
            return 22
        elif good_count >= 2:
            # 两项良好 -> 一般竞争力
            return 25
        else:
            # 竞争力较弱 -> 最高分
            return 25
    
    def _analyze_student_comprehensive(self, student: Dict, similar_cases: List[Dict], teacher_scores: Dict) -> Tuple[Dict, str, str]:
        """
        【优化v7】大模型综合评估学生接受offer可能性 (满分100分)
        
        从 prompts_config.json 读取 prompt 模板，评估四个维度：
        1. 院校层级 (0-25分) - 学生本科院校相对于中大的层级
        2. 综合竞争力 (0-25分) - 学生的学业、科研、项目竞赛能力（反向）
        3. 地理位置意愿 (0-15分) - 独立评估地域因素（避免与综合意愿重叠）
        4. 综合意愿 (0-35分) - 前期接触、竞争压力、其他选择等（不含地域）
        
        返回: (各维度分数字典, 分析理由, 原始响应)
        """
        student_info = self.preparer.format_student_info(student, include_result=False)
        school_name = student.get("就读院校", "")
        school_level_info = self._get_school_level_info(school_name)
        
        # 提取关键信息
        birth_city = student.get("出生城市", "未知")
        has_camp = "是" if student.get("是否参加夏令营") == "是" else "否"
        has_recommend = "有" if student.get("导师是否推荐", "") not in ["", "无", None] else "无"
        other_projects = student.get("是否报名其他项目", "") or "未知"
        
        # 构建相似案例文本
        case_lines = []
        for i, item in enumerate(similar_cases[:3], 1):
            case = item["case"]
            s = case["student"]
            accepted = "接受" if case["result"]["accepted"] else "拒绝"
            case_lines.append(
                f"案例{i} ({accepted}offer): 院校={s.get('就读院校','未知')} "
                f"出生城市={s.get('出生城市','未知')} "
                f"排名={s.get('成绩排名百分比','未知')} "
                f"夏令营={s.get('是否参加夏令营','未知')} "
                f"导师推荐={s.get('导师是否推荐','无')} "
                f"其他项目={s.get('是否报名其他项目','无')}"
            )
        similar_cases_text = "\n".join(case_lines) if case_lines else "（暂无相似案例）"
        
        # 教师评估信息（供参考）
        teacher_info = (
            f"## 教师评估参考分数\n"
            f"- 学业成绩: {teacher_scores.get('学业成绩', 0)}/30\n"
            f"- 科研论文: {teacher_scores.get('科研论文', 0)}/10\n"
            f"- 项目竞赛: {teacher_scores.get('项目竞赛', 0)}/10"
        )
        
        # 从配置文件读取 prompt 模板
        prompt_template = self.config.config.get("prompt_templates", {}).get("student_prompt", "")
        if prompt_template:
            prompt = prompt_template.format(
                school_level_info=school_level_info,
                student_info=student_info,
                teacher_info=teacher_info,
                birth_city=birth_city,
                has_camp=has_camp,
                has_recommend=has_recommend,
                other_projects=other_projects,
                similar_cases=similar_cases_text
            )
        else:
            # 兜底：配置文件不存在时使用内联 prompt
            logger.warning("⚠️ 未找到 student_prompt 配置，使用内联 prompt")
            prompt = (
                f"/no_think\n你是一位资深的招生分析专家。\n\n"
                f"## 当前学生信息\n{school_level_info}\n{student_info}\n{teacher_info}\n\n"
                f"## 关键决策因素\n出生城市: {birth_city}\n参加夏令营: {has_camp}\n"
                f"导师推荐: {has_recommend}\n报名其他项目: {other_projects}\n\n"
                f"## 相似案例\n{similar_cases_text}\n\n"
                f"## 输出格式\n院校层级: X分\n综合竞争力: X分\n地理位置意愿: X分\n综合意愿: X分\n"
                f"学生评估总分: X分\n分析理由: （综合分析）"
            )
        
        student_dimensions = ["院校层级", "综合竞争力", "地理位置意愿", "综合意愿"]
        patterns = [
            (r'院校层级[：:]\s*(\d+)\s*分?', "院校层级", 25),
            (r'综合竞争力[：:]\s*(\d+)\s*分?', "综合竞争力", 25),
            (r'地理位置意愿[：:]\s*(\d+)\s*分?', "地理位置意愿", 15),
            (r'综合意愿[：:]\s*(\d+)\s*分?', "综合意愿", 35),
        ]
        
        # 带重试机制的调用和解析
        max_retries = 2
        retry_count = 0
        response = ""
        scores = {"院校层级": 12, "综合竞争力": 12, "地理位置意愿": 8, "综合意愿": 18}
        
        while retry_count <= max_retries:
            response = self._call_ollama(prompt)
            
            # 解析四个维度的分数
            parsed_scores = {}
            for pattern, key, max_score in patterns:
                match = re.search(pattern, response)
                if match:
                    score = int(match.group(1))
                    parsed_scores[key] = min(max_score, max(0, score))
            
            # 检查是否所有维度都成功解析
            parsed_count = len(parsed_scores)
            if parsed_count == 4:
                scores = parsed_scores
                break
            
            retry_count += 1
            if retry_count <= max_retries:
                has_dim_keyword = any(dim in response for dim in student_dimensions)
                if not has_dim_keyword:
                    error_reason = "思考中断（模型未输出评分格式）"
                else:
                    error_reason = f"格式不完整（仅解析到{parsed_count}/4个维度）"
                logger.warning(f"    ⚠️ 学生评估格式异常，原因: {error_reason}，重新评估... (重试 {retry_count}/{max_retries})")
                logger.warning(f"    📝 响应预览: {response[:150]}")
            else:
                # 最终仍有部分维度解析失败，使用已解析的 + 默认值
                defaults = {"院校层级": 12, "综合竞争力": 12, "地理位置意愿": 8, "综合意愿": 18}
                for key in student_dimensions:
                    if key not in parsed_scores:
                        logger.warning(f"    ⚠️ 维度 [{key}] 解析失败，使用默认值 {defaults[key]}")
                        parsed_scores[key] = defaults[key]
                scores = parsed_scores
        
        # 提取分析理由
        reason_match = re.search(r'分析理由[：:]\s*(.+?)(?:\n\n|\Z)', response, re.DOTALL)
        reason = reason_match.group(1).strip() if reason_match else "学生综合评估完成"
        if len(reason) > 200:
            reason = reason[:200] + "..."
        
        return scores, reason, response
    
    def evaluate(self, student: Dict, top_k: int = 3, max_retries: int = 2) -> Dict:
        """
        学生视角评估 - 是否接受 offer
        
        【优化v6】新评分逻辑：
        1. 先调用教师评估获取分数（占70%权重）
        2. 学生评估分数（占30%权重，满分100分）：
           - 院校层级(0-25分)：大模型评估
           - 综合竞争力(0-25分)：大模型评估
- 地理位置意愿(0-15分)：独立地域因素
        - 综合意愿(0-35分)：大模型评估（不含地域）
        3. 最终总分 = 教师评估 × 70% + 学生评估 × 30%
        """
        # ========== 第一阶段：教师评估 ==========
        teacher_score = 0
        teacher_scores = {}
        if self.teacher_inference:
            teacher_result = self.teacher_inference.evaluate(student, top_k=top_k)
            teacher_score = teacher_result.get("total_score", 0)
            teacher_scores = teacher_result.get("scores", {})
            logger.info(f"    教师评估: {teacher_score}分")
        else:
            logger.warning("    ⚠️ 未配置教师评估引擎，使用默认分数60")
            teacher_score = 60
        
        # ========== 第二阶段：学生评估（大模型综合评估） ==========
        # 先获取相似案例
        overall_cases = self.vector_store.search(student, top_k=top_k)
        
        # 【优化v6】大模型综合评估三个维度
        student_scores, student_reason, student_response = \
            self._analyze_student_comprehensive(student, overall_cases, teacher_scores)
        
        school_level_score = student_scores.get("院校层级", 12)
        competition_score = student_scores.get("综合竞争力", 12)
        geo_score = student_scores.get("地理位置意愿", 8)
        motivation_score = student_scores.get("综合意愿", 18)
        
        # ========== 第三阶段：计算最终总分 ==========
        # 学生评估总分 (满分100分: 院校25 + 竞争力25 + 地理15 + 综合意愿35)
        student_total = school_level_score + competition_score + geo_score + motivation_score
        
        # 最终总分 = 教师评估 × 70% + 学生评估 × 30%
        final_score = int(teacher_score * TEACHER_WEIGHT + student_total * STUDENT_WEIGHT)
        
        # 构建参考案例信息
        references = [
            {
                "school": c["case"]["student"].get("就读院校", "未知"),
                "similarity": c["similarity"],
                "dim_similarities": c.get("dim_similarities", {}),
                "accepted": c["case"]["result"]["accepted"]
            }
            for c in overall_cases
        ]
        
        # 构建详细的思考过程
        reasoning_parts = [
            "【学生评估维度分析（大模型综合评估 v7）】",
            f"1. 院校层级评分: {school_level_score}分 (满分25分)",
            f"   - 学校: {student.get('就读院校', '未知')}",
            f"   - {self._get_school_level_info(student.get('就读院校', ''))}",
            "",
            f"2. 综合竞争力评分: {competition_score}分 (满分25分)",
            f"   - 参考教师评估: 学业({teacher_scores.get('学业成绩', 0)}/30)、",
            f"     科研({teacher_scores.get('科研论文', 0)}/10)、项目({teacher_scores.get('项目竞赛', 0)}/10)",
            "",
            f"3. 地理位置意愿评分: {geo_score}分 (满分15分)",
            f"   - 出生城市: {student.get('出生城市', '未知')}",
            "",
            f"4. 综合意愿评分: {motivation_score}分 (满分35分)",
            f"   - 夏令营: {student.get('是否参加夏令营','未知')} | 导师推荐: {student.get('导师是否推荐','无')}",
            f"   - 其他项目: {student.get('是否报名其他项目','无')}",
            "",
            f"【大模型分析结论】",
            f"   {student_reason}",
            ""
        ]
        
        # 添加相似案例信息
        reasoning_parts.append("【相似案例参考】")
        for i, ref in enumerate(references[:3], 1):
            accept_str = "接受" if ref["accepted"] else "拒绝"
            reasoning_parts.append(f"  案例{i}: {ref['school'][:20]} (相似度:{ref['similarity']:.1%}) -> {accept_str}")
        
        reasoning_parts.extend([
            "",
            "【最终得分计算】",
            f"学生评估小计: {school_level_score} + {competition_score} + {geo_score} + {motivation_score} = {student_total}分",
            f"教师评估得分: {teacher_score}分",
            f"最终总分: {teacher_score} × {TEACHER_WEIGHT*100:.0f}% + {student_total} × {STUDENT_WEIGHT*100:.0f}% = {final_score}分",
            f"预测结果: {'接受offer' if final_score >= THRESHOLD else '拒绝offer'} (阈值: {THRESHOLD}分)"
        ])
        
        reasoning = "\n".join(reasoning_parts)
        
        # 构建结果
        result = {
            "scores": {
                "院校层级": school_level_score,
                "综合竞争力": competition_score,
                "地理位置意愿": geo_score,
                "综合意愿": motivation_score
            },
            "motivation_details": {},  # 保持接口兼容
            "student_total": student_total,
            "teacher_score": teacher_score,
            "teacher_scores": teacher_scores,
            "total_score": final_score,
            "accept": final_score >= THRESHOLD,
            "reason": student_reason,  # 使用大模型的综合分析理由
            "reasoning": reasoning,
            "similar_cases": references,
            "references": references,
            "raw_response": student_response,
            "retry_count": 0
        }
        
        return result
    
    def _parse_sample_score(self, response: str) -> int:
        """解析样例参考评分 (0-30分范围)"""
        patterns = [
            r'样例参考评分[：:]\s*(\d+)\s*分?',
            r'样例参考[：:]\s*(\d+)\s*分?',
            r'评分[：:]\s*(\d+)\s*分?'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response)
            if match:
                score = int(match.group(1))
                # 验证分数在0-30分范围内，如果超出范围则调整为最接近的边界值
                if score < 0:
                    return 0
                elif score > 30:
                    return 30
                else:
                    return score
        
        return 15  # 默认返回15分（0-30分的中位数）
    
    def _build_reference(self, multi_dim_cases: Dict, overall_cases: List[Dict]) -> str:
        """构建参考案例文本 - 展示完整 top3 学生数据"""
        texts = []
        
        # 只展示综合最相似的 top3 案例的完整信息
        texts.append("\n### 【重要】综合最相似的 TOP3 历史案例（请仔细参考）")
        texts.append("请根据以下相似学生的历史结果来辅助判断：")
        texts.append("- 如果相似学生接受了中大offer → 当前学生也可能接受，可适当加分")
        texts.append("- 如果相似学生拒绝了中大offer → 当前学生也可能拒绝，应降低评分")
        
        for i, item in enumerate(overall_cases[:3], 1):
            case = item["case"]
            sim = item["similarity"]
            student = case["student"]
            dim_sims = item.get("dim_similarities", {})
            
            # 判断接受情况
            accepted = case['result']['accepted']
            
            if accepted:
                accept_status = "✅ 接受了中大offer（成功入学）"
                suggestion = "【参考建议：相似学生选择入学，当前学生可能也会接受，可适当加分】"
            else:
                accept_status = "❌ 拒绝了中大offer（未入学）"
                suggestion = "【参考建议：相似学生拒绝入学，当前学生可能也会拒绝，应降低评分】"
            
            dim_str = " | ".join([f"{k}:{v:.0%}" for k, v in dim_sims.items()])
            
            # 展示完整学生信息
            texts.append(f"\n{'='*60}")
            texts.append(f"【案例 {i}】综合相似度: {sim:.1%}")
            texts.append(f"各维度相似度: {dim_str}")
            texts.append(f"\n{accept_status}")
            texts.append(suggestion)
            texts.append(f"\n--- 学生完整信息 ---")
            # 获取案例学校的层级信息
            case_school_name = student.get('就读院校', '未知')
            case_school_level = self._get_school_level_info(case_school_name)
            texts.append(f"就读院校: {case_school_name}")
            texts.append(f"{case_school_level}")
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
            texts.append(f"是否接受offer: {'是' if accepted else '否'}")
        
        texts.append(f"\n{'='*60}")
        
        return "\n".join(texts) if texts else "（暂无相似案例）"
    



# ============== 评估模块 ==============

class StudentEvaluator:
    """学生预测评估器"""
    
    def __init__(self, inference: StudentRAGInference):
        self.inference = inference
        self.config = PromptsConfig()
    
    def evaluate(self, students: List[Dict]) -> Dict:
        """评估学生预测（是否接受 offer）"""
        logger.info(f"\n{'='*50}")
        logger.info(f"开始评估学生预测 - 共 {len(students)} 名学生")
        logger.info(f"{'='*50}")
        
        results = []
        
        for i, student in enumerate(students):
            logger.info(f"[{i+1}/{len(students)}] 评估中: {student.get('就读院校', '未知')[:20]}...")
            
            try:
                pred = self.inference.evaluate(student, top_k=3)
                
                actual_accept = student.get("是否录取") == "是"
                predicted_accept = pred["accept"]
                is_correct = actual_accept == predicted_accept
                
                results.append({
                    "student": student.get("就读院校", "未知"),
                    "predicted_score": pred["total_score"],
                    "predicted_accept": predicted_accept,
                    "actual_accept": actual_accept,
                    "is_correct": is_correct,
                    "similar_cases": pred["similar_cases"],
                    "reason": pred["reason"],
                    "retry_count": pred.get("retry_count", 0),
                    "score_corrected": pred.get("score_corrected", False)
                })
                
                status = "✓" if is_correct else "✗"
                retry_info = f" (重试{pred.get('retry_count', 0)}次)" if pred.get('retry_count', 0) > 0 else ""
                corrected_info = " [已修正]" if pred.get('score_corrected', False) else ""
                
                # 打印各维度小分（新格式：教师评估70% + 学生评估30%）
                scores = pred.get("scores", {})
                teacher_score = pred.get("teacher_score", 0)
                student_total = pred.get("student_total", 0)
                score_details = f"教师:{teacher_score}×70% + 学生:{student_total}×30% = {pred['total_score']}"
                # 【优化v4】取消地理位置，动机分析提升到50分
                student_details = f"院校:{scores.get('院校层级', 0)}/25 竞争力:{scores.get('综合竞争力', 0)}/25 地理:{scores.get('地理位置意愿', 0)}/15 意愿:{scores.get('综合意愿', 0)}/35"
                logger.info(f"{status} 预测:{pred['total_score']}分->{'接受' if predicted_accept else '拒绝'} | 实际:{'接受' if actual_accept else '拒绝'}{retry_info}{corrected_info}")
                logger.info(f"    总分计算: {score_details}")
                logger.info(f"    学生小分: {student_details}")
                # 【优化v4】显示动机分析的四个子维度(每个0-13分整数)
                motivation_details = pred.get("motivation_details", {})
                if motivation_details:
                    logger.info(f"    动机细分: 地域:{motivation_details.get('地域发展意愿', 0)}/13 平台:{motivation_details.get('平台提升动力', 0)}/13 关系:{motivation_details.get('已有关系因素', 0)}/13 选择:{motivation_details.get('竞争选择压力', 0)}/13")
                
            except Exception as e:
                logger.error(f"✗ 错误: {str(e)[:30]}")
                results.append({"student": student.get("就读院校", "未知"), "error": str(e), "is_correct": False})
        
        metrics = self._calculate_metrics(results)
        return {"eval_type": "student", "results": results, "metrics": metrics}
    
    def _calculate_metrics(self, results: List[Dict]) -> Dict:
        """计算评估指标"""
        valid_results = [r for r in results if "error" not in r]
        if not valid_results:
            return {"error": "无有效结果"}
        
        total = len(valid_results)
        correct = sum(1 for r in valid_results if r["is_correct"])
        
        tp = sum(1 for r in valid_results if r["predicted_accept"] and r["actual_accept"])
        fp = sum(1 for r in valid_results if r["predicted_accept"] and not r["actual_accept"])
        tn = sum(1 for r in valid_results if not r["predicted_accept"] and not r["actual_accept"])
        fn = sum(1 for r in valid_results if not r["predicted_accept"] and r["actual_accept"])
        
        accuracy = correct / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        retry_count = sum(r.get("retry_count", 0) for r in valid_results)
        corrected_count = sum(1 for r in valid_results if r.get("score_corrected", False))
        
        return {
            "accuracy": accuracy, "precision": precision, "recall": recall, "f1_score": f1,
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "total_samples": total, "correct_predictions": correct,
            "total_retries": retry_count, "corrected_scores": corrected_count
        }
    
    def print_report(self, eval_result: Dict):
        """打印评估报告"""
        logger.info(f"【评估报告 - 学生预测（是否接受offer）】")
        
        metrics = eval_result["metrics"]
        if "error" in metrics:
            logger.error(f"错误: {metrics['error']}")
            return
        
        logger.info(f"\n总样本数: {metrics['total_samples']}")
        logger.info(f"正确预测: {metrics['correct_predictions']}")
        
        if metrics.get('total_retries', 0) > 0 or metrics.get('corrected_scores', 0) > 0:
            logger.info(f"\n【异常分数处理统计】")
            logger.info(f"  - 总重试次数: {metrics.get('total_retries', 0)} 次")
            logger.info(f"  - 分数修正数: {metrics.get('corrected_scores', 0)} 个")
        
        logger.info(f"\n【性能指标】")
        logger.info(f"  准确率 (Accuracy): {metrics['accuracy']:.2%}")
        logger.info(f"  精确率 (Precision): {metrics['precision']:.2%}")
        logger.info(f"  召回率 (Recall): {metrics['recall']:.2%}")
        logger.info(f"  F1 分数 (F1-Score): {metrics['f1_score']:.2%}")
        
        cm = metrics["confusion_matrix"]
        logger.info(f"\n【混淆矩阵】")
        logger.info(f"              预测接受  预测拒绝")
        logger.info(f"  实际接受    {cm['tp']:^8}  {cm['fn']:^8}")
        logger.info(f"  实际拒绝    {cm['fp']:^8}  {cm['tn']:^8}")
        
        logger.info(f"\n【含义说明】")
        logger.info(f"  TP({cm['tp']}): 预测接受，实际也接受 -> 正确预测录取")
        logger.info(f"  TN({cm['tn']}): 预测拒绝，实际也拒绝 -> 正确预测流失")
        logger.info(f"  FP({cm['fp']}): 预测接受，实际拒绝 -> 误判(招生资源浪费)")
        logger.info(f"  FN({cm['fn']}): 预测拒绝，实际接受 -> 错过潜在录取")


# ============== 主函数 ==============

def run_student_predict(
    data_path: str = None,
    output_dir: str = "./rag_output/student",
    model: str = "qwen3:8b",
    knowledge_ratio: float = KNOWLEDGE_RATIO,
    top_k: int = 3,
    seed: int = 42
):
    """运行学生预测评估流程"""
    if data_path is None:
        data_path = DEFAULT_DATA_FILE
    
    logger.info("学生预测评估 - RAG 知识库增强方案")
    logger.info(f"\n开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"数据分层比例: {knowledge_ratio:.0%} 知识库 / {1-knowledge_ratio:.0%} 评估集")
    
    # 加载数据
    logger.info("【第一步】加载学生数据")
    
    if not os.path.exists(data_path):
        logger.error(f"✗ 数据文件不存在: {data_path}")
        return {"error": f"数据文件不存在: {data_path}"}
    
    with open(data_path, "r", encoding="utf-8") as f:
        all_students = json.load(f)
    logger.info(f"✓ 从 {data_path} 加载了 {len(all_students)} 条学生数据")
    
    # 筛选收到邀请的学生
    invited_students = [s for s in all_students if s.get("教育部推免系统开放是否报考我院") == "是"]
    accepted_count = sum(1 for s in invited_students if s.get("是否录取") == "是")
    logger.info(f"  - 收到邀请: {len(invited_students)} 人")
    logger.info(f"  - 其中录取: {accepted_count} 人 ({100*accepted_count/len(invited_students) if invited_students else 0:.1f}%)")
    
    if not invited_students:
        logger.error("✗ 没有收到邀请的学生数据")
        return {"error": "没有收到邀请的学生数据"}
    
    # 分割数据
    logger.info("【第二步】分割数据集（5:5分层）")
    
    preparer = DataPreparer()
    knowledge_data, eval_data = preparer.split_data(invited_students, knowledge_ratio, seed)
    
    logger.info(f"✓ 知识库数据: {len(knowledge_data)} 条 ({knowledge_ratio:.0%})")
    logger.info(f"✓ 评估数据: {len(eval_data)} 条 ({1-knowledge_ratio:.0%})")
    
    # 构建知识库
    logger.info("【第三步】构建向量知识库")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 学生知识库
    vector_store = StudentVectorStore()
    vector_store.add_cases(knowledge_data)
    
    kb_path = os.path.join(output_dir, "student_knowledge_base.json")
    vector_store.save(kb_path)
    
    kb_stats = vector_store.get_statistics()
    logger.info(f"\n【学生知识库统计】")
    logger.info(f"  - 总案例数: {kb_stats['total_cases']}")
    logger.info(f"  - 接受率: {kb_stats['accept_rate']:.2%}")
    
    # 教师知识库（用于教师评估）
    logger.info("\n【第三步-B】构建教师向量知识库")
    teacher_vector_store = TeacherVectorStore()
    teacher_vector_store.add_cases(all_students)  # 使用全部数据作为教师知识库
    
    teacher_kb_stats = teacher_vector_store.get_statistics()
    logger.info(f"\n【教师知识库统计】")
    logger.info(f"  - 总案例数: {teacher_kb_stats['total_cases']}")
    logger.info(f"  - 邀请率: {teacher_kb_stats.get('invite_rate', 0):.2%}")
    
    # 创建推理引擎
    logger.info("【第四步】创建推理引擎")
    logger.info(f"  评分权重: 教师评估 {TEACHER_WEIGHT*100:.0f}% + 学生评估 {STUDENT_WEIGHT*100:.0f}%")
    
    inference = StudentRAGInference(vector_store, teacher_vector_store=teacher_vector_store, model=model, timeout=120)
    
    if not inference.check_available():
        logger.warning("⚠️ Ollama 环境检查失败")
        return {"error": "Ollama 连接失败"}
    logger.info("✓ Ollama 环境检查通过")
    
    # 评估
    logger.info("【第五步】在评估集上测试")
    
    evaluator = StudentEvaluator(inference)
    eval_result = evaluator.evaluate(eval_data)
    evaluator.print_report(eval_result)
    
    # 保存结果
    result_path = os.path.join(output_dir, "student_evaluation_result.json")
    save_result = {
        "timestamp": datetime.now().isoformat(),
        "config": {"model": model, "knowledge_ratio": knowledge_ratio, "top_k": top_k},
        "knowledge_stats": kb_stats,
        "metrics": eval_result.get("metrics", {})
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(save_result, f, ensure_ascii=False, indent=2)
    logger.info(f"\n✓ 评估结果已保存到: {result_path}")
    
    logger.info("学生预测评估执行完毕！")
    
    return {"knowledge_stats": kb_stats, "eval_result": eval_result, "config": {"model": model, "knowledge_ratio": knowledge_ratio, "top_k": top_k}}


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="学生预测评估 - RAG 知识库增强方案（5:5分层）")
    
    parser.add_argument("--data", type=str, default=None, help=f"学生数据 JSON 文件路径 (默认: {DEFAULT_DATA_FILE})")
    parser.add_argument("--output", type=str, default="./rag_output/student", help="输出目录")
    parser.add_argument("--model", type=str, default="qwen3:8b", help="Ollama 模型名称")
    parser.add_argument("--top_k", type=int, default=3, help="RAG 检索返回案例数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    logger.info("\n【学生预测评估说明】")
    logger.info("本模块预测收到邀请的学生是否会接受offer")
    logger.info("数据分层：50% 作为知识库，50% 作为评估集")
    logger.info("")
    
    run_student_predict(
        data_path=args.data,
        output_dir=args.output,
        model=args.model,
        knowledge_ratio=KNOWLEDGE_RATIO,
        top_k=args.top_k,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
