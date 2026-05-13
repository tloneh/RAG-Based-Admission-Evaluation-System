#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
                        Ollama 本地大模型客户端
================================================================================

封装通过 `ollama` 命令行调用本地大语言模型的逻辑，并提供若干用于解析模型
输出（维度分数、总分、理由）的静态工具方法。

被以下模块复用：
    - rag_teacher_predict.py  教师评估推理
    - rag_student_predict.py  学生评估推理
    - combined_evaluation.py  综合评估（通过上述两者间接使用）

使用前提：
    1. 已安装 Ollama: https://ollama.com
    2. 已通过 `ollama pull <model>` 拉取所需模型（默认 qwen3:8b）
"""

from __future__ import annotations

import re
import subprocess
import time
from typing import Dict, Tuple


class OllamaClient:
    """Ollama 本地模型客户端。

    通过子进程调用 `ollama run <model>`，将 prompt 通过 stdin 传入，
    并捕获 stdout 作为响应。支持调用超时与简单的重试策略。
    """

    def __init__(self, model_name: str = "qwen3:8b", timeout: int = 120):
        """初始化客户端。

        Args:
            model_name: Ollama 模型名称，默认 ``qwen3:8b``。
            timeout:    单次调用的最大等待时长（秒）。
        """
        self.model_name = model_name
        self.timeout = timeout

    # ------------------------------------------------------------------ #
    # 环境检查
    # ------------------------------------------------------------------ #
    def check_available(self) -> bool:
        """检查目标模型是否已存在于本地 Ollama 中。"""
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if self.model_name in result.stdout:
                print(f"✓ 检测到 {self.model_name} 模型")
                return True
            print(f"警告: 未检测到 {self.model_name} 模型，请先执行 `ollama pull {self.model_name}`")
            return False
        except FileNotFoundError:
            print("错误: 未找到 ollama 命令，请先安装 Ollama 并加入 PATH")
            return False
        except Exception as exc:
            print(f"错误: 无法检查 Ollama 状态 - {exc}")
            return False

    # ------------------------------------------------------------------ #
    # 模型调用
    # ------------------------------------------------------------------ #
    def call(
        self,
        prompt: str,
        return_time: bool = False,
        max_retries: int = 1,
    ) -> "str | Tuple[str, float]":
        """向 Ollama 模型发送一次请求并返回响应。

        Args:
            prompt:      输入的提示词。
            return_time: 是否同时返回总耗时（秒）。
            max_retries: 超时后的最大重试次数。

        Returns:
            ``str`` —— 模型响应文本（失败返回空字符串）；当 ``return_time=True``
            时返回 ``(response, elapsed_seconds)`` 元组。
        """
        total_elapsed = 0.0
        attempt = 0

        while attempt <= max_retries:
            start = time.time()
            try:
                process = subprocess.Popen(
                    ["ollama", "run", self.model_name],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                stdout, stderr = process.communicate(input=prompt, timeout=self.timeout)
                total_elapsed += time.time() - start

                if process.returncode != 0:
                    print(f"Ollama 调用错误: {stderr}")
                    return ("", total_elapsed) if return_time else ""

                response = stdout.strip()
                return (response, total_elapsed) if return_time else response

            except subprocess.TimeoutExpired:
                process.kill()
                total_elapsed += time.time() - start
                attempt += 1
                if attempt <= max_retries:
                    print(f"⚠️ Ollama 调用超时（{self.timeout}s），第 {attempt} 次重试…")
                else:
                    print(f"❌ Ollama 调用超时（{self.timeout}s），重试 {max_retries} 次后放弃")
                    return ("", total_elapsed) if return_time else ""

            except FileNotFoundError:
                total_elapsed += time.time() - start
                print("错误: 未找到 ollama 命令，请确保 Ollama 已安装并在 PATH 中")
                return ("", total_elapsed) if return_time else ""

            except Exception as exc:
                total_elapsed += time.time() - start
                print(f"调用 ollama 时出错: {exc}")
                return ("", total_elapsed) if return_time else ""

        return ("", total_elapsed) if return_time else ""

    # ------------------------------------------------------------------ #
    # 响应解析工具方法
    # ------------------------------------------------------------------ #
    @staticmethod
    def extract_dimension_scores(response: str, dimensions: list) -> Dict[str, int]:
        """按维度名抽取整数分数，例如 ``"院校水平: 25 分"`` → ``{"院校水平": 25}``。"""
        scores: Dict[str, int] = {}
        for dim in dimensions:
            match = re.search(rf"{dim}[：:]\s*(\d+)\s*分?", response)
            scores[dim] = int(match.group(1)) if match else 0
        return scores

    @staticmethod
    def extract_total_score(response: str) -> int:
        """从响应中提取 0–100 的总分，未匹配返回 ``-1``。"""
        for pattern in (
            r"最终得?分[：:]\s*(\d+)",
            r"总分[：:]\s*(\d+)",
            r"综合得?分[：:]\s*(\d+)",
        ):
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                score = int(match.group(1))
                if 0 <= score <= 100:
                    return score
        return -1

    @staticmethod
    def calculate_teacher_total(dim_scores: Dict[str, int]) -> int:
        """根据教师评分各维度的整数得分，按代码方式累加得到总分（避免大模型口算误差）。"""
        return (
            dim_scores.get("院校水平", 0)
            + dim_scores.get("学业成绩", 0)
            + dim_scores.get("科研论文", 0)
            + dim_scores.get("项目竞赛", 0)
            + dim_scores.get("面试表现", 0)
            + dim_scores.get("拒绝风险", 0)
        )

    @staticmethod
    def calculate_student_total(dim_scores: Dict[str, int]) -> int:
        """根据学生评分各维度的整数得分，按代码方式累加得到总分。"""
        return (
            dim_scores.get("专业匹配度", 0)
            + dim_scores.get("院校提升度", 0)
            + dim_scores.get("发展潜力", 0)
            + dim_scores.get("地理位置", 0)
            + dim_scores.get("综合考量", 0)
        )

    @staticmethod
    def extract_reason(response: str) -> str:
        """从响应中抽取一行评估理由文本，未匹配返回空串。"""
        for pattern in (
            r"评估理由[：:]\s*(.+?)(?:\n|$)",
            r"理由[：:]\s*(.+?)(?:\n|$)",
            r"总结[：:]\s*(.+?)(?:\n|$)",
        ):
            match = re.search(pattern, response)
            if match:
                return match.group(1).strip()
        return ""
