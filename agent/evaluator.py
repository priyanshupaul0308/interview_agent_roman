"""Evaluator module: scores candidate answers and produces final evaluations."""

import json
import re
from typing import Dict, Any, List

from openai import OpenAI

from .prompts import ANSWER_EVALUATION_PROMPT, FINAL_EVALUATION_PROMPT


class Evaluator:
    """Evaluates candidate answers and generates final interview assessments."""

    def __init__(self, client: OpenAI, model_name: str, role: str):
        """Initialize the Evaluator.

        Args:
            client: Initialized OpenAI client.
            model_name: Name of the LLM model to use.
            role: Job role title.
        """
        self.client = client
        self.model_name = model_name
        self.role = role

    def evaluate_answer(self, question: str, answer: str) -> Dict[str, Any]:
        """Evaluate a single candidate answer.

        Args:
            question: The interview question.
            answer: The candidate's answer.

        Returns:
            Dictionary with scores, feedback, strengths, and gaps.

        Raises:
            RuntimeError: If the LLM fails to produce a valid evaluation.
        """
        prompt = ANSWER_EVALUATION_PROMPT.format(
            role=self.role,
            question=question,
            answer=answer,
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a technical evaluator."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=4000,
            )
        except Exception as exc:
            raise RuntimeError(f"LLM API call failed during answer evaluation: {exc}") from exc

        content = response.choices[0].message.content or ""
        try:
            parsed = self._parse_json(content)
        except (ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Failed to parse evaluation JSON: {exc}") from exc
        return self._validate_evaluation(parsed)

    def generate_final_evaluation(
        self,
        evaluations: List[Dict[str, Any]],
        candidate_name: str = "",
        interview_mode: str = "text",
    ) -> Dict[str, Any]:
        """Generate a final evaluation based on all question-level evaluations.

        Args:
            evaluations: List of per-question evaluation dictionaries.
            candidate_name: Name of the candidate.
            interview_mode: "text" or "voice".

        Returns:
            Dictionary with overall score, strengths, weaknesses, etc.

        Raises:
            RuntimeError: If the LLM fails to produce a valid final evaluation.
        """
        performance_lines = []
        for idx, ev in enumerate(evaluations, start=1):
            performance_lines.append(
                f"Question {idx}: Score {ev.get('score', 'N/A')}/10\n"
                f"  Technical Correctness: {ev.get('technical_correctness', 'N/A')}/10\n"
                f"  Relevance: {ev.get('relevance', 'N/A')}/10\n"
                f"  Completeness: {ev.get('completeness', 'N/A')}/10\n"
                f"  Clarity: {ev.get('clarity', 'N/A')}/10\n"
                f"  Depth: {ev.get('depth', 'N/A')}/10\n"
                f"  Feedback: {ev.get('feedback', 'N/A')}\n"
                f"  Strengths: {', '.join(ev.get('strengths', []))}\n"
                f"  Gaps: {', '.join(ev.get('gaps', []))}"
            )

        performance_data = "\n\n".join(performance_lines)

        prompt = FINAL_EVALUATION_PROMPT.format(
            role=self.role,
            candidate_name=candidate_name or "Candidate",
            interview_mode=interview_mode.capitalize(),
            performance_data=performance_data,
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a senior hiring manager."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=4000,
            )
        except Exception as exc:
            raise RuntimeError(f"LLM API call failed during final evaluation: {exc}") from exc

        content = response.choices[0].message.content or ""
        try:
            parsed = self._parse_json(content)
        except (ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Failed to parse final evaluation JSON: {exc}") from exc
        return self._validate_final_evaluation(parsed)

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        """Parse JSON from LLM response, handling markdown wrappers.

        Args:
            text: Raw text from LLM.

        Returns:
            Parsed dictionary.

        Raises:
            ValueError: If JSON cannot be parsed.
        """
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            raise ValueError(f"Invalid JSON from LLM: {exc}") from exc

    @staticmethod
    def _validate_evaluation(data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and sanitize a single answer evaluation.

        Args:
            data: Parsed JSON from LLM.

        Returns:
            Validated dictionary with defaults for missing fields.
        """
        required_numeric = ["score", "technical_correctness", "relevance", "completeness", "clarity", "depth"]
        for key in required_numeric:
            val = data.get(key)
            try:
                val = float(val)
            except (TypeError, ValueError):
                val = 0.0
            data[key] = max(0.0, min(10.0, val))

        if not data.get("feedback"):
            data["feedback"] = "No feedback provided."
        data.setdefault("strengths", [])
        data.setdefault("gaps", [])

        if not isinstance(data["strengths"], list):
            data["strengths"] = [str(data["strengths"])]
        if not isinstance(data["gaps"], list):
            data["gaps"] = [str(data["gaps"])]

        # Filter to strings
        data["strengths"] = [str(s) for s in data["strengths"] if s is not None]
        data["gaps"] = [str(g) for g in data["gaps"] if g is not None]

        return data

    @staticmethod
    def _validate_final_evaluation(data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and sanitize a final evaluation.

        Args:
            data: Parsed JSON from LLM.

        Returns:
            Validated dictionary with defaults for missing fields.
        """
        try:
            overall = float(data.get("overall_score", 0))
        except (TypeError, ValueError):
            overall = 0.0
        data["overall_score"] = round(max(0.0, min(10.0, overall)), 1)

        for key in ["strengths", "weaknesses", "technical_gaps", "recommended_improvements"]:
            val = data.get(key, [])
            if not isinstance(val, list):
                val = [str(val)]
            data[key] = [str(v) for v in val if v is not None]

        data.setdefault("communication_feedback", "No communication feedback provided.")
        data.setdefault("final_recommendation", "No recommendation provided.")

        return data