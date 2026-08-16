"""Interviewer module: generates role-specific interview questions."""

import json
import re
from typing import List, Dict, Any

from openai import OpenAI

from .prompts import INTERVIEW_QUESTION_GENERATION_PROMPT


class Interviewer:
    """Generates diverse, role-specific interview questions using an LLM."""

    def __init__(self, client: OpenAI, model_name: str, role: str, role_data: Dict[str, Any]):
        """Initialize the Interviewer.

        Args:
            client: Initialized OpenAI client.
            model_name: Name of the LLM model to use.
            role: Job role title.
            role_data: Dictionary containing role description, skills, etc.
        """
        self.client = client
        self.model_name = model_name
        self.role = role
        self.role_data = role_data

    def generate_questions(self, num_questions: int = 5) -> List[str]:
        """Generate interview questions using the LLM.

        Args:
            num_questions: Number of questions to generate.

        Returns:
            List of question strings.

        Raises:
            RuntimeError: If the LLM API call fails.
        """
        prompt = INTERVIEW_QUESTION_GENERATION_PROMPT.format(
            num_questions=num_questions,
            role=self.role,
            description=self.role_data.get("description", ""),
            skills=", ".join(self.role_data.get("skills", [])),
            focus_areas=", ".join(self.role_data.get("focus_areas", [])),
            difficulty=self.role_data.get("difficulty", "Fresher"),
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a technical interviewer."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=4000,
            )
        except Exception as exc:
            raise RuntimeError(f"LLM API call failed during question generation: {exc}") from exc

        content = response.choices[0].message.content or ""
        parsed = self._parse_json(content)

        questions = parsed.get("questions", [])
        if not isinstance(questions, list):
            questions = []

        # Clean and deduplicate
        cleaned = []
        seen = set()
        for q in questions:
            if isinstance(q, str):
                q_clean = q.strip()
                q_lower = q_clean.lower()
                if q_lower and q_lower not in seen:
                    seen.add(q_lower)
                    cleaned.append(q_clean)

        # Pad with generic questions if LLM returned fewer than requested
        while len(cleaned) < num_questions:
            cleaned.append(
                f"Question {len(cleaned) + 1}: Please explain an important concept in {self.role}."
            )

        return cleaned[:num_questions]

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
        # Remove markdown code fences
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            # Attempt to extract JSON from surrounding text
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            raise ValueError(f"Invalid JSON from LLM: {exc}") from exc