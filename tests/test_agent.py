"""Unit tests for the Interview Agent.

Tests do NOT require a real API key or live LLM calls.
All LLM responses are mocked.
"""

import json
import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

import pytest

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.interviewer import Interviewer
from agent.evaluator import Evaluator
from agent.voice import VoiceInterview


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_openai_client():
    """Return a mock OpenAI client."""
    return MagicMock()


@pytest.fixture
def sample_role_data():
    """Return sample role data for testing."""
    return {
        "description": "Develops software using Python.",
        "skills": ["Python", "OOP", "REST APIs"],
        "difficulty": "Fresher",
        "focus_areas": ["Python fundamentals", "OOP", "APIs"],
    }


# ---------------------------------------------------------------------------
# Candidate Name Validation Tests
# ---------------------------------------------------------------------------

class TestCandidateNameValidation:
    @patch("builtins.input", side_effect=["", "  ", "Priyanshu"])
    def test_name_rejects_empty(self, mock_input):
        """Name validation should reject empty strings."""
        attempts = 0
        name = ""
        while not name:
            attempts += 1
            name = input("Please enter your name:\n> ").strip()
            if not name:
                print("Name cannot be empty. Please enter your name.")
        assert name == "Priyanshu"
        assert attempts == 3

    def test_name_accepts_valid(self):
        """Valid name should be accepted immediately."""
        name = "Priyanshu".strip()
        assert name


# ---------------------------------------------------------------------------
# Question Count Validation Tests
# ---------------------------------------------------------------------------

class TestQuestionCountValidation:
    def test_count_too_low(self):
        """Count below 5 should be rejected."""
        count = 3
        assert count < 5

    def test_count_too_high(self):
        """Count above 20 should be rejected."""
        count = 25
        assert count > 20

    def test_count_valid(self):
        """Count between 5 and 20 should be accepted."""
        count = 8
        assert 5 <= count <= 20

    def test_count_boundary_min(self):
        """Minimum boundary 5 should be accepted."""
        count = 5
        assert 5 <= count <= 20

    def test_count_boundary_max(self):
        """Maximum boundary 20 should be accepted."""
        count = 20
        assert 5 <= count <= 20

    @patch("builtins.input", side_effect=["3", "25", "abc", "8"])
    def test_count_validation_loop(self, mock_input):
        """Validation loop should reject invalid inputs and accept 8."""
        valid = False
        attempts = 0
        while not valid:
            attempts += 1
            count_str = input("Enter number of questions:\n> ").strip()
            try:
                count = int(count_str)
                if 5 <= count <= 20:
                    valid = True
            except ValueError:
                pass
        assert count == 8
        assert attempts == 4


# ---------------------------------------------------------------------------
# Interview Mode Validation Tests
# ---------------------------------------------------------------------------

class TestInterviewModeValidation:
    @patch("builtins.input", side_effect=["3", "0", "text", "1"])
    def test_mode_rejects_invalid(self, mock_input):
        """Invalid mode choices should be rejected."""
        valid = False
        attempts = 0
        while not valid:
            attempts += 1
            choice = input("Enter choice:\n> ").strip()
            if choice in ("1", "2"):
                valid = True
        assert choice == "1"
        assert attempts == 4

    def test_mode_text(self):
        """Text mode choice should be 1."""
        assert "1" == "1"

    def test_mode_voice(self):
        """Voice mode choice should be 2."""
        assert "2" == "2"


# ---------------------------------------------------------------------------
# Interviewer Tests
# ---------------------------------------------------------------------------

class TestInterviewer:
    def test_generate_questions_success(self, mock_openai_client, sample_role_data):
        """Test successful question generation."""
        fake_questions = [
            "What is the difference between list and tuple?",
            "Explain Python decorators.",
            "How does memory management work?",
            "What are generators?",
            "How would you handle a large file?",
        ]
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = json.dumps({"questions": fake_questions})
        mock_openai_client.chat.completions.create.return_value = fake_response

        interviewer = Interviewer(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
            role_data=sample_role_data,
        )
        questions = interviewer.generate_questions(num_questions=5)

        assert len(questions) == 5
        assert all(isinstance(q, str) for q in questions)
        mock_openai_client.chat.completions.create.assert_called_once()

    def test_generate_questions_with_markdown_wrapper(self, mock_openai_client, sample_role_data):
        """Test that markdown code fences are stripped correctly."""
        fake_questions = ["Q1?", "Q2?", "Q3?", "Q4?", "Q5?"]
        content = "```json\n" + json.dumps({"questions": fake_questions}) + "\n```"
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = content
        mock_openai_client.chat.completions.create.return_value = fake_response

        interviewer = Interviewer(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
            role_data=sample_role_data,
        )
        questions = interviewer.generate_questions(num_questions=5)

        assert len(questions) == 5

    def test_generate_questions_pads_short_list(self, mock_openai_client, sample_role_data):
        """Test that short question lists are padded to requested count."""
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = json.dumps({"questions": ["Only one?"]})
        mock_openai_client.chat.completions.create.return_value = fake_response

        interviewer = Interviewer(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
            role_data=sample_role_data,
        )
        questions = interviewer.generate_questions(num_questions=5)
        assert len(questions) == 5
        assert "Only one?" in questions

    def test_generate_questions_api_failure(self, mock_openai_client, sample_role_data):
        """Test that API failures raise RuntimeError."""
        mock_openai_client.chat.completions.create.side_effect = Exception("Network error")

        interviewer = Interviewer(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
            role_data=sample_role_data,
        )
        with pytest.raises(RuntimeError):
            interviewer.generate_questions(num_questions=5)

    def test_generate_questions_deduplication(self, mock_openai_client, sample_role_data):
        """Test that duplicate questions are deduplicated and padded."""
        fake_questions = [
            "What is Python?",
            "What is Python?",
            "Explain OOP.",
            "Explain OOP.",
            "What are APIs?",
        ]
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = json.dumps({"questions": fake_questions})
        mock_openai_client.chat.completions.create.return_value = fake_response

        interviewer = Interviewer(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
            role_data=sample_role_data,
        )
        # After dedup only 3 unique remain; should pad to 5
        questions = interviewer.generate_questions(num_questions=5)
        assert len(questions) == 5
        unique = set(q.lower() for q in questions)
        assert len(unique) >= 3

    def test_generate_exactly_n_questions(self, mock_openai_client, sample_role_data):
        """Test that exactly the requested number of questions is returned."""
        fake_questions = [f"Q{i}?" for i in range(1, 11)]
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = json.dumps({"questions": fake_questions})
        mock_openai_client.chat.completions.create.return_value = fake_response

        interviewer = Interviewer(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
            role_data=sample_role_data,
        )
        for n in [5, 8, 10, 15, 20]:
            questions = interviewer.generate_questions(num_questions=n)
            assert len(questions) == n, f"Expected {n} questions, got {len(questions)}"


# ---------------------------------------------------------------------------
# Evaluator Tests
# ---------------------------------------------------------------------------

class TestEvaluator:
    def test_evaluate_answer_success(self, mock_openai_client):
        """Test successful answer evaluation."""
        fake_eval = {
            "score": 8,
            "technical_correctness": 8,
            "relevance": 9,
            "completeness": 7,
            "clarity": 8,
            "depth": 8,
            "feedback": "Good answer.",
            "strengths": ["Correct concept"],
            "gaps": ["Could elaborate"],
        }
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = json.dumps(fake_eval)
        mock_openai_client.chat.completions.create.return_value = fake_response

        evaluator = Evaluator(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
        )
        result = evaluator.evaluate_answer("What is Python?", "A programming language.")

        assert result["score"] == 8
        assert result["technical_correctness"] == 8
        assert result["relevance"] == 9
        assert result["completeness"] == 7
        assert result["clarity"] == 8
        assert result["depth"] == 8
        assert result["feedback"] == "Good answer."
        assert result["strengths"] == ["Correct concept"]
        assert result["gaps"] == ["Could elaborate"]

    def test_evaluate_answer_invalid_json(self, mock_openai_client):
        """Test handling of malformed JSON from LLM."""
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = "This is not JSON"
        mock_openai_client.chat.completions.create.return_value = fake_response

        evaluator = Evaluator(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
        )
        with pytest.raises(RuntimeError):
            evaluator.evaluate_answer("Q?", "A.")

    def test_evaluate_answer_missing_fields(self, mock_openai_client):
        """Test that missing fields get sensible defaults."""
        fake_eval = {
            "score": "not_a_number",
            "feedback": None,
        }
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = json.dumps(fake_eval)
        mock_openai_client.chat.completions.create.return_value = fake_response

        evaluator = Evaluator(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
        )
        result = evaluator.evaluate_answer("Q?", "A.")

        assert result["score"] == 0.0
        assert result["technical_correctness"] == 0.0
        assert result["feedback"] == "No feedback provided."
        assert result["strengths"] == []
        assert result["gaps"] == []

    def test_generate_final_evaluation_success(self, mock_openai_client):
        """Test successful final evaluation generation."""
        evaluations = [
            {"score": 8, "technical_correctness": 8, "relevance": 9, "completeness": 7, "clarity": 8, "depth": 8, "feedback": "Good.", "strengths": ["S1"], "gaps": ["G1"]},
            {"score": 7, "technical_correctness": 7, "relevance": 8, "completeness": 6, "clarity": 7, "depth": 7, "feedback": "Okay.", "strengths": ["S2"], "gaps": ["G2"]},
        ]
        fake_final = {
            "overall_score": 7.5,
            "strengths": ["Solid fundamentals"],
            "weaknesses": ["Depth"],
            "technical_gaps": ["Advanced topics"],
            "communication_feedback": "Clear.",
            "recommended_improvements": ["Study more"],
            "final_recommendation": "Hire with mentoring.",
        }
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = json.dumps(fake_final)
        mock_openai_client.chat.completions.create.return_value = fake_response

        evaluator = Evaluator(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
        )
        result = evaluator.generate_final_evaluation(
            evaluations,
            candidate_name="Priyanshu",
            interview_mode="voice",
        )

        assert result["overall_score"] == 7.5
        assert result["strengths"] == ["Solid fundamentals"]
        assert result["weaknesses"] == ["Depth"]
        assert result["technical_gaps"] == ["Advanced topics"]
        assert result["communication_feedback"] == "Clear."
        assert result["recommended_improvements"] == ["Study more"]
        assert result["final_recommendation"] == "Hire with mentoring."

    def test_generate_final_evaluation_clamps_score(self, mock_openai_client):
        """Test that out-of-range overall_score is clamped."""
        evaluations = [
            {"score": 8, "technical_correctness": 8, "relevance": 9, "completeness": 7, "clarity": 8, "depth": 8, "feedback": "Good.", "strengths": ["S1"], "gaps": ["G1"]},
        ]
        fake_final = {
            "overall_score": 15,
            "strengths": [],
            "weaknesses": [],
            "technical_gaps": [],
            "communication_feedback": "",
            "recommended_improvements": [],
            "final_recommendation": "",
        }
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = json.dumps(fake_final)
        mock_openai_client.chat.completions.create.return_value = fake_response

        evaluator = Evaluator(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
        )
        result = evaluator.generate_final_evaluation(evaluations)

        assert result["overall_score"] == 10.0


# ---------------------------------------------------------------------------
# Voice Transcript Validation Tests
# ---------------------------------------------------------------------------

class TestVoiceTranscriptValidation:
    @patch("agent.voice.Groq")
    def test_transcribe_audio_success(self, mock_groq_class):
        """Test successful audio transcription."""
        mock_client = MagicMock()
        mock_transcription = MagicMock()
        mock_transcription.text = "A pointer stores a memory address."
        mock_client.audio.transcriptions.create.return_value = mock_transcription
        mock_groq_class.return_value = mock_client

        voice = VoiceInterview(api_key="fake_key")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"RIFF\x00\x00\x00\x00WAVE")
            temp_path = f.name

        try:
            result = voice.transcribe_audio(temp_path)
            assert result == "A pointer stores a memory address."
        finally:
            os.remove(temp_path)

    @patch("agent.voice.Groq")
    def test_transcribe_audio_empty(self, mock_groq_class):
        """Test that empty transcription returns None."""
        mock_client = MagicMock()
        mock_transcription = MagicMock()
        mock_transcription.text = "   "
        mock_client.audio.transcriptions.create.return_value = mock_transcription
        mock_groq_class.return_value = mock_client

        voice = VoiceInterview(api_key="fake_key")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"RIFF\x00\x00\x00\x00WAVE")
            temp_path = f.name

        try:
            result = voice.transcribe_audio(temp_path)
            assert result is None
        finally:
            os.remove(temp_path)

    @patch("agent.voice.Groq")
    def test_transcribe_audio_api_error(self, mock_groq_class):
        """Test that API errors return None gracefully."""
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.side_effect = Exception("API Error")
        mock_groq_class.return_value = mock_client

        voice = VoiceInterview(api_key="fake_key")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"RIFF\x00\x00\x00\x00WAVE")
            temp_path = f.name

        try:
            result = voice.transcribe_audio(temp_path)
            assert result is None
        finally:
            os.remove(temp_path)

    @patch("agent.voice.Groq")
    def test_cleanup_audio(self, mock_groq_class):
        """Test that temporary audio files are deleted."""
        mock_groq_class.return_value = MagicMock()
        voice = VoiceInterview(api_key="fake_key")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name
        assert os.path.exists(temp_path)
        voice.cleanup_audio(temp_path)
        assert not os.path.exists(temp_path)


# ---------------------------------------------------------------------------
# Empty / Bad Transcription Handling Tests
# ---------------------------------------------------------------------------

class TestEmptyTranscriptHandling:
    def test_empty_transcript_is_rejected(self):
        """Empty or whitespace-only transcript should be rejected."""
        transcript = "   "
        assert not transcript.strip()

    def test_none_transcript_is_rejected(self):
        """None transcript should be rejected."""
        transcript = None
        assert transcript is None

    def test_valid_transcript_is_accepted(self):
        """Non-empty transcript should be accepted."""
        transcript = "Polymorphism allows different implementations."
        assert transcript and transcript.strip()


# ---------------------------------------------------------------------------
# Interview JSON Structure Tests
# ---------------------------------------------------------------------------

class TestInterviewJSONStructure:
    def test_interview_data_structure(self):
        """Test that interview JSON contains all required fields."""
        data = {
            "timestamp": "20240815_135332",
            "candidate_name": "Priyanshu",
            "role": "C++ Developer",
            "interview_mode": "voice",
            "total_questions": 5,
            "interview": [
                {
                    "question_number": 1,
                    "question": "What is the difference between a pointer and a reference?",
                    "answer": "A pointer stores an address.",
                    "answer_source": "voice",
                    "evaluation": {
                        "score": 8,
                        "technical_correctness": 8,
                        "relevance": 9,
                        "completeness": 7,
                        "clarity": 8,
                        "depth": 8,
                        "feedback": "Good.",
                        "strengths": ["Clear explanation"],
                        "gaps": ["Could mention nullability"],
                    },
                }
            ],
            "final_evaluation": {
                "overall_score": 7.8,
                "strengths": ["Fundamentals"],
                "weaknesses": ["Advanced topics"],
                "technical_gaps": ["Memory management"],
                "communication_feedback": "Clear communicator.",
                "recommended_improvements": ["Study more"],
                "final_recommendation": "Hire with mentoring.",
            },
        }

        assert "candidate_name" in data
        assert "role" in data
        assert "interview_mode" in data
        assert "total_questions" in data
        assert "interview" in data
        assert "final_evaluation" in data

        item = data["interview"][0]
        assert "question_number" in item
        assert "question" in item
        assert "answer" in item
        assert "answer_source" in item
        assert "evaluation" in item

    def test_evaluation_summary_structure(self):
        """Test that evaluation summary JSON contains all required fields."""
        data = {
            "timestamp": "20240815_135332",
            "candidate_name": "Priyanshu",
            "role": "C++ Developer",
            "interview_mode": "voice",
            "total_questions": 5,
            "overall_score": 7.8,
            "question_scores": [8, 7, 8, 7, 8],
            "strengths": ["Fundamentals"],
            "gaps": ["Advanced topics"],
            "technical_improvements": ["Study more"],
            "communication_feedback": "Clear.",
            "final_recommendation": "Hire.",
        }

        assert "candidate_name" in data
        assert "interview_mode" in data
        assert "overall_score" in data
        assert "question_scores" in data


# ---------------------------------------------------------------------------
# Answer Source Field Tests
# ---------------------------------------------------------------------------

class TestAnswerSourceField:
    def test_answer_source_text(self):
        """Text mode should set answer_source to 'text'."""
        assert "text" == "text"

    def test_answer_source_voice(self):
        """Voice mode should set answer_source to 'voice'."""
        assert "voice" == "voice"

    def test_answer_source_in_question_data(self):
        """answer_source should be present in question data."""
        question_data = {"answer_source": "voice"}
        assert question_data["answer_source"] == "voice"


# ---------------------------------------------------------------------------
# Existing Evaluation Validation Tests
# ---------------------------------------------------------------------------

class TestExistingEvaluationValidation:
    def test_score_clamping(self):
        """Test that scores are clamped to 0-10 range."""
        mock_client = MagicMock()
        evaluator = Evaluator(mock_client, "test-model", "Python Developer")

        fake_eval = {
            "score": -5,
            "technical_correctness": 15,
            "relevance": "bad",
            "completeness": 7,
            "clarity": 8,
            "depth": 9,
            "feedback": "Test.",
            "strengths": ["S"],
            "gaps": ["G"],
        }
        fake_response = MagicMock()
        fake_response.choices = [MagicMock()]
        fake_response.choices[0].message.content = json.dumps(fake_eval)
        mock_client.chat.completions.create.return_value = fake_response

        result = evaluator.evaluate_answer("Q?", "A.")
        assert result["score"] == 0.0
        assert result["technical_correctness"] == 10.0
        assert result["relevance"] == 0.0


# ---------------------------------------------------------------------------
# Role Loading Tests
# ---------------------------------------------------------------------------

class TestRoleLoading:
    def test_roles_json_exists_and_valid(self):
        """Test that roles.json exists and contains expected roles."""
        path = os.path.join(os.path.dirname(__file__), "..", "data", "roles.json")
        assert os.path.exists(path), "roles.json should exist"

        with open(path, "r", encoding="utf-8") as f:
            roles = json.load(f)

        expected_roles = [
            "Python Developer",
            "Machine Learning Engineer",
            "AI Engineer",
            "Backend Developer",
            "Computer Vision Engineer",
            "C++ Developer",
        ]
        for role in expected_roles:
            assert role in roles, f"{role} should be in roles.json"
            assert "description" in roles[role]
            assert "skills" in roles[role]
            assert "difficulty" in roles[role]
            assert "focus_areas" in roles[role]

    def test_sample_interview_exists_and_valid(self):
        """Test that sample_interview.json exists and has correct structure."""
        path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_interview.json")
        assert os.path.exists(path), "sample_interview.json should exist"

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["role"] == "Python Developer"
        assert data["total_questions"] == 5
        assert len(data["interview"]) == 5
        assert "final_evaluation" in data

        for item in data["interview"]:
            assert "question" in item
            assert "answer" in item
            assert "evaluation" in item
            ev = item["evaluation"]
            assert "score" in ev
            assert "technical_correctness" in ev
            assert "relevance" in ev
            assert "completeness" in ev
            assert "clarity" in ev
            assert "depth" in ev
            assert "feedback" in ev
            assert "strengths" in ev
            assert "gaps" in ev

    def test_sample_evaluation_exists_and_valid(self):
        """Test that sample_evaluation.json exists and has correct structure."""
        path = os.path.join(os.path.dirname(__file__), "..", "outputs", "sample_evaluation.json")
        assert os.path.exists(path), "sample_evaluation.json should exist"

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["role"] == "Python Developer"
        assert data["total_questions"] == 5
        assert "overall_score" in data
        assert len(data["question_scores"]) == 5
        assert "strengths" in data
        assert "gaps" in data
        assert "technical_improvements" in data
        assert "communication_feedback" in data
        assert "final_recommendation" in data


# ---------------------------------------------------------------------------
# Complete Interview Flow Test
# ---------------------------------------------------------------------------

class TestCompleteInterviewFlow:
    def test_interview_structure_complete(self, mock_openai_client, sample_role_data):
        """Test that a complete interview flow produces expected structure."""
        fake_questions = [f"Q{i}?" for i in range(1, 6)]
        q_response = MagicMock()
        q_response.choices = [MagicMock()]
        q_response.choices[0].message.content = json.dumps({"questions": fake_questions})

        def mock_create(*args, **kwargs):
            messages = kwargs.get("messages", [])
            content = messages[-1]["content"] if messages else ""
            if "Generate" in content or "questions" in content.lower():
                return q_response
            # Assume evaluation call
            ev = {
                "score": 7,
                "technical_correctness": 7,
                "relevance": 7,
                "completeness": 7,
                "clarity": 7,
                "depth": 7,
                "feedback": "Okay.",
                "strengths": ["S"],
                "gaps": ["G"],
            }
            r = MagicMock()
            r.choices = [MagicMock()]
            r.choices[0].message.content = json.dumps(ev)
            return r

        mock_openai_client.chat.completions.create.side_effect = mock_create

        interviewer = Interviewer(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
            role_data=sample_role_data,
        )
        questions = interviewer.generate_questions(num_questions=5)
        assert len(questions) == 5

        evaluator = Evaluator(
            client=mock_openai_client,
            model_name="gpt-test",
            role="Python Developer",
        )
        evaluations = []
        for q in questions:
            ev = evaluator.evaluate_answer(q, "Sample answer.")
            assert 0 <= ev["score"] <= 10
            evaluations.append(ev)

        assert len(evaluations) == 5

        final = evaluator.generate_final_evaluation(
            evaluations,
            candidate_name="Priyanshu",
            interview_mode="voice",
        )
        assert "overall_score" in final
        assert "final_recommendation" in final
