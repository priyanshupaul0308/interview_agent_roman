"""Main entry point for the AI Mock Interview Agent."""

import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from openai import OpenAI, APIError

from agent.interviewer import Interviewer
from agent.evaluator import Evaluator
from agent.voice import VoiceInterview


def load_env() -> Tuple[str, str, str | None, str]:
    """Load and validate environment variables.

    Returns:
        Tuple of (api_key, model_name, base_url, stt_model).

    Exits:
        With code 1 if OPENAI_API_KEY is missing.
    """
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model_name = os.getenv("MODEL_NAME", "openai/gpt-oss-120b").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    stt_model = os.getenv("STT_MODEL", "whisper-large-v3-turbo").strip()

    if not api_key:
        print("\nERROR: OPENAI_API_KEY is not configured.")
        print("\nPlease create a .env file and add your API key.")
        print("Example:")
        print('  OPENAI_API_KEY=your_api_key_here')
        print('  OPENAI_BASE_URL=https://api.groq.com/openai/v1')
        print('  MODEL_NAME=openai/gpt-oss-120b')
        print('  STT_MODEL=whisper-large-v3-turbo')
        sys.exit(1)

    return api_key, model_name, base_url, stt_model


def load_roles(path: str = "data/roles.json") -> Dict[str, Any]:
    """Load role catalogue from JSON file.

    Args:
        path: Path to roles.json.

    Returns:
        Dictionary mapping role names to role data.

    Exits:
        With code 1 if the file cannot be loaded.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"\nERROR: Role data file not found: {path}")
        sys.exit(1)
    except json.JSONDecodeError as exc:
        print(f"\nERROR: Invalid JSON in {path}: {exc}")
        sys.exit(1)


def display_banner() -> None:
    """Display the application banner."""
    print("=" * 40)
    print("        AI MOCK INTERVIEW AGENT")
    print("=" * 40)
    print()


def get_candidate_name() -> str:
    """Prompt for and validate candidate name."""
    while True:
        name = input("Please enter your name:\n> ").strip()
        if name:
            return name
        print("Name cannot be empty. Please enter your name.")


def get_question_count() -> int:
    """Prompt for and validate number of questions (5-20)."""
    while True:
        count_str = input(
            "How many interview questions do you want?\nEnter number of questions:\n> "
        ).strip()
        try:
            count = int(count_str)
            if count < 5:
                print("\nThe interview must contain at least 5 questions.")
                print("Please enter a number between 5 and 20.")
            elif count > 20:
                print("\nPlease enter a number between 5 and 20.")
            else:
                return count
        except ValueError:
            print("\nPlease enter a valid number between 5 and 20.")


def get_interview_mode() -> str:
    """Prompt for interview mode (text or voice)."""
    while True:
        print("\nSelect interview mode:")
        print("1. Text Interview")
        print("2. Voice Interview")
        choice = input("\nEnter choice:\n> ").strip()
        if choice == "1":
            return "text"
        elif choice == "2":
            return "voice"
        else:
            print("\nInvalid choice. Please enter 1 or 2.")


def display_available_roles(roles: Dict[str, Any]) -> None:
    """Display available roles to the user."""
    print("Available roles:")
    for idx, role in enumerate(roles.keys(), start=1):
        print(f"  {idx}. {role}")
    print()


def get_role_input(roles: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Prompt user for a job role and return role data.

    Args:
        roles: Loaded roles dictionary.

    Returns:
        Tuple of (role_name, role_data).
    """
    while True:
        role_input = input("Enter the job role:\n> ").strip()
        if not role_input:
            print("Role cannot be empty. Please try again.\n")
            continue

        # Exact match
        if role_input in roles:
            return role_input, roles[role_input]

        # Case-insensitive match
        for key in roles:
            if key.lower() == role_input.lower():
                return key, roles[key]

        # Free-form role not in catalogue — use default data
        print(f"\nRole '{role_input}' not found in catalogue.")
        display_available_roles(roles)
        print("Using generic role data. Continue? (y/n)")
        confirm = input("> ").strip().lower()
        if confirm in ("y", "yes"):
            default_data = {
                "description": f"{role_input} position.",
                "skills": [],
                "difficulty": "Fresher",
                "focus_areas": [],
            }
            return role_input, default_data


def get_candidate_answer(question_num: int, total: int, question: str) -> str:
    """Prompt candidate for a typed answer.

    Args:
        question_num: Current question number.
        total: Total number of questions.
        question: The question text.

    Returns:
        Candidate's answer.
    """
    print(f"\nQuestion {question_num}/{total}:")
    print(question)
    print()
    answer = input("Your answer: ").strip()
    while not answer:
        print("Answer cannot be empty. Please provide a response.")
        answer = input("Your answer: ").strip()
    return answer


def get_voice_answer(voice: VoiceInterview) -> Tuple[str, str]:
    """Get spoken answer from candidate via microphone.

    Args:
        voice: VoiceInterview instance.

    Returns:
        Tuple of (answer_text, answer_source) where source is "voice" or "text".
    """
    for attempt in range(1, 4):  # Max 3 attempts
        print("\nPress ENTER to start recording...")
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            return "", "text"

        audio_path = voice.record_audio()
        if not audio_path:
            print("\nRecording failed.")
            if attempt < 3:
                print(f"Retry {attempt}/3.")
            continue

        print("\nTranscribing...")
        transcript = voice.transcribe_audio(audio_path)
        voice.cleanup_audio(audio_path)

        if not transcript:
            print("\nI couldn't understand the recording.")
            if attempt < 3:
                print(f"Please try again. (Attempt {attempt}/3)")
            continue

        # Display transcription and ask for confirmation
        print("\n" + "=" * 40)
        print("          TRANSCRIPTION")
        print("=" * 40)
        print("\nYou said:\n")
        print(f'"{transcript}"')
        print("\n" + "=" * 40)

        while True:
            print("\nIs this transcription correct?")
            print("1. Yes")
            print("2. Record again")
            choice = input("\nChoice:\n> ").strip()
            if choice == "1":
                return transcript, "voice"
            elif choice == "2":
                break
            else:
                print("Invalid choice. Please enter 1 or 2.")

    # All 3 attempts exhausted — offer text fallback
    return _offer_text_fallback(voice)


def _offer_text_fallback(voice: VoiceInterview) -> Tuple[str, str]:
    """Offer to switch to text input after voice failures.

    Args:
        voice: VoiceInterview instance (for recursive retry).

    Returns:
        Tuple of (answer_text, answer_source).
    """
    print("\nVoice input is having issues.")
    print("Would you like to switch to text input?")
    print("1. Yes")
    print("2. Retry voice")
    choice = input("\n> ").strip()
    if choice == "1":
        print("\nSwitching to text input.")
        answer = input("Your answer: ").strip()
        while not answer:
            print("Answer cannot be empty. Please provide a response.")
            answer = input("Your answer: ").strip()
        return answer, "text"
    elif choice == "2":
        return get_voice_answer(voice)
    else:
        print("Invalid choice. Switching to text input.")
        answer = input("Your answer: ").strip()
        while not answer:
            print("Answer cannot be empty. Please provide a response.")
            answer = input("Your answer: ").strip()
        return answer, "text"


def display_evaluation(evaluation: Dict[str, Any]) -> None:
    """Display a single answer evaluation to the user.

    Args:
        evaluation: Evaluation dictionary.
    """
    print(f"\nScore: {evaluation['score']}/10")
    print(f"Technical Correctness: {evaluation['technical_correctness']}/10")
    print(f"Relevance: {evaluation['relevance']}/10")
    print(f"Completeness: {evaluation['completeness']}/10")
    print(f"Clarity: {evaluation['clarity']}/10")
    print(f"Depth: {evaluation['depth']}/10")
    print()
    print("Feedback:")
    print(evaluation["feedback"])
    print()
    print("Strengths:")
    for s in evaluation["strengths"]:
        print(f"  - {s}")
    print()
    print("Gaps:")
    for g in evaluation["gaps"]:
        print(f"  - {g}")
    print("-" * 40)


def display_final_evaluation(
    final: Dict[str, Any],
    candidate_name: str = "",
    interview_mode: str = "text",
    role: str = "",
    num_questions: int = 0,
) -> None:
    """Display the final evaluation summary.

    Args:
        final: Final evaluation dictionary.
        candidate_name: Name of the candidate.
        interview_mode: "text" or "voice".
        role: Job role.
        num_questions: Number of questions asked.
    """
    print()
    print("=" * 40)
    print("          FINAL EVALUATION")
    print("=" * 40)
    print()
    if candidate_name:
        print(f"Candidate: {candidate_name}")
    if role:
        print(f"Role: {role}")
    print(f"Interview Mode: {interview_mode.capitalize()}")
    if num_questions:
        print(f"Questions: {num_questions}")
    print(f"\nOverall Score: {final['overall_score']}/10")
    print()
    print("Strengths:")
    for s in final["strengths"]:
        print(f"  - {s}")
    print()
    print("Weaknesses:")
    for w in final["weaknesses"]:
        print(f"  - {w}")
    print()
    print("Technical Gaps:")
    for g in final["technical_gaps"]:
        print(f"  - {g}")
    print()
    print("Communication Feedback:")
    print(final["communication_feedback"])
    print()
    print("Recommended Improvements:")
    for r in final["recommended_improvements"]:
        print(f"  - {r}")
    print()
    print("Final Recommendation:")
    print(final["final_recommendation"])
    print()
    print("=" * 40)


def save_transcript(
    role: str,
    questions: List[str],
    answers: List[str],
    answer_sources: List[str],
    evaluations: List[Dict[str, Any]],
    final_evaluation: Dict[str, Any],
    timestamp: str,
    candidate_name: str = "",
    interview_mode: str = "text",
) -> str:
    """Save the complete interview transcript to JSON.

    Args:
        role: Job role.
        questions: List of questions.
        answers: List of answers.
        answer_sources: List of answer sources ("text" or "voice").
        evaluations: List of per-question evaluations.
        final_evaluation: Final evaluation dictionary.
        timestamp: ISO timestamp string.
        candidate_name: Name of the candidate.
        interview_mode: Interview mode.

    Returns:
        Path to the saved file.
    """
    os.makedirs("outputs", exist_ok=True)
    transcript = {
        "timestamp": timestamp,
        "candidate_name": candidate_name,
        "role": role,
        "interview_mode": interview_mode,
        "total_questions": len(questions),
        "interview": [],
        "final_evaluation": final_evaluation,
    }

    for idx, (q, a, src, ev) in enumerate(
        zip(questions, answers, answer_sources, evaluations), start=1
    ):
        transcript["interview"].append({
            "question_number": idx,
            "question": q,
            "answer": a,
            "answer_source": src,
            "evaluation": ev,
        })

    path = f"outputs/interview_{timestamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, indent=2, ensure_ascii=False)

    return path


def save_evaluation_summary(
    role: str,
    evaluations: List[Dict[str, Any]],
    final_evaluation: Dict[str, Any],
    timestamp: str,
    candidate_name: str = "",
    interview_mode: str = "text",
) -> str:
    """Save a concise evaluation summary to JSON.

    Args:
        role: Job role.
        evaluations: List of per-question evaluations.
        final_evaluation: Final evaluation dictionary.
        timestamp: ISO timestamp string.
        candidate_name: Name of the candidate.
        interview_mode: Interview mode.

    Returns:
        Path to the saved file.
    """
    os.makedirs("outputs", exist_ok=True)
    summary = {
        "timestamp": timestamp,
        "candidate_name": candidate_name,
        "role": role,
        "interview_mode": interview_mode,
        "total_questions": len(evaluations),
        "overall_score": final_evaluation["overall_score"],
        "question_scores": [ev["score"] for ev in evaluations],
        "strengths": final_evaluation["strengths"],
        "gaps": final_evaluation["technical_gaps"],
        "technical_improvements": final_evaluation["recommended_improvements"],
        "communication_feedback": final_evaluation["communication_feedback"],
        "final_recommendation": final_evaluation["final_recommendation"],
    }

    path = f"outputs/evaluation_{timestamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return path


def main() -> None:
    """Run the AI Mock Interview Agent."""
    display_banner()
    print("Welcome!\n")

    api_key, model_name, base_url, stt_model = load_env()
    client = OpenAI(api_key=api_key, base_url=base_url)

    # --- New startup flow ---
    candidate_name = get_candidate_name()

    roles = load_roles()
    display_available_roles(roles)
    role, role_data = get_role_input(roles)

    num_questions = get_question_count()
    interview_mode = get_interview_mode()
    # ------------------------

    print(f"\nStarting mock interview for: {role}")
    print(f"Difficulty: {role_data.get('difficulty', 'Fresher')}")
    print("=" * 40)

    interviewer = Interviewer(client, model_name, role, role_data)
    evaluator = Evaluator(client, model_name, role)

    # Initialize voice handler if needed
    voice = None
    if interview_mode == "voice":
        voice = VoiceInterview(api_key=api_key, stt_model=stt_model)

    # Generate questions
    try:
        questions = interviewer.generate_questions(num_questions=num_questions)
    except RuntimeError as exc:
        print(f"\nERROR: Unable to generate interview questions.")
        print(str(exc))
        print("\nPlease check your API key, model name, internet connection,")
        print("and API availability.")
        sys.exit(1)
    except APIError as exc:
        print(f"\nERROR: Unable to contact the LLM API.")
        print("Please check your API key, model name, internet connection,")
        print("and API availability.")
        sys.exit(1)

    answers: List[str] = []
    answer_sources: List[str] = []
    evaluations: List[Dict[str, Any]] = []

    for idx, question in enumerate(questions, start=1):
        print(f"\nQuestion {idx}/{len(questions)}:")
        print(question)
        print()

        if interview_mode == "voice" and voice is not None:
            answer, source = get_voice_answer(voice)
        else:
            answer = get_candidate_answer(idx, len(questions), question)
            source = "text"

        answers.append(answer)
        answer_sources.append(source)

        try:
            evaluation = evaluator.evaluate_answer(question, answer)
        except RuntimeError as exc:
            print(f"\nERROR: Unable to evaluate answer for question {idx}.")
            print(str(exc))
            print("\nPlease check your API key, model name, internet connection,")
            print("and API availability.")
            sys.exit(1)
        except APIError:
            print(f"\nERROR: Unable to contact the LLM API.")
            print("Please check your API key, model name, internet connection,")
            print("and API availability.")
            sys.exit(1)

        evaluations.append(evaluation)
        display_evaluation(evaluation)

    # Generate final evaluation
    try:
        final_evaluation = evaluator.generate_final_evaluation(
            evaluations,
            candidate_name=candidate_name,
            interview_mode=interview_mode,
        )
    except RuntimeError as exc:
        print(f"\nERROR: Unable to generate final evaluation.")
        print(str(exc))
        print("\nPlease check your API key, model name, internet connection,")
        print("and API availability.")
        sys.exit(1)
    except APIError:
        print(f"\nERROR: Unable to contact the LLM API.")
        print("Please check your API key, model name, internet connection,")
        print("and API availability.")
        sys.exit(1)

    display_final_evaluation(
        final_evaluation,
        candidate_name=candidate_name,
        interview_mode=interview_mode,
        role=role,
        num_questions=num_questions,
    )

    # Save outputs
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    transcript_path = save_transcript(
        role,
        questions,
        answers,
        answer_sources,
        evaluations,
        final_evaluation,
        timestamp,
        candidate_name=candidate_name,
        interview_mode=interview_mode,
    )
    eval_path = save_evaluation_summary(
        role,
        evaluations,
        final_evaluation,
        timestamp,
        candidate_name=candidate_name,
        interview_mode=interview_mode,
    )

    print(f"\nInterview transcript saved to: {transcript_path}")
    print(f"Evaluation summary saved to: {eval_path}")
    print("\nThank you for using the AI Mock Interview Agent!")


if __name__ == "__main__":
    main()
