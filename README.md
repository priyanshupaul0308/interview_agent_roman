# AI Mock Interview Agent

An AI-powered mock interview agent built for the **Rooman Technologies —
Junior AI Research Associate 24-Hour AI Agent Challenge**. It generates
role-specific interview questions, conducts a structured Q&A session,
scores each candidate answer using a real LLM, and produces a final
evaluation summary with strengths, gaps, and recommendations.

## Project Overview

The agent runs entirely from the command line. Given a job role (e.g.
"Python Developer"), it uses a real LLM API to:

1. Generate at least 5 diverse, role-specific interview questions.
2. Ask each question and accept the candidate's typed answer.
3. Score every answer (technical correctness, relevance, completeness,
   clarity, depth) and provide feedback, strengths, and gaps.
4. Produce a final, whole-interview evaluation with an overall score,
   strengths, weaknesses, technical gaps, communication feedback,
   recommended improvements, and a final recommendation.
5. Save the complete transcript and evaluation as JSON files.

## Features

- Role-specific question generation via a real LLM (no hardcoded question banks).
- Structured, validated JSON scoring for every answer (0-10 scale across 5 dimensions).
- Final evaluation summary synthesized from the entire interview, not just the last answer.
- Clear separation between question generation (`Interviewer`) and scoring (`Evaluator`).
- Friendly error handling for a missing API key or a failed API call.
- Saved transcript (`outputs/interview_<timestamp>.json`) and evaluation
  (`outputs/evaluation_<timestamp>.json`) for every completed interview.
- Unit tests that mock the LLM, so the test suite runs without a real API key.

## Architecture

```text
User
  |
Select Job Role
  |
Load Role Information (data/roles.json)
  |
Interviewer  -->  LLM  -->  Generate Questions
  |
Ask Question  -->  Candidate Answer
  |
Evaluator  -->  LLM  -->  Score + Feedback
  |
Store Result
  |
Repeat for 5+ Questions
  |
Evaluator  -->  LLM  -->  Final Evaluation
  |
Save Transcript + Evaluation (outputs/)
```

### Components

- **`main.py`** — CLI entry point. Loads configuration, drives the
  interview loop, displays results, and saves output files.
- **`agent/interviewer.py`** — `Interviewer` class. Generates role-specific
  questions via the LLM. Does not evaluate answers.
- **`agent/evaluator.py`** — `Evaluator` class. Scores individual answers
  and generates the final evaluation. Does not generate questions.
- **`agent/prompts.py`** — All LLM prompt templates in one place.
- **`agent/utils.py`** — Shared helper for safely parsing JSON out of raw
  LLM text (handles markdown code fences, stray text, etc.).
- **`data/roles.json`** — Catalogue of supported roles (description,
  skills, difficulty, focus areas).

## Installation

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

## API Configuration

Copy the example file and fill in your own key:

```bash
cp .env.example .env
```

Then edit `.env`:

```env
OPENAI_API_KEY=YOUR_API_KEY
MODEL_NAME=YOUR_MODEL_NAME
```

`MODEL_NAME` can be any chat-completion-compatible model your key has
access to (e.g. `gpt-4o-mini`, `gpt-4o`). Never place a real API key in
this README or commit your `.env` file — it is already listed in
`.gitignore`.

## Run

```bash
python main.py
```

You will be prompted for a job role, then asked 5 questions one at a
time. After each answer, you'll see the score breakdown and feedback.
At the end, a final evaluation is displayed and saved.

## Test

```bash
pytest
```

All tests mock the LLM client, so they run without a real API key or
network access. They cover role loading, invalid role handling,
question-generation structure, answer/final evaluation structure, and
score validation/clamping.

## Sample Output

```text
========================================
        AI MOCK INTERVIEW AGENT
========================================

Available roles:
  - Python Developer
  - Machine Learning Engineer
  - AI Engineer
  - Backend Developer
  - Computer Vision Engineer
  - C++ Developer

Enter the job role: Python Developer

Generating 5 interview questions for 'Python Developer'...

Question 1/5:
What is the difference between a list and a tuple in Python?

Your answer: Lists are mutable, tuples are immutable...

Score: 8/10
Technical Correctness: 8/10
Relevance: 9/10
Completeness: 7/10
Clarity: 8/10
Depth: 7/10

Feedback:
Correctly identifies mutability as the core difference...

Strengths:
  - Correctly explained mutability as the key distinction

Gaps:
  - Did not mention hashability or performance differences

----------------------------------------
...

========================================
          FINAL EVALUATION
========================================

Overall Score: 7.8/10

Strengths:
  - Strong grasp of core Python fundamentals
  ...

Transcript saved to: outputs/interview_20260815_101500.json
Evaluation saved to: outputs/evaluation_20260815_101500.json
```

A full pre-generated example is available at
[`data/sample_interview.json`](data/sample_interview.json) and
[`outputs/sample_evaluation.json`](outputs/sample_evaluation.json).

## Design Decisions

- **Simple architecture**: this is a 24-hour challenge, so the project
  favors a small, readable CLI over unnecessary layers. `Interviewer` and
  `Evaluator` are deliberately separate and single-purpose.
- **Real LLM calls throughout**: question generation, per-answer scoring,
  and the final evaluation all go through the LLM API — none of these are
  hardcoded in the actual application. Only the test suite mocks the LLM.
- **Configurable model**: the model name lives in `.env`
  (`MODEL_NAME=...`), never hardcoded in source, so it can be swapped
  without touching Python code.
- **Structured JSON output**: every LLM call is prompted to return JSON
  only, which is then parsed and validated (`agent/utils.py`,
  `Evaluator._validate_*`) before being trusted — malformed JSON triggers
  one retry, then a clear error rather than silently continuing with bad
  data.

## Tradeoffs

- **Why an LLM is used**: question generation and answer evaluation both
  require judgment (technical accuracy, relevance, depth) that a static
  rules engine can't reasonably provide — an LLM is the right tool.
- **Why CLI was chosen**: the challenge explicitly treats a UI as
  optional. A CLI is faster to build reliably in 24 hours and keeps the
  focus on the agent logic rather than frontend work.
- **Why no database is needed**: a single mock interview is a
  self-contained session; JSON files in `outputs/` are sufficient for
  persistence and are easy to inspect, diff, and share.
- **How structured output is handled**: prompts explicitly request JSON
  and forbid markdown fences, but the parser (`extract_json`) still
  defensively strips fences and locates the JSON block, since LLMs don't
  always follow formatting instructions perfectly.
- **Why unnecessary frameworks were avoided**: LangChain/LangGraph would
  add abstraction without adding capability for a single-agent, linear
  workflow like this one — direct API calls are more transparent and
  easier to debug within a 24-hour timeframe.

## Limitations

- Question quality and evaluation consistency depend on the underlying
  LLM's capabilities; smaller/cheaper models may produce less precise
  scoring than larger ones.
- The agent does not currently support follow-up/adaptive questioning
  based on a candidate's previous answers — each question is generated
  up front as a fixed batch.
- There is no persistent history across separate interview sessions
  (e.g. tracking a candidate's improvement over time).
- Answer evaluation is single-turn; it does not allow the candidate to
  revise an answer after seeing feedback.

## Future Improvements

- Adaptive follow-up questions based on the strength/weakness of prior answers.
- A lightweight web UI on top of the same `Interviewer`/`Evaluator` classes.
- Support for voice input/output for a more realistic interview simulation.
- Multi-role or panel-style interviews combining several focus areas.
- Aggregate analytics across multiple saved interviews for a given candidate.
#   i n t e r v i e w _ a g e n t _ a s s e s s m e n t  
 #   i n t e r v i e w _ a g e n t _ a s s e s s m e n t  
 