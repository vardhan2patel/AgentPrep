"""
The 5 specialized nodes in the workflow:

  1. analyze_input        - synthesizes the JD + candidate background
  2. classify_project      - router: decides ai_based / web_based / enterprise_based
  3. architect_node         - ONE of three variants, chosen by conditional routing:
                               ai_architect / web_architect / enterprise_architect
  4. generate_questions    - produces tailored interview questions
  5. compile_report        - assembles everything into the final markdown report

Each node takes the shared InterviewPrepState, calls the LLM with a focused
prompt, and returns only the fields it updates (LangGraph merges these back
into state).
"""

from langchain_core.messages import SystemMessage, HumanMessage

from .state import InterviewPrepState


# ---------------------------------------------------------------------------
# Node 1: Analyze Input
# ---------------------------------------------------------------------------
def make_analyze_input_node(llm):
    def analyze_input(state: InterviewPrepState) -> dict:
        prompt = [
            SystemMessage(content=(
                "You are an interview-prep analyst. Read the job description and "
                "candidate resume. Respond in this exact format:\n"
                "ROLE_SUMMARY: <2-3 sentences on what the role needs>\n"
                "CANDIDATE_SUMMARY: <2-3 sentences on candidate fit>\n"
                "SKILL_GAPS: <comma separated list of JD skills not clearly "
                "evidenced in the resume>"
            )),
            HumanMessage(content=(
                f"JOB DESCRIPTION:\n{state['job_description']}\n\n"
                f"CANDIDATE RESUME:\n{state['candidate_resume']}"
            )),
        ]
        raw = llm.invoke(prompt).content
        role_summary = _extract(raw, "ROLE_SUMMARY")
        candidate_summary = _extract(raw, "CANDIDATE_SUMMARY")
        skill_gaps_raw = _extract(raw, "SKILL_GAPS")
        skill_gaps = [s.strip() for s in skill_gaps_raw.split(",") if s.strip()]

        return {
            "role_summary": role_summary,
            "candidate_summary": candidate_summary,
            "skill_gaps": skill_gaps,
        }
    return analyze_input


# ---------------------------------------------------------------------------
# Node 2: Classify Project (router)
# ---------------------------------------------------------------------------
def make_classify_project_node(llm):
    def classify_project(state: InterviewPrepState) -> dict:
        prompt = [
            SystemMessage(content=(
                "Classify the primary project/role focus described in the job "
                "description into exactly one of: ai_based, web_based, "
                "enterprise_based. Respond in this exact format:\n"
                "PROJECT_TYPE: <one of ai_based | web_based | enterprise_based>\n"
                "REASON: <one sentence>"
            )),
            HumanMessage(content=state["job_description"]),
        ]
        raw = llm.invoke(prompt).content
        project_type = _extract(raw, "PROJECT_TYPE").strip().lower()
        if project_type not in ("ai_based", "web_based", "enterprise_based"):
            project_type = "web_based"  # safe default
        reason = _extract(raw, "REASON")

        return {
            "project_type": project_type,
            "classification_reason": reason,
        }
    return classify_project


def route_by_project_type(state: InterviewPrepState) -> str:
    """
    Conditional edge function. LangGraph calls this after classify_project
    and uses the returned string to pick which node runs next.
    """
    return state.get("project_type", "web_based")


# ---------------------------------------------------------------------------
# Node 3 (x3 variants): Architect agents
# ---------------------------------------------------------------------------
_ARCHITECT_FOCUS = {
    "ai_based": (
        "agent orchestration and state machines, prompt/context management, "
        "retrieval-augmented generation, vector stores and embeddings, "
        "LLM evaluation and tracing, handling model failures/hallucinations"
    ),
    "web_based": (
        "frontend/backend architecture, REST/GraphQL API design, database "
        "schema design, authentication, caching, deployment/CI-CD, scaling "
        "a web app under load"
    ),
    "enterprise_based": (
        "system integration across services, data governance and security, "
        "scalability and reliability at organizational scale, stakeholder "
        "requirements management, compliance considerations"
    ),
}


def make_architect_node(llm, project_type: str):
    focus_areas = _ARCHITECT_FOCUS[project_type]

    def architect(state: InterviewPrepState) -> dict:
        prompt = [
            SystemMessage(content=(
                f"You are a {project_type.replace('_', ' ')} systems architect "
                "coaching a candidate before an interview. Given the role "
                f"summary and candidate summary, write 3-5 bullet points on "
                f"architecture concepts they should be ready to discuss, "
                f"focused on: {focus_areas}. Prefix your response with "
                "'ARCHITECTURE_NOTES:'"
            )),
            HumanMessage(content=(
                f"ROLE SUMMARY: {state.get('role_summary', '')}\n"
                f"CANDIDATE SUMMARY: {state.get('candidate_summary', '')}"
            )),
        ]
        raw = llm.invoke(prompt).content
        notes = _extract(raw, "ARCHITECTURE_NOTES") or raw
        return {"architecture_notes": notes}
    return architect


# ---------------------------------------------------------------------------
# Node 4: Generate Questions
# ---------------------------------------------------------------------------
def make_generate_questions_node(llm):
    def generate_questions(state: InterviewPrepState) -> dict:
        prompt = [
            SystemMessage(content=(
                "Generate 6-8 realistic interview questions tailored to this "
                "candidate and role, mixing technical, project-deep-dive, and "
                "behavioral questions. Respond as a numbered list prefixed "
                "with 'QUESTIONS:'"
            )),
            HumanMessage(content=(
                f"ROLE SUMMARY: {state.get('role_summary', '')}\n"
                f"CANDIDATE SUMMARY: {state.get('candidate_summary', '')}\n"
                f"SKILL GAPS: {', '.join(state.get('skill_gaps', []))}\n"
                f"ARCHITECTURE NOTES: {state.get('architecture_notes', '')}"
            )),
        ]
        raw = llm.invoke(prompt).content
        block = _extract(raw, "QUESTIONS") or raw
        questions = [
            line.strip() for line in block.splitlines()
            if line.strip() and line.strip()[0].isdigit()
        ]
        if not questions:
            questions = [line.strip() for line in block.splitlines() if line.strip()]
        return {"interview_questions": questions}
    return generate_questions


# ---------------------------------------------------------------------------
# Node 5: Compile Report
# ---------------------------------------------------------------------------
def make_compile_report_node(llm):
    def compile_report(state: InterviewPrepState) -> dict:
        report = f"""# Interview Preparation Report

## Role Fit Summary
{state.get('role_summary', '')}

## Candidate Summary
{state.get('candidate_summary', '')}

## Identified Skill Gaps
{', '.join(state.get('skill_gaps', [])) or 'None identified'}

## Project Classification
**Type:** {state.get('project_type', '')}
**Reasoning:** {state.get('classification_reason', '')}

## Architecture Concepts to Review
{state.get('architecture_notes', '')}

## Practice Interview Questions
{chr(10).join(state.get('interview_questions', []))}
"""
        return {"final_report": report}
    return compile_report


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _extract(raw: str, key: str) -> str:
    """Pull the value after 'KEY:' up to the next known key or end of string."""
    known_keys = [
        "ROLE_SUMMARY", "CANDIDATE_SUMMARY", "SKILL_GAPS",
        "PROJECT_TYPE", "REASON", "ARCHITECTURE_NOTES", "QUESTIONS", "REPORT",
    ]
    if f"{key}:" not in raw:
        return raw.strip()
    after = raw.split(f"{key}:", 1)[1]
    for other in known_keys:
        if other == key:
            continue
        marker = f"\n{other}:"
        if marker in after:
            after = after.split(marker, 1)[0]
    return after.strip()
