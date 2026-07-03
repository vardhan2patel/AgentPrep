"""
Shared state object passed between every node in the LangGraph workflow.

LangGraph nodes are just functions that take the state dict, do some work,
and return a dict of the fields they want to update. TypedDict gives us
type hints without forcing a full framework model.
"""

from typing import TypedDict, List, Optional, Literal

ProjectType = Literal["ai_based", "web_based", "enterprise_based"]


class InterviewPrepState(TypedDict, total=False):
    # ---- inputs ----
    job_description: str
    candidate_resume: str          # raw resume text (pasted or extracted from PDF)
    resume_pdf_path: Optional[str] # path to an uploaded resume PDF, if any

    # ---- node 1: analyze_input ----
    role_summary: str              # short synthesis of what the JD is asking for
    candidate_summary: str         # short synthesis of the candidate's background
    skill_gaps: List[str]          # skills in the JD not clearly evidenced in resume

    # ---- node 2: classify_project (router) ----
    project_type: ProjectType      # decides which architect node runs next
    classification_reason: str

    # ---- node 3: architect (one of three, conditionally routed) ----
    architecture_notes: str        # what a strong candidate should know how to discuss

    # ---- node 4: generate_questions ----
    interview_questions: List[str]

    # ---- node 5: compile_report ----
    final_report: str
