"""
AI Interview Preparation Agent - CLI entry point.

Interactive mode (default): prompts you to type/paste the job description,
then asks for the path to your resume PDF and extracts the text from it.

    python main.py

Non-interactive mode: pass file paths directly (useful for scripting/testing).

    python main.py --jd path/to/jd.txt --resume-pdf path/to/resume.pdf

Dry run: exercises the whole graph with a fake LLM, no API key needed,
no prompts asked.

    python main.py --dry-run
"""

import argparse
import sys

from agent import config
from agent.llm import get_llm
from agent.graph import build_graph
from agent.rag import extract_text_from_pdf, PDFQAEngine


SAMPLE_JD = """We are hiring an AI Engineer to build and ship LLM-powered
agent systems. You'll design multi-agent workflows, integrate retrieval
pipelines over internal documents, and monitor agent behavior in
production."""

SAMPLE_RESUME = """B.Tech CSE student. Built a multi-agent LangGraph
workflow for automated report generation. Experience with FAISS,
OpenAI embeddings, and LangChain. Some exposure to REST APIs and MongoDB."""


def main():
    parser = argparse.ArgumentParser(description="AI Interview Preparation Agent")
    parser.add_argument("--jd", help="Path to a text file containing the job description (skips the interactive prompt)")
    parser.add_argument("--resume-pdf", help="Path to your resume PDF (skips the interactive prompt)")
    parser.add_argument("--dry-run", action="store_true", help="Run with a fake LLM and sample data, no API key or prompts required")
    args = parser.parse_args()

    config.setup_langsmith_tracing()
    llm = get_llm(dry_run=args.dry_run)

    if args.dry_run:
        job_description = SAMPLE_JD
        candidate_resume = SAMPLE_RESUME
        resume_pdf_path = None
    else:
        job_description = _get_job_description(args.jd)
        candidate_resume, resume_pdf_path = _get_resume_from_pdf(args.resume_pdf)

    print("\nBuilding graph...")
    app = build_graph(llm)

    print("Running interview prep workflow...\n")
    result = app.invoke({
        "job_description": job_description,
        "candidate_resume": candidate_resume,
    })

    print(result["final_report"])

    if resume_pdf_path and not args.dry_run:
        _maybe_start_pdf_qa(resume_pdf_path, llm)


def _get_job_description(jd_path: str) -> str:
    """Reads JD from a file if given, otherwise prompts the user to type/paste it."""
    if jd_path:
        with open(jd_path, "r", encoding="utf-8") as f:
            return f.read()

    print("Paste the job description below.")
    print("When you're done, type END on its own line and press Enter.\n")
    lines = []
    while True:
        line = input()
        if line.strip() == "END":
            break
        lines.append(line)
    text = "\n".join(lines).strip()
    if not text:
        print("No job description entered, using a sample JD instead.")
        return SAMPLE_JD
    return text


def _get_resume_from_pdf(pdf_path: str):
    """Reads resume PDF from a path if given, otherwise opens a file picker."""
    if not pdf_path:
        pdf_path = _pick_pdf_file_dialog()
        if not pdf_path:
            print("No file selected. Falling back to sample resume text.")
            return SAMPLE_RESUME, None

    try:
        text = extract_text_from_pdf(pdf_path)
    except FileNotFoundError:
        print(f"Couldn't find '{pdf_path}'. Falling back to sample resume text.")
        return SAMPLE_RESUME, None

    if not text.strip():
        print("Couldn't extract any text from that PDF (it may be a scanned "
              "image). Falling back to sample resume text.")
        return SAMPLE_RESUME, None

    print(f"Extracted {len(text)} characters from '{pdf_path}'.")
    return text, pdf_path


def _pick_pdf_file_dialog() -> str:
    """
    Opens a native 'Open File' dialog so the user can browse to and select
    their resume PDF, instead of typing a path. Falls back to a manual
    path prompt if tkinter isn't available (e.g. minimal Linux installs).
    """
    print("\nA file picker window should open - select your resume PDF.")
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()          # hide the empty root window
        root.attributes("-topmost", True)  # bring the dialog to the front
        path = filedialog.askopenfilename(
            title="Select your resume PDF",
            filetypes=[("PDF files", "*.pdf")],
        )
        root.destroy()
        return path
    except Exception:
        print("(Couldn't open a file picker window - falling back to typing a path.)")
        return input("Path to your resume PDF: ").strip().strip('"')


def _maybe_start_pdf_qa(pdf_path: str, llm) -> None:
    answer = input("\nWant to ask follow-up questions about your resume PDF? (y/n): ").strip().lower()
    if answer != "y":
        return

    if not config.OPENAI_API_KEY:
        print(
            "This feature needs an OPENAI_API_KEY in your .env (it uses OpenAI's "
            "embeddings model for search - Groq doesn't offer embeddings). Skipping."
        )
        return

    print(f"Indexing '{pdf_path}' for Q&A (calls the OpenAI embeddings API)...")
    qa = PDFQAEngine(pdf_path, llm)
    print("Ask questions about the PDF. Type 'exit' to quit.")
    while True:
        question = input("\n> ")
        if question.strip().lower() in ("exit", "quit"):
            break
        print(qa.ask(question))


if __name__ == "__main__":
    sys.exit(main())
