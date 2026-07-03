"""
Thin Streamlit UI wrapper for demo/screen-recording purposes.

This does NOT change any core logic - it just calls the same
agent/graph.py, agent/llm.py, and agent/rag.py used by main.py,
so anything you say about the architecture in an interview still
applies exactly the same way.

Run with:
    streamlit run streamlit_app.py
"""

import tempfile
import streamlit as st

from agent import config
from agent.llm import get_llm
from agent.graph import build_graph
from agent.rag import extract_text_from_pdf

st.set_page_config(page_title="AI Interview Prep Agent", page_icon="🎯")
st.title("🎯 AI Interview Preparation Agent")
st.caption("LangGraph multi-agent workflow · conditional routing · FAISS RAG")

job_description = st.text_area("Job description", height=150,
                                placeholder="Paste the job description here...")
resume_file = st.file_uploader("Resume PDF", type=["pdf"])

if st.button("Generate report", type="primary", disabled=not (job_description and resume_file)):
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(resume_file.read())
        resume_pdf_path = tmp.name

    with st.spinner("Extracting resume text..."):
        candidate_resume = extract_text_from_pdf(resume_pdf_path)

    with st.spinner("Running the multi-agent workflow..."):
        config.setup_langsmith_tracing()
        llm = get_llm()
        app = build_graph(llm)
        result = app.invoke({
            "job_description": job_description,
            "candidate_resume": candidate_resume,
        })

    st.success(f"Classified as: **{result.get('project_type', 'unknown')}**")
    st.markdown(result["final_report"])
