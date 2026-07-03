"""
LLM factory.

Returns a real ChatOpenAI client if OPENAI_API_KEY is set, otherwise falls
back to a tiny deterministic FakeLLM so you (or a recruiter reading the repo)
can run `python main.py --dry-run` and see the whole graph execute end to
end with zero API cost / zero key required.
"""

from langchain_openai import ChatOpenAI
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from . import config


def get_llm(dry_run: bool = False):
    if dry_run:
        return _build_fake_llm()
    if config.GROQ_API_KEY:
        return ChatOpenAI(
            model=config.GROQ_MODEL,
            temperature=0.3,
            api_key=config.GROQ_API_KEY,
            base_url=config.GROQ_BASE_URL,
        )
    if config.OPENAI_API_KEY:
        return ChatOpenAI(
            model=config.OPENAI_MODEL,
            temperature=0.3,
            api_key=config.OPENAI_API_KEY,
        )
    return _build_fake_llm()


def _build_fake_llm():
    """
    A cycling fake LLM. Each call in the graph gets a plausible canned
    response so the workflow can be exercised without hitting a real API.
    Good enough to prove the graph wiring / conditional routing works.
    """
    canned_responses = [
        "ROLE_SUMMARY: The role needs strong backend + ML integration skills.\n"
        "CANDIDATE_SUMMARY: Candidate has relevant project experience with LLM"
        " frameworks and full-stack development.\n"
        "SKILL_GAPS: production monitoring, distributed systems",

        "PROJECT_TYPE: ai_based\nREASON: The JD centers on building and "
        "shipping an LLM-powered agent system.",

        "ARCHITECTURE_NOTES: Be ready to discuss agent orchestration "
        "(LangGraph state machines), prompt/context management, retrieval "
        "pipelines (FAISS + embeddings), evaluation/tracing (LangSmith), "
        "and failure handling for LLM calls (timeouts, retries, fallbacks).",

        "QUESTIONS:\n"
        "1. Walk me through how you designed the multi-agent workflow.\n"
        "2. How did you decide when to route to a different agent?\n"
        "3. How does your RAG pipeline handle irrelevant retrieved chunks?\n"
        "4. How would you evaluate agent output quality at scale?\n"
        "5. What would you change about this architecture for production?",

        "REPORT: Full interview prep report compiled from all prior steps.",
    ]
    messages = [AIMessage(content=r) for r in canned_responses]
    # FakeMessagesListChatModel cycles through the list; long enough graphs
    # will just repeat the last message, which is fine for a dry run.
    return FakeMessagesListChatModel(responses=messages)
