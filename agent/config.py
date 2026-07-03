"""
Central place for environment/config setup, including LangSmith tracing.

LangSmith tracing works by setting a handful of environment variables
*before* any LangChain/LangGraph objects are created. As long as these
are set, every LLM call and node execution in the graph is automatically
traced and viewable at https://smith.langchain.com
"""

import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Groq: free tier, no credit card, OpenAI-compatible endpoint.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "interview-prep-agent")
ENABLE_TRACING = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"


def setup_langsmith_tracing() -> None:
    """Turn on LangSmith tracing if a LangSmith API key is present."""
    if LANGCHAIN_API_KEY:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = LANGCHAIN_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = LANGCHAIN_PROJECT
        print(f"[langsmith] tracing ENABLED -> project '{LANGCHAIN_PROJECT}'")
    else:
        print("[langsmith] no LANGCHAIN_API_KEY found, tracing disabled")
