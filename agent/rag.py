"""
RAG pipeline for question-answering over an uploaded PDF (resume, job
posting, company docs, etc).

Pipeline: PDF -> split into chunks -> embed with OpenAI embeddings ->
store in a local FAISS index -> retrieve top-k relevant chunks for a
question -> answer using the LLM grounded in those chunks.
"""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage

from . import config


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Plain text extraction from a PDF - no embeddings/API key needed.
    Used to pull resume text out of a PDF for the main graph pipeline
    (separate from PDFQAEngine, which builds a FAISS index for Q&A).
    """
    if not Path(pdf_path).exists():
        raise FileNotFoundError(pdf_path)

    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    return "\n\n".join(page.page_content for page in pages)


class PDFQAEngine:
    """Wraps a FAISS index built from one PDF so you can .ask() questions of it."""

    def __init__(self, pdf_path: str, llm):
        self.pdf_path = pdf_path
        self.llm = llm
        self.vectorstore = self._build_index(pdf_path)

    def _build_index(self, pdf_path: str):
        if not config.OPENAI_API_KEY:
            raise RuntimeError(
                "PDF RAG requires OPENAI_API_KEY to be set (needed for "
                "OpenAI embeddings). Set it in your .env file."
            )
        if not Path(pdf_path).exists():
            raise FileNotFoundError(pdf_path)

        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=150
        )
        chunks = splitter.split_documents(pages)

        embeddings = OpenAIEmbeddings(api_key=config.OPENAI_API_KEY)
        return FAISS.from_documents(chunks, embeddings)

    def ask(self, question: str, k: int = 4) -> str:
        relevant_docs = self.vectorstore.similarity_search(question, k=k)
        context = "\n\n---\n\n".join(d.page_content for d in relevant_docs)

        prompt = [
            SystemMessage(content=(
                "Answer the question using ONLY the provided context from the "
                "PDF. If the answer isn't in the context, say so honestly."
            )),
            HumanMessage(content=f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"),
        ]
        return self.llm.invoke(prompt).content

    def save_local(self, path: str) -> None:
        self.vectorstore.save_local(path)

    @classmethod
    def load_local(cls, index_path: str, llm):
        embeddings = OpenAIEmbeddings(api_key=config.OPENAI_API_KEY)
        instance = cls.__new__(cls)
        instance.llm = llm
        instance.vectorstore = FAISS.load_local(
            index_path, embeddings, allow_dangerous_deserialization=True
        )
        return instance
