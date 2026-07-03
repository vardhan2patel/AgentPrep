"""
Wires the 5 nodes into a LangGraph StateGraph with conditional routing.

Flow:

    analyze_input -> classify_project --(router)--> ai_architect       \
                                        --(router)--> web_architect      -> generate_questions -> compile_report -> END
                                        --(router)--> enterprise_architect /

Only ONE of the three architect nodes actually runs per invocation - that's
the conditional routing described in the resume bullet.
"""

from langgraph.graph import StateGraph, END

from .state import InterviewPrepState
from .nodes import (
    make_analyze_input_node,
    make_classify_project_node,
    make_architect_node,
    make_generate_questions_node,
    make_compile_report_node,
    route_by_project_type,
)


def build_graph(llm):
    graph = StateGraph(InterviewPrepState)

    graph.add_node("analyze_input", make_analyze_input_node(llm))
    graph.add_node("classify_project", make_classify_project_node(llm))
    graph.add_node("ai_architect", make_architect_node(llm, "ai_based"))
    graph.add_node("web_architect", make_architect_node(llm, "web_based"))
    graph.add_node("enterprise_architect", make_architect_node(llm, "enterprise_based"))
    graph.add_node("generate_questions", make_generate_questions_node(llm))
    graph.add_node("compile_report", make_compile_report_node(llm))

    graph.set_entry_point("analyze_input")
    graph.add_edge("analyze_input", "classify_project")

    # conditional routing: classify_project -> one of three architect nodes
    graph.add_conditional_edges(
        "classify_project",
        route_by_project_type,
        {
            "ai_based": "ai_architect",
            "web_based": "web_architect",
            "enterprise_based": "enterprise_architect",
        },
    )

    # all three architect branches converge here
    graph.add_edge("ai_architect", "generate_questions")
    graph.add_edge("web_architect", "generate_questions")
    graph.add_edge("enterprise_architect", "generate_questions")

    graph.add_edge("generate_questions", "compile_report")
    graph.add_edge("compile_report", END)

    return graph.compile()
