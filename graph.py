import os
from typing import List, Literal, TypedDict

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

load_dotenv()

llm = ChatOllama(model=os.getenv("OLLAMA_MODEL", "mistral"), temperature=0)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local(
    "data/faiss_index", embeddings, allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})


# ---------- Structured output schemas ----------
class ClassificationResult(BaseModel):
    category: Literal[
        "address_issue",
        "failed_delivery",
        "transit_delay",
        "held_shipment",
        "lost_shipment",
    ] = Field(description="The exception category this case belongs to")


class GradeResult(BaseModel):
    is_relevant: bool = Field(
        description="Whether the retrieved policies address this case"
    )


class ResolutionResult(BaseModel):
    action: str = Field(
        description=(
            "A short, natural-language sentence describing the next action, "
            "written for a human to read, e.g. 'Send SMS to customer confirming "
            "the address.' Do not use snake_case or code-style identifiers."
        )
    )
    needs_approval: bool = Field(
        description="True for refund/return/escalation; False for routine actions"
    )


classify_llm = llm.with_structured_output(ClassificationResult)
grade_llm = llm.with_structured_output(GradeResult)
generate_llm = llm.with_structured_output(ResolutionResult)


# ---------- Graph state ----------
class ExceptionState(TypedDict):
    case_text: str
    category: str
    query: str
    sops: List[str]
    is_relevant: bool
    retry_count: int
    action: str
    needs_approval: bool
    approved: bool
    final_log: str


# ---------- Nodes ----------
def classify_exception(state: ExceptionState) -> dict:
    prompt = (
        "Classify this shipment exception into exactly one category.\n\n"
        f"Case: {state['case_text']}"
    )
    result = classify_llm.invoke(prompt)
    return {
        "category": result.category,
        "query": f"{result.category}: {state['case_text']}",
        "retry_count": 0,
    }


def retrieve_policy(state: ExceptionState) -> dict:
    query = state.get("query") or f"{state['category']}: {state['case_text']}"
    docs = retriever.invoke(query)
    return {"sops": [d.page_content for d in docs]}


def grade_retrieval(state: ExceptionState) -> dict:
    sops = state.get("sops", [])
    retry_count = state.get("retry_count", 0) + 1
    rewritten_query = f"{state['case_text']} {state['category']} policy procedure"

    if not sops:
        return {
            "is_relevant": False,
            "retry_count": retry_count,
            "query": rewritten_query,
        }

    sops_text = "\n\n".join(sops)
    prompt = (
        f"Case: {state['case_text']}\n\n"
        f"Retrieved policies:\n{sops_text}\n\n"
        "Do these policies actually address this case?"
    )
    result = grade_llm.invoke(prompt)
    return {
        "is_relevant": result.is_relevant,
        "retry_count": retry_count,
        "query": state.get("query", "") if result.is_relevant else rewritten_query,
    }


def route_after_grade(state: ExceptionState) -> str:
    if state.get("is_relevant") or state.get("retry_count", 0) >= 2:
        return "generate_resolution"
    return "retrieve_policy"


def generate_resolution(state: ExceptionState) -> dict:
    sops = state.get("sops", [])
    if not sops:
        return {
            "action": "Escalate to ops team: no matching SOP found in vector store",
            "needs_approval": True,
        }

    sops_text = "\n\n".join(sops)
    prompt = (
        f"Case: {state['case_text']}\n\n"
        f"Relevant policies:\n{sops_text}\n\n"
        "Decide the next action and whether it needs human approval."
    )
    result = generate_llm.invoke(prompt)
    return {"action": result.action, "needs_approval": result.needs_approval}


def route_after_generate(state: ExceptionState) -> str:
    return "human_approval" if state.get("needs_approval") else "execute"


def human_approval(state: ExceptionState) -> dict:
    decision = interrupt(
        {
            "message": "Human approval required before executing action.",
            "case_text": state["case_text"],
            "category": state.get("category"),
            "proposed_action": state["action"],
        }
    )
    approved = (
        bool(decision.get("approved"))
        if isinstance(decision, dict)
        else bool(decision)
    )
    return {"approved": approved}


def execute(state: ExceptionState) -> dict:
    if state.get("needs_approval") and not state.get("approved", False):
        log = f"Action REJECTED by human reviewer: {state['action']}"
    else:
        log = f"Action executed: {state['action']}"
    print(log)
    return {"final_log": log}


# ---------- Build the graph ----------
builder = StateGraph(ExceptionState)
builder.add_node("classify_exception", classify_exception)
builder.add_node("retrieve_policy", retrieve_policy)
builder.add_node("grade_retrieval", grade_retrieval)
builder.add_node("generate_resolution", generate_resolution)
builder.add_node("human_approval", human_approval)
builder.add_node("execute", execute)

builder.add_edge(START, "classify_exception")
builder.add_edge("classify_exception", "retrieve_policy")
builder.add_edge("retrieve_policy", "grade_retrieval")
builder.add_conditional_edges(
    "grade_retrieval",
    route_after_grade,
    {
        "generate_resolution": "generate_resolution",
        "retrieve_policy": "retrieve_policy",
    },
)
builder.add_conditional_edges(
    "generate_resolution",
    route_after_generate,
    {
        "human_approval": "human_approval",
        "execute": "execute",
    },
)
builder.add_edge("human_approval", "execute")
builder.add_edge("execute", END)

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "shipment-case-001"}}

    state_or_interrupt = graph.invoke(
        {
            "case_text": "The shipment is held for customs or security inspection.",
            "retry_count": 0,
        },
        config=config,
    )

    snapshot = graph.get_state(config)
    if snapshot.next:
        payload = None
        if snapshot.tasks and snapshot.tasks[0].interrupts:
            payload = snapshot.tasks[0].interrupts[0].value
        print("\n[PAUSED FOR APPROVAL]", payload)
        approved = input("Approve this action? (y/n): ").strip().lower() == "y"
        final_result = graph.invoke(
            Command(resume={"approved": approved}),
            config=config,
        )
    else:
        final_result = state_or_interrupt

    print("\nFinal result:", final_result)
