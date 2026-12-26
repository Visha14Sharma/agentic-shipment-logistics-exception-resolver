import os
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, Field

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY missing in .env")

model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
llm = ChatGroq(model=model_name, api_key=api_key, temperature=0)


class ClassificationResult(BaseModel):
    category: Literal[
        "address_issue",
        "failed_delivery",
        "transit_delay",
        "held_shipment",
        "lost_shipment",
    ] = Field(description="The exception category this case belongs to")


class ResolutionResult(BaseModel):
    action: str = Field(description="The specific next action to take for this case")
    needs_approval: bool = Field(
        description=(
            "True if this action involves refund, return, or escalation (high-risk); "
            "False for routine actions like SMS or rescheduling"
        )
    )


classify_llm = llm.with_structured_output(ClassificationResult)
generate_llm = llm.with_structured_output(ResolutionResult)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local(
    "data/faiss_index", embeddings, allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})


def classify_exception(case_text: str) -> str:
    prompt = f"Classify this shipment exception into exactly one category.\n\nCase: {case_text}"
    return classify_llm.invoke(prompt).category


def retrieve_policy(query: str) -> list[str]:
    docs = retriever.invoke(query)
    return [d.page_content for d in docs]


def generate_resolution(case_text: str, sops: list[str]) -> ResolutionResult:
    if not sops:
        return ResolutionResult(
            action="Escalate to ops team: no matching SOP found in vector store",
            needs_approval=True,
        )
    sops_text = "\n\n".join(sops)
    prompt = f"""Case: {case_text}

Relevant policies:
{sops_text}

Based on these policies, decide the specific next action to take, and whether it needs human approval (true for refund/return/escalation, false for routine actions like SMS/reschedule)."""
    return generate_llm.invoke(prompt)


df = pd.read_csv("data/exceptions.csv")
sample_case = df.iloc[5]["reason"]

predicted_category = classify_exception(sample_case)
sops = retrieve_policy(f"{predicted_category}: {sample_case}")
resolution = generate_resolution(sample_case, sops)

print("Model:", model_name)
print("Case:", sample_case)
print("Category:", predicted_category)
print("Action:", resolution.action)
print("Needs approval:", resolution.needs_approval)
