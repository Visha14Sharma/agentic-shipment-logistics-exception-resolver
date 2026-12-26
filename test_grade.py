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


class GradeResult(BaseModel):
    is_relevant: bool = Field(
        description="Whether the retrieved policies actually address this case"
    )


classify_llm = llm.with_structured_output(ClassificationResult)
grade_llm = llm.with_structured_output(GradeResult)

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


def grade_retrieval(case_text: str, sops: list[str]) -> bool:
    if not sops:
        return False
    sops_text = "\n\n".join(sops)
    prompt = f"""Case: {case_text}

Retrieved policies:
{sops_text}

Do these policies actually address this case? Answer based only on whether the content is relevant, not whether it's a perfect match."""
    return grade_llm.invoke(prompt).is_relevant


def retrieve_with_retry(
    category: str, case_text: str, max_attempts: int = 2
) -> list[str]:
    query = f"{category}: {case_text}"
    sops: list[str] = []
    for attempt in range(1, max_attempts + 1):
        sops = retrieve_policy(query)
        relevant = grade_retrieval(case_text, sops)
        print(f"Attempt {attempt}: relevant = {relevant}")
        if relevant:
            return sops
        query = f"{case_text} {category} policy procedure"
    return sops


df = pd.read_csv("data/exceptions.csv")
sample_case = df.iloc[2]["reason"]

predicted_category = classify_exception(sample_case)
print("Model:", model_name)
print("Case:", sample_case)
print("Predicted category:", predicted_category)

final_sops = retrieve_with_retry(predicted_category, sample_case)

print("\nFinal SOPs used:")
for sop in final_sops:
    print("---")
    print(sop)
