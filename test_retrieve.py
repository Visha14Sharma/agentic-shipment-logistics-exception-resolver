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


structured_llm = llm.with_structured_output(ClassificationResult)


def classify_exception(case_text: str) -> str:
    prompt = f"Classify this shipment exception into exactly one category.\n\nCase: {case_text}"
    result = structured_llm.invoke(prompt)
    return result.category


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local(
    "data/faiss_index", embeddings, allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})


def retrieve_policy(category: str, case_text: str) -> list[str]:
    query = f"{category}: {case_text}"
    docs = retriever.invoke(query)
    return [d.page_content for d in docs]


df = pd.read_csv("data/exceptions.csv")
sample_case = df.iloc[0]["reason"]

predicted_category = classify_exception(sample_case)
retrieved_sops = retrieve_policy(predicted_category, sample_case)

print("Model:", model_name)
print("Case:", sample_case)
print("Predicted category:", predicted_category)
print("\nRetrieved SOPs:")
for sop in retrieved_sops:
    print("---")
    print(sop)
