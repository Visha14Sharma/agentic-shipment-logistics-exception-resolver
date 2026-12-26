import os
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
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
    prompt = f"""You are a logistics operations assistant.
Classify the following shipment exception into exactly one category.

Case: {case_text}
"""
    result = structured_llm.invoke(prompt)
    return result.category


df = pd.read_csv("data/exceptions.csv")
sample_case = df.iloc[0]["reason"]
true_category = df.iloc[0]["category"]

predicted = classify_exception(sample_case)

print("Model:", model_name)
print("Case:", sample_case)
print("True category:", true_category)
print("Predicted category:", predicted)
