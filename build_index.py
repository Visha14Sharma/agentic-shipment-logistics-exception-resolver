import re
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Step A: Read the policies file
with open("data/policies.txt", "r", encoding="utf-8") as f:
    content = f.read()

# Step B: Split on horizontal separator lines (--- or longer) and clean leftovers
raw_chunks = re.split(r"(?m)^-{3,}\s*$", content)
chunks = []
for chunk in raw_chunks:
    cleaned = re.sub(r"(?m)^-\s*(?=SOP\s+\d+)", "", chunk).strip()
    if cleaned:
        chunks.append(cleaned)

print(f"Total SOPs loaded: {len(chunks)}")

# Step C: Load the embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Step D: Build the FAISS vectorstore
vectorstore = FAISS.from_texts(chunks, embeddings)

# Step E: Save the index to disk
vectorstore.save_local("data/faiss_index")

# Step F: Quick test query
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
results = retriever.invoke("shipment held customs ke liye")

print("\n--- Test Query Results ---")
for r in results:
    print(r.page_content)
    print("---")
