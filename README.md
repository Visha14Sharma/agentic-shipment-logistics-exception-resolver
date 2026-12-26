# Agentic Shipment Exception Resolver

A LangGraph-based AI agent that classifies logistics shipment exceptions, retrieves the matching operational policy using RAG, and recommends a resolution — pausing for human approval before any high-risk action like a refund or escalation.



## Why I Built This

I work in logistics data analytics, where exception handling (stuck shipments, failed deliveries, customs holds) is a routine part of daily operations. This project is a small-scale version of how that decision process can be automated with an LLM agent, built to get hands-on experience with LangGraph, RAG, and human-in-the-loop workflows.

## How It Works

1. **Classify** — An LLM reads the exception and assigns it to one of 5 categories (`address_issues`, `failed_deliveries`, `transit_delays`, `held_shipments`, `lost_shipments`).
2. **Retrieve** — Pulls the matching SOP from a FAISS vector index built over written operational policies.
3. **Grade & Retry** — Evaluates whether the retrieved policy matches the case. If not, the query is rewritten and retried (up to 2 times) before moving on.
4. **Generate Resolution** — Proposes a next action grounded in the matched policy.
5. **Human Approval** — For high-risk actions (refunds, escalations), the graph pauses using LangGraph's `interrupt` mechanism and waits for a yes/no decision.
6. **Execute** — Logs the final approved action.

## Tech Stack

## Tech Stack

- **Agent & RAG:** LangGraph, LangChain, FAISS, HuggingFace Embeddings
- **LLMs:** 
  - **Ollama (Mistral)** — Used locally/offline to run the full evaluation without API rate limits
  - **Groq (`openai/gpt-oss-120b`)** — Used initially for fast inference (switched to local Ollama for bulk evaluation due to token/rate limits)
- **Language:** Python


## Results

Evaluated on 100 synthetic shipment-exception cases:
- **Classification Accuracy:** 91%
- **Pipeline Failures:** 0
- **Retry Mechanism:** Separately verified with a deliberately unrelated test case, correctly triggering 2 retries before falling through.

## Project Structure

- `graph.py` — Main LangGraph workflow and human-in-the-loop orchestration
- `build_index.py` — Builds the FAISS vector index from `data/policies.txt`
- `generate_data.py` — Generates synthetic shipment-exception test cases
- `eval.py` — Runs batch evaluation across test cases
- `data/` — Sample policy documents and generated CSV data
- `test_*.py` — Component tests (`test_classify.py`, `test_retrieve.py`, `test_grade.py`, `test_generate.py`, `test_llm.py`, `test_retry_proof.py`)

## Known Limitations

- **Closed-set classification:** The classifier always picks one of the 5 fixed categories — there is no "out-of-scope / none of these" option yet, so unrelated inputs get forced into a category. Adding an out-of-scope class is the next planned improvement.
- **Synthetic data:** Test cases are generated to match the written policies rather than pulled from a live operations system.

## Setup & Usage

1. **Clone the repository and activate a virtual environment:**
   ```bash
   git clone [https://github.com/Visha14Sharma/agentic-shipment-logistics-exception-resolver.git](https://github.com/Visha14Sharma/agentic-shipment-logistics-exception-resolver.git)
   cd agentic-shipment-logistics-exception-resolver
   python -m venv venv
   venv\Scripts\activate
