import uuid
from dotenv import load_dotenv
from langgraph.types import Command

from graph import graph

load_dotenv()

# Deliberately unrelated to shipment/logistics SOPs to force retrieval grading failure.
test_case = "Customer is asking whether the delivery tracking app supports a dark mode theme."

thread_id = f"retry-proof-{uuid.uuid4().hex[:8]}"
config = {"configurable": {"thread_id": thread_id}}

initial_input = {"case_text": test_case, "retry_count": 0}

print(f"Running retry proof on thread: {thread_id}")
visited_nodes = []
last_state = {}

# Stream node updates so interview proof shows actual transitions, not just final state.
for event in graph.stream(initial_input, config=config, stream_mode="updates"):
    for node_name, state_update in event.items():
        visited_nodes.append(node_name)
        if isinstance(state_update, dict):
            last_state.update(state_update)
            summary = {
                k: state_update.get(k)
                for k in ("category", "is_relevant", "retry_count", "action")
                if k in state_update
            }
            print(f"[node: {node_name}] {summary}")

# Handle interrupt if human_approval triggers.
snapshot = graph.get_state(config)
if snapshot.next:
    payload = None
    for task in snapshot.tasks or ():
        if task.interrupts:
            payload = task.interrupts[0].value
            break
    print("\n[PAUSED FOR APPROVAL]", payload)
    approved = input("Approve this action? (y/n): ").strip().lower() == "y"
    for event in graph.stream(Command(resume={"approved": approved}), config=config, stream_mode="updates"):
        for node_name, state_update in event.items():
            visited_nodes.append(node_name)
            if isinstance(state_update, dict):
                last_state.update(state_update)
                print(f"[node after resume: {node_name}] {state_update}")

final_state = graph.get_state(config).values or last_state

print("\n--- Retry-loop proof ---")
print("Thread ID:", thread_id)
print("Visited nodes:", " -> ".join(visited_nodes))
print("Case:", test_case)
print("Predicted category:", final_state.get("category"))
print("Retry count:", final_state.get("retry_count"))
print("Final is_relevant:", final_state.get("is_relevant"))
print("Action:", final_state.get("action"))
