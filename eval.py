import time
import pandas as pd
from dotenv import load_dotenv

from graph import graph

load_dotenv()

df = pd.read_csv("data/exceptions.csv")
df = df.head(100)


required_cols = {"reason", "category"}
if not required_cols.issubset(df.columns):
    raise ValueError(f"Missing columns in CSV: {required_cols - set(df.columns)}")

total = len(df)
if total == 0:
    raise ValueError("data/exceptions.csv is empty.")

correct_category = 0
needed_retry = 0
errors = 0
rows_log = []

for pos, (_, row) in enumerate(df.iterrows(), start=1):
    case_text = str(row["reason"])
    true_category = str(row["category"]).strip()
    config = {"configurable": {"thread_id": f"eval-{pos}"}}

    try:
        result = graph.invoke(
            {
                "case_text": case_text,
                "retry_count": 0,
            },
            config=config,
        )
    except Exception as exc:
        errors += 1
        rows_log.append(
            {
                "row": pos,
                "true_category": true_category,
                "pred_category": None,
                "retry_count": None,
                "correct": False,
                "error": str(exc),
            }
        )
        print(f"[ERROR] Row {pos}/{total}: {exc}")
        continue

    pred_category = str(result.get("category", "")).strip()
    retry_count = int(result.get("retry_count", 0))
    is_correct = pred_category == true_category

    if is_correct:
        correct_category += 1
    if retry_count > 1:
        needed_retry += 1

    rows_log.append(
        {
            "row": pos,
            "true_category": true_category,
            "pred_category": pred_category,
            "retry_count": retry_count,
            "correct": is_correct,
            "error": None,
        }
    )

    if pos % 20 == 0 or pos == total:
        print(f"Processed {pos}/{total}...")

    time.sleep(0.1)

evaluated = total - errors
category_accuracy = (correct_category / evaluated * 100) if evaluated else 0.0
retry_rate = (needed_retry / evaluated * 100) if evaluated else 0.0

results_df = pd.DataFrame(rows_log)
results_df.to_csv("data/eval_results.csv", index=False)

print("\n--- Evaluation Results ---")
print(f"Total cases: {total} (evaluated: {evaluated}, errors: {errors})")
print(f"Classification accuracy: {category_accuracy:.1f}%")
print(f"Cases that needed a retry (self-correction triggered): {retry_rate:.1f}%")
print("Saved detailed log to data/eval_results.csv")
