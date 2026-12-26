import random
from pathlib import Path

import pandas as pd


# Step A: Define shipment exception categories and their details
exception_data = {
    "address_issue": {
        "reasons": [
            "The pincode is correct, but the street name or landmark does not match.",
            "The pincode is incorrect and belongs to a non-serviceable area."
        ],
        "ground_truth_action": (
            "Send an SMS to the customer to confirm the address "
            "and wait for 48 hours."
        ),
    },

    "failed_delivery": {
        "reasons": [
            "The delivery attempt was made, but the customer was unavailable.",
            "Three consecutive delivery attempts have failed."
        ],
        "ground_truth_action": (
            "Schedule the next delivery attempt for the next business day."
        ),
    },

    "transit_delay": {
        "reasons": [
            "The shipment is delayed by 2 days due to traffic or bad weather.",
            "The shipment is delayed by 4 days due to hub congestion."
        ],
        "ground_truth_action": (
            "Proactively send a delay notification SMS to the customer "
            "with the revised estimated delivery date."
        ),
    },

    "held_shipment": {
        "reasons": [
            "The shipment is on hold for customs or security inspection.",
            "The customer has disputed the Cash on Delivery (COD) amount."
        ],
        "ground_truth_action": (
            "Provide a shipment status update. If there is a COD dispute, "
            "verify the payment details and release the shipment."
        ),
    },

    "lost_shipment": {
        "reasons": [
            "The shipment has not been scanned for the last 5 days "
            "and cannot be tracked.",
            "The shipment was misplaced at the hub due to an inventory mismatch."
        ],
        "ground_truth_action": (
            "Escalate the issue to the hub team for a physical search. "
            "If the shipment is not found within 72 hours, "
            "initiate the refund or replacement process for the customer."
        ),
    },
}


# Step B: Generate shipment exception records
rows = []

for i in range(300):

    category = random.choice(list(exception_data.keys()))

    reason = random.choice(exception_data[category]["reasons"])

    rows.append({
        "shipment_id": f"SHP{2000 + i}",
        "category": category,
        "reason": reason,
        "delay_days": random.randint(1, 7),
        "ground_truth_action": exception_data[category]["ground_truth_action"],
    })


# Step C: Convert the generated records into a DataFrame
df = pd.DataFrame(rows)


# Step D: Identify the correct data folder
CURRENT_DIR = Path(__file__).resolve().parent

if CURRENT_DIR.name.lower() == "data":
    DATA_DIR = CURRENT_DIR
else:
    DATA_DIR = CURRENT_DIR / "data"

# Create the data folder if it does not exist
DATA_DIR.mkdir(parents=True, exist_ok=True)


# Step E: Save the dataset as a CSV file
OUTPUT_FILE = DATA_DIR / "exceptions.csv"

df.to_csv(OUTPUT_FILE, index=False)


# Step F: Display the results
print("Shipment exception dataset generated successfully!")
print(f"Total records generated: {len(df)}")
print(f"Total categories: {df['category'].nunique()}")
print(f"Categories: {list(exception_data.keys())}")
print(f"Dataset saved at: {OUTPUT_FILE}")

print("\n--- Dataset Preview ---")
print(df.head())
