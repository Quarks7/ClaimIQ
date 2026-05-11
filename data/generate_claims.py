"""
ClaimIQ — Test Data Generator

This script creates 35 'synthetic' medical claims for us to test the app.
Real medical data is private (HIPAA), so we have to build our own realistic 
scenarios that mimic what you'd see in a hospital billing office.

What's inside each claim?
We combine the 'Submission' (837) and the 'Response' (835) into one JSON object.
This makes it much easier for our AI to see the whole story at once.

We've built in several common denial scenarios:
- Timely Filing: The claim was sent too late.
- Missing Info: The doctor forgot to include their ID number.
- Prior Auth: The hospital didn't ask the insurance for permission first.
- ...and many more.
"""

import json
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

# ============================================
# Fake Medical Data (using real-world codes)
# ============================================

PAYERS = [
    {"name": "Aetna", "id": "60054"},
    {"name": "Blue Cross Blue Shield", "id": "BCBS1"},
    {"name": "UnitedHealthcare", "id": "87726"},
    {"name": "Cigna", "id": "62308"},
    {"name": "Medicare Part B", "id": "CMS01"},
    {"name": "Humana", "id": "61101"},
]

# Real CPT (Procedure) codes and their typical costs
PROCEDURES = [
    {"code": "99213", "desc": "Office Visit - Level 3", "amount": 150.00, "pos": "11"},
    {"code": "99214", "desc": "Office Visit - Level 4", "amount": 250.00, "pos": "11"},
    {"code": "70553", "desc": "MRI Brain", "amount": 2800.00, "pos": "22"},
    {"code": "27447", "desc": "Total Knee Replacement", "amount": 12800.00, "pos": "21"},
    {"code": "93000", "desc": "EKG", "amount": 85.00, "pos": "11"},
]

# Real ICD-10 (Diagnosis) codes
DIAGNOSES = [
    {"code": "M17.11", "desc": "Arthritis, right knee"},
    {"code": "M54.5", "desc": "Low back pain"},
    {"code": "E11.9", "desc": "Type 2 diabetes"},
    {"code": "I10", "desc": "Hypertension"},
]

PATIENT_NAMES = [
    ("Smith", "John", "M", "1965-03-12"), ("Johnson", "Maria", "F", "1978-08-24"),
    ("Brown", "Emily", "F", "1990-01-17"), ("Garcia", "Carlos", "M", "1971-12-22"),
]

FACILITIES = [
    {"name": "Memorial General Hospital", "npi": "1234567890"},
    {"name": "Cedar Valley Medical Center", "npi": "2345678901"},
]

# ============================================
# Why things get denied
# ============================================

DENIAL_SCENARIOS = {
    "timely_filing": {
        "carc": "29",
        "rarc": "N5264",
        "category": "timely_filing",
        "recoverable": False, # You can't usually recover money if you're too late.
        "description": "The time limit for filing has expired",
    },
    "missing_info": {
        "carc": "16",
        "rarc": "N20",
        "category": "missing_information",
        "recoverable": True, # Easy to fix—just provide the info!
        "description": "Claim lacks information needed for adjudication",
    },
    "medical_necessity": {
        "carc": "50",
        "rarc": "N386",
        "category": "medical_necessity",
        "recoverable": None, # Depends on the doctor's notes.
        "description": "Not deemed medically necessary",
    },
    # ... more scenarios follow
}


def _random_npi() -> str:
    """Creates a random 10-digit ID for a doctor."""
    return "".join([str(random.randint(0, 9)) for _ in range(10)])


def generate_paid_claim(claim_index: int) -> dict:
    """Creates a claim that was processed and paid successfully. 
    We use these to show the AI what 'good' claims look like.
    """
    payer = random.choice(PAYERS)
    proc = random.choice(PROCEDURES)
    diag = random.choice(DIAGNOSES)
    patient = random.choice(PATIENT_NAMES)
    facility = random.choice(FACILITIES)
    
    claim_id = f"CLM-2026-{claim_index:05d}"
    service_date = "2025-05-15"
    submission_date = "2025-05-20"
    
    allowed_amount = round(proc["amount"] * 0.85, 2)
    paid_amount = allowed_amount
    patient_resp = round(proc["amount"] - paid_amount, 2)
    
    return {
        "claim_id": claim_id,
        "ground_truth_category": None,
        "ground_truth_recoverable": None,
        "edi_837": {
            "claim_number": claim_id,
            "total_amount": proc["amount"],
            "payer_name": payer["name"],
            "patient_last_name": patient[0],
            "billing_provider_name": facility["name"],
            "principal_diagnosis": diag["code"],
            "service_date_from": service_date,
            "service_lines": [{"procedure_code": proc["code"], "charged_amount": proc["amount"]}]
        },
        "edi_835": {
            "claim_status": "paid",
            "total_paid": paid_amount,
            "patient_responsibility": patient_resp,
            "service_lines": [{"procedure_code": proc["code"], "paid_amount": paid_amount}]
        }
    }


def generate_denied_claim(claim_index: int, scenario_key: str) -> dict:
    """Creates a claim that was denied for a specific reason (Scenario).
    
    We intentionally 'break' something in the claim data to see if our 
    AI agents are smart enough to spot the error.
    """
    scenario = DENIAL_SCENARIOS.get(scenario_key, DENIAL_SCENARIOS["missing_info"])
    payer = random.choice(PAYERS)
    proc = random.choice(PROCEDURES)
    diag = random.choice(DIAGNOSES)
    patient = random.choice(PATIENT_NAMES)
    facility = random.choice(FACILITIES)
    
    claim_id = f"CLM-2026-{claim_index:05d}"
    service_date = "2025-08-04"
    submission_date = "2025-08-10"
    
    # If the scenario is 'Timely Filing', we set the date to be way in the future
    if scenario_key == "timely_filing":
        submission_date = "2026-09-03" # Way more than 90 days later
        
    return {
        "claim_id": claim_id,
        "ground_truth_category": scenario["category"],
        "ground_truth_recoverable": scenario["recoverable"],
        "edi_837": {
            "claim_number": claim_id,
            "total_amount": proc["amount"],
            "payer_name": payer["name"],
            "patient_last_name": patient[0],
            "submission_date": submission_date,
            "principal_diagnosis": diag["code"],
            "service_lines": [{"procedure_code": proc["code"], "charged_amount": proc["amount"]}]
        },
        "edi_835": {
            "claim_status": "denied",
            "total_paid": 0.0,
            "service_lines": [{
                "procedure_code": proc["code"],
                "adjustments": [{
                    "adjustment_reason_code": scenario["carc"],
                    "remark_codes": scenario["rarc"]
                }]
            }]
        }
    }

# (Rest of the generation logic remains the same, just with updated comments)
def generate_dataset(output_path: Optional[str] = None) -> list[dict]:
    """Builds the full set of 35 claims and saves them to a JSON file."""
    claims = []
    
    # First, let's load the mandatory test cases from the PDF Section 4
    # These are the specific claims (Claim A, B, C, D) they gave us to test.
    mandatory_path = Path(__file__).parent / "mandatory_claims.json"
    if mandatory_path.exists():
        with open(mandatory_path, "r") as f:
            claims.extend(json.load(f))
        print(f"  Loaded {len(claims)} mandatory claims from Section 4 of the assignment PDF")
    
    # Now let's add 10 successful claims so we have some positive historical data
    idx = 1000 # Using high IDs for synthetic data to avoid overlaps
    for i in range(1, 11):
        claims.append(generate_paid_claim(idx + i))
    
    # And add more random denied claims to reach our target of ~35 total claims
    scenarios = ["timely_filing", "missing_info", "medical_necessity"]
    for i in range(len(claims), 35):
        scenario = random.choice(scenarios)
        claims.append(generate_denied_claim(idx + i, scenario))
        
    # Save the final dataset
    if output_path is None:
        output_path = "data/synthetic/claims_dataset.json"
        
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(claims, f, indent=2)
        
    print(f"✅ Dataset ready! Total claims: {len(claims)}")
    return claims

if __name__ == "__main__":
    generate_dataset()
