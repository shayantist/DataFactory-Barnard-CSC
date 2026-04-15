"""Pre-generate 100 healthcare records using gpt-5-nano (reasoning_effort=low)."""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import litellm
import pandas as pd
from pydantic import BaseModel, Field
from typing import List, Literal

litellm.suppress_debug_info = True
litellm.drop_params = True

MODEL = "gpt-5-nano"

class PatientVisit(BaseModel):
    patient_id: str = Field(description="Anonymous ID like 'P-001'")
    age: int = Field(ge=0, le=110, description="Patient age in years")
    visit_date: str = Field(description="Date in ISO format: YYYY-MM-DD, within 2024")
    chief_complaint: str = Field(
        description="Primary reason for visit, e.g., 'persistent cough', "
                    "'chest pain', 'diabetes follow-up'"
    )
    diagnosis: str = Field(description="Clinical diagnosis")
    treatment_plan: str = Field(description="Prescribed treatment or plan")
    follow_up_needed: bool = Field(description="Whether a follow-up visit is needed")
    insurance_status: Literal["uninsured", "medicaid", "medicare", "private"] = Field(
        description="Patient's insurance type"
    )

class RecordBatch(BaseModel):
    records: List[PatientVisit]

DOMAIN_CONTEXT = """
You are generating patient visit records for a free community health clinic
in Washington Heights, NYC. The clinic primarily serves working-age adults,
many of whom are uninsured or on Medicaid. Common issues include chronic
disease management (diabetes, hypertension), respiratory infections, and
preventive care.

IMPORTANT distribution targets for realism:
- Insurance: ~45% uninsured, ~35% medicaid, ~10% medicare, ~10% private
- Age: mean ~42, range 18-85, mostly working-age adults
- Follow-up rate: ~55-65% need follow-up
- Diverse chief complaints: mix of chronic disease management, acute illness,
  preventive care, mental health, musculoskeletal
- Dates spread across 2024
- Generate DIVERSE and REALISTIC records. Vary everything.
"""

all_records = []
NUM_BATCHES = 10
BATCH_SIZE = 10

for i in range(NUM_BATCHES):
    print(f"Batch {i+1}/{NUM_BATCHES}...", end=" ", flush=True)
    try:
        response = litellm.completion(
            model=MODEL,
            messages=[
                {"role": "system", "content": DOMAIN_CONTEXT},
                {"role": "user", "content": (
                    f"Generate exactly {BATCH_SIZE} different, realistic patient visit records. "
                    f"Make each record unique — vary ages, complaints, diagnoses, insurance types, "
                    f"and dates. Patient IDs should continue from P-{len(all_records)+1:03d}."
                )},
            ],
            response_format=RecordBatch,
            reasoning_effort="low",
            max_completion_tokens=4096,
            num_retries=3,
        )
        content = response.choices[0].message.content
        if not content:
            print("EMPTY RESPONSE, skipping")
            continue
        batch = RecordBatch.model_validate_json(content)
        all_records.extend(batch.records)
        print(f"got {len(batch.records)} records (total: {len(all_records)})")
    except Exception as e:
        print(f"ERROR: {e}")
    time.sleep(1)

# Save to CSV
df = pd.DataFrame([r.model_dump() for r in all_records])
out_path = os.path.join(os.path.dirname(__file__), "healthcare_synthetic.csv")
df.to_csv(out_path, index=False)
print(f"\nSaved {len(df)} records to {out_path}")
print(f"\nDistribution check:")
print(f"  Age: mean={df['age'].mean():.1f}, std={df['age'].std():.1f}")
print(f"  Insurance:\n{df['insurance_status'].value_counts(normalize=True).to_string()}")
print(f"  Follow-up rate: {df['follow_up_needed'].mean():.1%}")
