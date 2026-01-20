from pydantic import BaseModel

class ReadmissionRequest(BaseModel):
    age: int
    bmi: float
    glucose_level: float
    blood_pressure: float
    insulin: float
    hospital_stay_days: int
    metabolic_risk: float
