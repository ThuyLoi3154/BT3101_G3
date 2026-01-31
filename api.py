from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# CORS Middleware để cho phép frontend từ bất kỳ nguồn nào
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Cho phép tất cả các nguồn (hoặc giới hạn nếu cần)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
MODEL_PATH = "best_walmart_weekly_sales_model.pkl"
model = joblib.load(MODEL_PATH)

class PredictInput(BaseModel):
    Store: int
    Holiday_Flag: int
    Temperature: float
    Fuel_Price: float
    CPI: float
    Unemployment: float
    Date: str  # Date is needed for feature extraction

def to_features(d: dict):
    df = pd.DataFrame([d])
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["DayOfMonth"] = df["Date"].dt.day
    df["Quarter"] = df["Date"].dt.quarter

    required_columns = [
        "Store", "Holiday_Flag", "Temperature", "Fuel_Price", "CPI", 
        "Unemployment", "Year", "Month", "WeekOfYear", "DayOfMonth", "Quarter"
    ]
    
    for col in required_columns:
        if col not in df.columns:
            df[col] = 0  # Gán giá trị mặc định nếu thiếu cột

    return df[required_columns]

@app.post("/predict")
def predict(inp: PredictInput):
    X = to_features(inp.dict())
    pred = float(model.predict(X)[0])
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X)[0][1])
    return {"pred": pred, "proba": proba}

# Chạy FastAPI
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)  # FastAPI chạy trên cổng 8001
