import streamlit as st
import joblib
from pathlib import Path
import threading
import time
import requests  # Thêm thư viện requests để gửi yêu cầu từ Streamlit tới FastAPI

# ===== Load model =====
MODEL_PATH = "best_walmart_weekly_sales_model.pkl"
model = joblib.load(MODEL_PATH)

# ===== Streamlit config =====
st.set_page_config(
    page_title="Walmart Weekly Sales Predictor",
    layout="wide",
    initial_sidebar_state="collapsed"
)

hide_streamlit_style = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;} /* optional */
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# ===== Start FastAPI in background =====
def start_api():
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    import pandas as pd
    import uvicorn
    from fastapi.responses import HTMLResponse

    app = FastAPI()

    # CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        return {"ok": True, "model": MODEL_PATH}

    @app.post("/predict")
    def predict(payload: dict):
        # Map đúng cột như lúc train
        input_data = pd.DataFrame([{
            "Store": int(payload["Store"]),
            "Holiday_Flag": int(payload["Holiday_Flag"]),
            "Temperature": float(payload["Temperature"]),
            "Fuel_Price": float(payload["Fuel_Price"]),
            "CPI": float(payload["CPI"]),
            "Unemployment": float(payload["Unemployment"]),
            "Year": int(payload["Year"]),
            "Month": int(payload["Month"]),
            "WeekOfYear": int(payload["WeekOfYear"]),
            "DayOfMonth": int(payload["DayOfMonth"]),
            "Quarter": int(payload["Quarter"]),
        }])

        pred = float(model.predict(input_data)[0])  # Dự đoán doanh thu Weekly_Sales
        return {"pred": pred}

    @app.get("/dashboard", response_class=HTMLResponse)
    def view_dashboard():
        try:
            return Path("draft.html").read_text(encoding="utf-8")  # Đọc từ code.html thay vì dashboard.html
        except Exception as e:
            return f"Lỗi: {str(e)}"

    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="warning")  # Đổi cổng thành 8001 để tránh xung đột

# chạy api 1 lần / session
if "api_started" not in st.session_state:
    st.session_state.api_started = True
    t = threading.Thread(target=start_api, daemon=True)
    t.start()
    time.sleep(0.3)  # đợi API nhích lên chút

# ===== Interact with FastAPI through Streamlit UI =====
st.title("Walmart Weekly Sales Predictor")

# Input form
Store = st.number_input("Store ID", min_value=1, max_value=45, step=1)
Holiday_Flag = st.selectbox("Holiday Flag (0 or 1)", [0, 1])
Temperature = st.number_input("Temperature (°F)", step=0.1)
Fuel_Price = st.number_input("Fuel Price ($)", step=0.01)
CPI = st.number_input("CPI", step=0.01)
Unemployment = st.number_input("Unemployment Rate (%)", step=0.1)
Year = st.number_input("Year", min_value=2000, max_value=2025)
Month = st.number_input("Month (1-12)", min_value=1, max_value=12)
WeekOfYear = st.number_input("Week of Year (1-53)", min_value=1, max_value=53)
DayOfMonth = st.number_input("Day of Month", min_value=1, max_value=31)
Quarter = st.selectbox("Quarter (1-4)", [1, 2, 3, 4])

# Send request to FastAPI for prediction
if st.button("Get Prediction"):
    payload = {
        "Store": Store,
        "Holiday_Flag": Holiday_Flag,
        "Temperature": Temperature,
        "Fuel_Price": Fuel_Price,
        "CPI": CPI,
        "Unemployment": Unemployment,
        "Year": Year,
        "Month": Month,
        "WeekOfYear": WeekOfYear,
        "DayOfMonth": DayOfMonth,
        "Quarter": Quarter,
    }
    
    # Call FastAPI prediction endpoint
    response = requests.post("http://127.0.0.1:8001/predict", json=payload)  # Đổi cổng thành 8001

    if response.status_code == 200:
        result = response.json()
        st.write(f"Prediction: {result['pred']}")
    else:
        st.error("Error while predicting, please try again.")
