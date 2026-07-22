from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
from forecasting import load_and_validate_csv, run_all_models

app = FastAPI(title="ForecastPH API")

# VERY IMPORTANT: CORS allows your Vercel frontend to talk to this backend.
# Once deployed, change "*" to your actual Vercel URL (e.g., "https://psestockpriceforecastingdashboard.vercel.app")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/predict")
async def predict(file: UploadFile = File(...), lstm_epochs: int = Form(30)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed.")
    
    try:
        # Read the uploaded file into memory
        contents = await file.read()
        file_obj = io.BytesIO(contents)
        
        # Pass to your existing forecasting.py logic
        df = load_and_validate_csv(file_obj)
        
        # Run the models
        results = run_all_models(df, lstm_epochs=lstm_epochs)
        
        # Extract the final closing price so the frontend can calculate percentages
        last_close = float(df["Close"].iloc[-1])
        
        return {
            "status": "success",
            "last_close": last_close,
            "results": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))