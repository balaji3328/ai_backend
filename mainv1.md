from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from typing import List
import uvicorn
from model import XAUUSDPredictor
import time
import torch  # ADDED: Import torch at module level


app = FastAPI(
    title="XAUUSD Price Prediction API",
    description="Accurate next-day OHLC prediction for Gold/USD using ensemble ML models (LSTM + XGBoost + GBR)",
    version="1.0.0"
)

# CORS Configuration for React on port 3000
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",  # Vite default port
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor instance
predictor = None


class PriceData(BaseModel):
    """Input schema for weekly OHLC data"""
    open: List[float] = Field(
        ..., 
        min_length=7, 
        max_length=30,
        description="Opening prices for past 7-30 days"
    )
    high: List[float] = Field(
        ..., 
        min_length=7, 
        max_length=30,
        description="High prices for past 7-30 days"
    )
    low: List[float] = Field(
        ..., 
        min_length=7, 
        max_length=30,
        description="Low prices for past 7-30 days"
    )
    close: List[float] = Field(
        ..., 
        min_length=7, 
        max_length=30,
        description="Closing prices for past 7-30 days"
    )
    
    @field_validator('open', 'high', 'low', 'close')
    @classmethod
    def check_positive_prices(cls, v):
        if any(price <= 0 for price in v):
            raise ValueError('All prices must be positive')
        return v
    
    @field_validator('close')
    @classmethod
    def check_lengths_match(cls, v, info):
        if info.data:
            open_len = len(info.data.get('open', []))
            high_len = len(info.data.get('high', []))
            low_len = len(info.data.get('low', []))
            close_len = len(v)
            
            if not (open_len == high_len == low_len == close_len):
                raise ValueError('All OHLC arrays must have the same length')
        return v


class PredictionResponse(BaseModel):
    """Output schema for next day prediction"""
    next_day_prediction: dict
    model_confidence: str
    data_points_used: int
    processing_time_seconds: float
    timestamp: float


@app.get("/")
async def root():
    """Health check and API information"""
    return {
        "message": "XAUUSD Price Prediction API",
        "status": "active",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "docs": "/docs"
        }
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_next_day(data: PriceData):
    """
    Predict next day OHLC prices for XAUUSD (Gold/USD)
    
    **Input Parameters:**
    - **open**: List of opening prices (7-30 days)
    - **high**: List of high prices (7-30 days)
    - **low**: List of low prices (7-30 days)
    - **close**: List of closing prices (7-30 days)
    
    **Returns:**
    - Predicted Open, High, Low, Close for next trading day
    - Model confidence level
    - Processing time
    
    **Example Request Body:**
    ```json
    {
      "open": [2650.5, 2655.2, 2660.1, 2658.3, 2662.7, 2665.4, 2670.2],
      "high": [2658.9, 2662.5, 2668.2, 2665.8, 2670.3, 2673.1, 2678.5],
      "low": [2645.2, 2650.8, 2655.3, 2653.1, 2658.2, 2661.5, 2666.8],
      "close": [2654.3, 2659.7, 2665.5, 2660.2, 2668.1, 2671.8, 2676.4]
    }
    ```
    """
    global predictor
    
    try:
        start_time = time.time()
        
        # Initialize predictor
        predictor = XAUUSDPredictor()
        
        data_dict = {
            'open': data.open,
            'high': data.high,
            'low': data.low,
            'close': data.close
        }
        
        # Train models with provided data
        predictor.train(data_dict)
        
        # Generate prediction
        prediction = predictor.predict_next_day(data_dict)
        
        processing_time = time.time() - start_time
        
        # Determine confidence based on data points
        if len(data.open) >= 21:
            confidence = "very high"
        elif len(data.open) >= 14:
            confidence = "high"
        elif len(data.open) >= 10:
            confidence = "medium"
        else:
            confidence = "moderate"
        
        return PredictionResponse(
            next_day_prediction=prediction,
            model_confidence=confidence,
            data_points_used=len(data.open),
            processing_time_seconds=round(processing_time, 2),
            timestamp=time.time()
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Prediction error: {str(e)}"
        )


@app.get("/health")
async def health_check():
    """API health status check"""
    return {
        "status": "healthy",
        "api": "operational",
        "models": ["LSTM", "XGBoost", "GradientBoosting"],
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        workers=1
    )
