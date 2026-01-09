import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingRegressor
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')


class LSTMModel(nn.Module):
    """PyTorch Bidirectional LSTM model for time series prediction"""
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size * 2, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        batch_size = x.size(0)
        
        # Initialize hidden states
        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(x.device)
        
        # LSTM forward pass
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]  # Take last time step
        
        # Fully connected layers
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.relu(self.fc2(out))
        out = self.fc3(out)
        
        return out


class XAUUSDPredictor:
    """XAUUSD Price Predictor using Ensemble of LSTM, XGBoost, and GBR"""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scalers = {
            'open': MinMaxScaler(),
            'high': MinMaxScaler(),
            'low': MinMaxScaler(),
            'close': MinMaxScaler()
        }
        self.lstm_models = {}
        self.xgb_models = {}
        self.gbr_models = {}
        
    def prepare_sequences(self, data, feature_col, lookback=5):
        """Prepare sequences for LSTM training"""
        scaled_data = self.scalers[feature_col].fit_transform(
            data[[feature_col]].values
        )
        
        X, y = [], []
        lookback = min(lookback, len(scaled_data) - 1)
        
        for i in range(lookback, len(scaled_data)):
            X.append(scaled_data[i-lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        X = np.array(X)
        y = np.array(y)
        
        return X, y, lookback
    
    def create_features(self, data):
        """Create technical features for ensemble models"""
        df = data.copy()
        
        # Moving averages
        df['ma_3'] = df['close'].rolling(window=3, min_periods=1).mean()
        df['ma_5'] = df['close'].rolling(window=5, min_periods=1).mean()
        
        # Volatility indicators
        df['volatility'] = df['high'] - df['low']
        df['price_range'] = (df['high'] - df['low']) / df['close']
        
        # Momentum indicators
        df['momentum'] = df['close'].diff()
        df['roc'] = df['close'].pct_change()
        
        # Price spreads
        df['hl_spread'] = (df['high'] + df['low']) / 2
        df['oc_diff'] = df['close'] - df['open']
        
        # Average body size
        df['avg_body'] = abs(df['close'] - df['open']).rolling(window=3, min_periods=1).mean()
        
        # Trend indicator
        df['trend'] = (df['close'] - df['close'].shift(1)).apply(lambda x: 1 if x > 0 else -1 if x < 0 else 0)
        
        return df.bfill().fillna(0)
    
    def train_lstm(self, X, y, target, lookback):
        """Train PyTorch LSTM model"""
        # Reshape X to (batch, seq_len, features)
        X_tensor = torch.FloatTensor(X).unsqueeze(-1).to(self.device)
        y_tensor = torch.FloatTensor(y).unsqueeze(-1).to(self.device)
        
        # Create dataset and dataloader
        dataset = TensorDataset(X_tensor, y_tensor)
        batch_size = min(4, len(X))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Initialize model
        model = LSTMModel(input_size=1, hidden_size=64, num_layers=2).to(self.device)
        criterion = nn.HuberLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
        
        # Training loop
        model.train()
        epochs = 50  # Reduced for faster training
        for epoch in range(epochs):
            for batch_X, batch_y in dataloader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        return model, lookback
    
    def train_ensemble_model(self, X_train, y_train):
        """Train XGBoost and Gradient Boosting models"""
        # XGBoost model
        xgb_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='reg:squarederror',
            random_state=42,
            n_jobs=-1
        )
        xgb_model.fit(X_train, y_train)
        
        # Gradient Boosting model
        gbr_model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42
        )
        gbr_model.fit(X_train, y_train)
        
        return xgb_model, gbr_model
    
    def train(self, data_dict):
        """Train all models with user input data"""
        df = pd.DataFrame({
            'open': data_dict['open'],
            'high': data_dict['high'],
            'low': data_dict['low'],
            'close': data_dict['close']
        })
        
        if len(df) < 7:
            raise ValueError("Need at least 7 days of data for training")
        
        # Create technical features
        df_features = self.create_features(df)
        
        feature_cols = ['open', 'high', 'low', 'close', 'ma_3', 'ma_5', 
                       'volatility', 'price_range', 'momentum', 'roc', 
                       'hl_spread', 'oc_diff', 'avg_body', 'trend']
        
        # Train models for each OHLC component
        for target in ['open', 'high', 'low', 'close']:
            # LSTM Training
            X_lstm, y_lstm, lookback = self.prepare_sequences(df, target, lookback=5)
            
            if len(X_lstm) > 0:
                lstm_model, lb = self.train_lstm(X_lstm, y_lstm, target, lookback)
                self.lstm_models[target] = (lstm_model, lb)
            
            # Ensemble models training
            if len(df_features) > 1:
                X_ensemble = df_features[feature_cols].values[:-1]
                y_ensemble = df_features[target].values[1:]
                
                xgb_model, gbr_model = self.train_ensemble_model(X_ensemble, y_ensemble)
                self.xgb_models[target] = xgb_model
                self.gbr_models[target] = gbr_model
    
    def predict_next_day(self, data_dict):
        """Predict next day OHLC using ensemble of models"""
        df = pd.DataFrame({
            'open': data_dict['open'],
            'high': data_dict['high'],
            'low': data_dict['low'],
            'close': data_dict['close']
        })
        
        predictions = {}
        
        for target in ['open', 'high', 'low', 'close']:
            # LSTM Prediction
            lstm_model, lookback = self.lstm_models[target]
            scaled_data = self.scalers[target].transform(df[[target]].values)
            
            # Get last lookback values and reshape properly
            X_lstm = scaled_data[-lookback:, 0]  # Shape: (lookback,)
            X_lstm = torch.FloatTensor(X_lstm).reshape(1, lookback, 1).to(self.device)  # Shape: (1, lookback, 1)
            
            lstm_model.eval()
            with torch.no_grad():
                lstm_pred = lstm_model(X_lstm)
                lstm_pred = lstm_pred.cpu().numpy()[0][0]
                lstm_pred = self.scalers[target].inverse_transform([[lstm_pred]])[0][0]
            
            # Ensemble Predictions
            df_features = self.create_features(df)
            feature_cols = ['open', 'high', 'low', 'close', 'ma_3', 'ma_5', 
                           'volatility', 'price_range', 'momentum', 'roc', 
                           'hl_spread', 'oc_diff', 'avg_body', 'trend']
            X_ensemble = df_features[feature_cols].values[-1:].reshape(1, -1)
            
            xgb_pred = self.xgb_models[target].predict(X_ensemble)[0]
            gbr_pred = self.gbr_models[target].predict(X_ensemble)[0]
            
            # Weighted ensemble (LSTM: 50%, XGBoost: 30%, GBR: 20%)
            final_pred = (0.50 * lstm_pred + 0.30 * xgb_pred + 0.20 * gbr_pred)
            predictions[target] = round(float(final_pred), 2)
        
        # Ensure logical consistency of OHLC
        predictions['high'] = max(predictions['high'], predictions['open'], 
                                 predictions['close'])
        predictions['low'] = min(predictions['low'], predictions['open'], 
                                predictions['close'])
        
        return predictions
