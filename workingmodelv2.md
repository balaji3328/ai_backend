import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, Lasso
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention mechanism for LSTM"""
    def __init__(self, hidden_size, num_heads=4):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.fc = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attention_weights = torch.softmax(scores, dim=-1)
        
        context = torch.matmul(attention_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        
        output = self.fc(context)
        return output


class AdvancedLSTM(nn.Module):
    """State-of-the-art LSTM with Multi-Head Attention and Residual Connections"""
    def __init__(self, input_size=1, hidden_size=256, num_layers=4, dropout=0.3):
        super(AdvancedLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Bidirectional LSTM layers
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
            bidirectional=True
        )
        
        # Multi-head attention
        self.attention = MultiHeadAttention(hidden_size * 2, num_heads=4)
        
        # Layer normalization instead of batch norm (works with batch_size=1)
        self.ln1 = nn.LayerNorm(hidden_size * 2)
        self.ln2 = nn.LayerNorm(256)
        self.ln3 = nn.LayerNorm(128)
        
        # Fully connected layers with residual connections
        self.fc1 = nn.Linear(hidden_size * 2, 256)
        self.dropout1 = nn.Dropout(dropout)
        
        self.fc2 = nn.Linear(256, 256)
        self.dropout2 = nn.Dropout(dropout)
        
        self.fc3 = nn.Linear(256, 128)
        self.dropout3 = nn.Dropout(dropout)
        
        self.fc4 = nn.Linear(128, 64)
        self.fc5 = nn.Linear(64, 32)
        self.fc6 = nn.Linear(32, 1)
        
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU(0.1)
        self.silu = nn.SiLU()
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # LSTM layers
        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(x.device)
        
        lstm_out, _ = self.lstm1(x, (h0, c0))
        
        # Multi-head attention
        attn_out = self.attention(lstm_out)
        lstm_out = lstm_out + attn_out  # Residual connection
        
        # Take last time step
        out = lstm_out[:, -1, :]
        
        # Fully connected layers with residuals
        out = self.ln1(out)
        identity = out
        
        out = self.silu(self.fc1(out))
        out = self.dropout1(out)
        out = self.ln2(out)
        
        # Residual connection
        out = self.silu(self.fc2(out))
        out = self.dropout2(out)
        out = self.ln2(out)
        
        out = self.silu(self.fc3(out))
        out = self.dropout3(out)
        out = self.ln3(out)
        
        out = self.relu(self.fc4(out))
        out = self.relu(self.fc5(out))
        out = self.fc6(out)
        
        return out


class FeatureEngineering:
    """Advanced feature engineering for financial time series"""
    
    @staticmethod
    def create_ultra_advanced_features(data):
        """Create 50+ advanced technical features"""
        df = data.copy()
        
        # ============ TREND INDICATORS ============
        
        # Multiple Moving Averages
        for window in [3, 5, 7, 10, 14]:
            df[f'sma_{window}'] = df['close'].rolling(window=window, min_periods=1).mean()
            df[f'ema_{window}'] = df['close'].ewm(span=window, adjust=False, min_periods=1).mean()
        
        # Weighted Moving Average
        df['wma_5'] = df['close'].rolling(window=5, min_periods=1).apply(
            lambda x: np.dot(x, np.arange(1, len(x) + 1)) / np.arange(1, len(x) + 1).sum()
            if len(x) == 5 else x.mean()
        )
        
        # Hull Moving Average
        wma_half = df['close'].rolling(window=5, min_periods=1).mean()
        wma_full = df['close'].rolling(window=10, min_periods=1).mean()
        df['hma'] = (2 * wma_half - wma_full)
        
        # ============ MOMENTUM INDICATORS ============
        
        # Rate of Change
        for period in [1, 3, 5, 7]:
            df[f'roc_{period}'] = df['close'].pct_change(periods=period)
            df[f'momentum_{period}'] = df['close'].diff(periods=period)
        
        # Acceleration
        df['acceleration'] = df['momentum_1'].diff()
        df['jerk'] = df['acceleration'].diff()
        
        # RSI (Relative Strength Index)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Stochastic Oscillator
        low_min = df['low'].rolling(window=14, min_periods=1).min()
        high_max = df['high'].rolling(window=14, min_periods=1).max()
        df['stoch_k'] = 100 * (df['close'] - low_min) / (high_max - low_min + 1e-10)
        df['stoch_d'] = df['stoch_k'].rolling(window=3, min_periods=1).mean()
        
        # ============ VOLATILITY INDICATORS ============
        
        # True Range and ATR
        df['true_range'] = df[['high', 'low', 'close']].apply(
            lambda x: max(x['high'] - x['low'], 
                         abs(x['high'] - x['close']), 
                         abs(x['low'] - x['close'])), axis=1
        )
        
        for window in [3, 7, 14]:
            df[f'atr_{window}'] = df['true_range'].rolling(window=window, min_periods=1).mean()
        
        # Bollinger Bands
        for window in [10, 20]:
            rolling_mean = df['close'].rolling(window=window, min_periods=1).mean()
            rolling_std = df['close'].rolling(window=window, min_periods=1).std()
            df[f'bb_upper_{window}'] = rolling_mean + (rolling_std * 2)
            df[f'bb_lower_{window}'] = rolling_mean - (rolling_std * 2)
            df[f'bb_width_{window}'] = df[f'bb_upper_{window}'] - df[f'bb_lower_{window}']
            df[f'bb_position_{window}'] = (df['close'] - df[f'bb_lower_{window}']) / (df[f'bb_width_{window}'] + 1e-10)
        
        # Historical Volatility
        df['hist_vol'] = df['close'].pct_change().rolling(window=10, min_periods=1).std()
        
        # Parkinson Volatility
        df['parkinson_vol'] = np.sqrt(
            (np.log(df['high'] / df['low']) ** 2) / (4 * np.log(2))
        )
        
        # ============ VOLUME-PRICE INDICATORS ============
        
        # Price ranges
        df['hl_range'] = df['high'] - df['low']
        df['oc_range'] = abs(df['close'] - df['open'])
        df['price_range_pct'] = df['hl_range'] / df['close']
        
        # ============ CANDLESTICK PATTERNS ============
        
        # Body and shadow sizes
        df['body_size'] = abs(df['close'] - df['open'])
        df['upper_shadow'] = df['high'] - df[['close', 'open']].max(axis=1)
        df['lower_shadow'] = df[['close', 'open']].min(axis=1) - df['low']
        df['total_shadow'] = df['upper_shadow'] + df['lower_shadow']
        
        # Body to total range ratio
        df['body_ratio'] = df['body_size'] / (df['hl_range'] + 1e-10)
        
        # Candle direction
        df['bullish'] = (df['close'] > df['open']).astype(int)
        
        # ============ PRICE POSITION INDICATORS ============
        
        # Position in range
        df['position_in_range'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)
        
        # Distance from moving averages
        for window in [3, 5, 7]:
            df[f'dist_from_sma_{window}'] = df['close'] - df[f'sma_{window}']
            df[f'dist_from_sma_{window}_pct'] = df[f'dist_from_sma_{window}'] / df['close']
        
        # ============ TREND STRENGTH ============
        
        # ADX (Average Directional Index) components
        df['high_diff'] = df['high'].diff()
        df['low_diff'] = -df['low'].diff()
        
        df['plus_dm'] = np.where((df['high_diff'] > df['low_diff']) & (df['high_diff'] > 0), 
                                 df['high_diff'], 0)
        df['minus_dm'] = np.where((df['low_diff'] > df['high_diff']) & (df['low_diff'] > 0), 
                                  df['low_diff'], 0)
        
        # Trend consistency
        df['trend_consistency'] = df['close'].rolling(window=5, min_periods=1).apply(
            lambda x: (x.diff() > 0).sum() / len(x)
        )
        
        # Linear regression slope
        df['lr_slope'] = df['close'].rolling(window=7, min_periods=3).apply(
            lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) >= 3 else 0
        )
        
        # ============ GAP ANALYSIS ============
        
        df['gap'] = df['open'] - df['close'].shift(1)
        df['gap_pct'] = df['gap'] / df['close'].shift(1)
        df['gap_filled'] = ((df['low'] <= df['close'].shift(1)) & (df['gap'] > 0)).astype(int)
        
        # ============ PRICE PATTERNS ============
        
        # Higher highs, lower lows
        df['higher_high'] = (df['high'] > df['high'].shift(1)).astype(int)
        df['lower_low'] = (df['low'] < df['low'].shift(1)).astype(int)
        df['higher_low'] = (df['low'] > df['low'].shift(1)).astype(int)
        df['lower_high'] = (df['high'] < df['high'].shift(1)).astype(int)
        
        # Inside/Outside bars
        df['inside_bar'] = ((df['high'] < df['high'].shift(1)) & 
                           (df['low'] > df['low'].shift(1))).astype(int)
        df['outside_bar'] = ((df['high'] > df['high'].shift(1)) & 
                            (df['low'] < df['low'].shift(1))).astype(int)
        
        # ============ STATISTICAL FEATURES ============
        
        # Z-score
        for window in [7, 14]:
            rolling_mean = df['close'].rolling(window=window, min_periods=1).mean()
            rolling_std = df['close'].rolling(window=window, min_periods=1).std()
            df[f'zscore_{window}'] = (df['close'] - rolling_mean) / (rolling_std + 1e-10)
        
        # Skewness and Kurtosis
        df['skewness_7'] = df['close'].rolling(window=7, min_periods=3).skew()
        df['kurtosis_7'] = df['close'].rolling(window=7, min_periods=3).kurt()
        
        # Percentile rank
        df['percentile_rank'] = df['close'].rolling(window=14, min_periods=1).apply(
            lambda x: stats.percentileofscore(x, x.iloc[-1]) if len(x) > 1 else 50
        )
        
        # ============ CYCLE INDICATORS ============
        
        # Simple cycle detection
        df['cycle_high'] = df['high'].rolling(window=5, min_periods=1).max()
        df['cycle_low'] = df['low'].rolling(window=5, min_periods=1).min()
        df['cycle_position'] = (df['close'] - df['cycle_low']) / (df['cycle_high'] - df['cycle_low'] + 1e-10)
        
        # ============ COMPOSITE INDICATORS ============
        
        # Trend + Momentum composite
        df['trend_momentum'] = df['lr_slope'] * df['roc_1']
        
        # Volatility-adjusted momentum
        df['vol_adj_momentum'] = df['momentum_1'] / (df['atr_7'] + 1e-10)
        
        # Fill NaN values
        df = df.bfill().fillna(0)
        
        # Replace inf values
        df = df.replace([np.inf, -np.inf], 0)
        
        return df


class XAUUSDPredictor:
    """Ultra-Advanced XAUUSD Price Predictor with State-of-the-art ML Techniques"""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Using device: {self.device}")
        
        # Multiple scalers for ensemble diversity
        self.scalers = {
            'open': RobustScaler(),
            'high': RobustScaler(),
            'low': RobustScaler(),
            'close': RobustScaler()
        }
        self.feature_scaler = StandardScaler()
        
        self.lstm_models = {}
        self.xgb_models = {}
        self.lgb_models = {}
        self.gbr_models = {}
        self.rf_models = {}
        self.et_models = {}
        
        self.feature_engineer = FeatureEngineering()
        
    def prepare_sequences(self, data, feature_col, lookback=10):
        """Prepare sequences with optimal lookback"""
        scaled_data = self.scalers[feature_col].fit_transform(
            data[[feature_col]].values
        )
        
        X, y = [], []
        actual_lookback = min(lookback, len(scaled_data) - 1)
        
        if actual_lookback <= 0:
            return np.array([]), np.array([]), 1
        
        for i in range(actual_lookback, len(scaled_data)):
            X.append(scaled_data[i-actual_lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        return np.array(X), np.array(y), actual_lookback
    
    def train_lstm(self, X, y, target, lookback):
        """Train advanced LSTM with attention"""
        if len(X) == 0:
            return None, lookback
        
        X_tensor = torch.FloatTensor(X).unsqueeze(-1).to(self.device)
        y_tensor = torch.FloatTensor(y).unsqueeze(-1).to(self.device)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        batch_size = max(2, min(16, len(X) // 2))  # Ensure batch_size >= 2
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        
        # Advanced model
        model = AdvancedLSTM(input_size=1, hidden_size=256, num_layers=4).to(self.device)
        criterion = nn.SmoothL1Loss()
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)
        
        # Training with gradient accumulation
        model.train()
        best_loss = float('inf')
        patience_counter = 0
        epochs = 200
        accumulation_steps = 4
        
        for epoch in range(epochs):
            epoch_loss = 0
            optimizer.zero_grad()
            
            for i, (batch_X, batch_y) in enumerate(dataloader):
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y) / accumulation_steps
                loss.backward()
                
                if (i + 1) % accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                
                epoch_loss += loss.item() * accumulation_steps
            
            avg_loss = epoch_loss / len(dataloader)
            scheduler.step()
            
            # Early stopping
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 20:
                    break
        
        return model, lookback
    
    def train_ensemble_models(self, X_train, y_train):
        """Train multiple diverse ensemble models"""
        models = {}
        
        # XGBoost - optimized for accuracy
        models['xgb'] = xgb.XGBRegressor(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1,
            objective='reg:squarederror',
            random_state=42,
            n_jobs=-1
        )
        models['xgb'].fit(X_train, y_train)
        
        # LightGBM - fast and accurate
        models['lgb'] = lgb.LGBMRegressor(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=5,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        models['lgb'].fit(X_train, y_train)
        
        # Gradient Boosting
        models['gbr'] = GradientBoostingRegressor(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.03,
            subsample=0.8,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        models['gbr'].fit(X_train, y_train)
        
        # Random Forest
        models['rf'] = RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        models['rf'].fit(X_train, y_train)
        
        # Extra Trees
        models['et'] = ExtraTreesRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        models['et'].fit(X_train, y_train)
        
        return models
    
    def train(self, data_dict):
        """Train all models with advanced feature engineering"""
        df = pd.DataFrame({
            'open': data_dict['open'],
            'high': data_dict['high'],
            'low': data_dict['low'],
            'close': data_dict['close']
        })
        
        if len(df) < 7:
            raise ValueError("Need at least 7 days of data for training")
        
        print(f"📊 Training on {len(df)} days of data...")
        
        # Create ultra-advanced features
        df_features = self.feature_engineer.create_ultra_advanced_features(df)
        
        # Select all feature columns except OHLC originals
        feature_cols = [col for col in df_features.columns 
                       if col not in ['open', 'high', 'low', 'close']]
        
        print(f"🔬 Created {len(feature_cols)} advanced features")
        
        # Train for each target
        for target in ['open', 'high', 'low', 'close']:
            print(f"🎯 Training models for {target.upper()}...")
            
            # LSTM
            X_lstm, y_lstm, lookback = self.prepare_sequences(df, target, lookback=10)
            
            if len(X_lstm) >= 2:  # Need at least 2 samples
                lstm_model, lb = self.train_lstm(X_lstm, y_lstm, target, lookback)
                if lstm_model is not None:
                    self.lstm_models[target] = (lstm_model, lb)
                    print(f"  ✅ LSTM trained successfully")
            
            # Ensemble models
            if len(df_features) > 1:
                # Prepare features including OHLC
                all_features = ['open', 'high', 'low', 'close'] + feature_cols
                X_ensemble = df_features[all_features].values[:-1]
                y_ensemble = df_features[target].values[1:]
                
                # Scale features
                X_ensemble = self.feature_scaler.fit_transform(X_ensemble)
                
                # Train all ensemble models
                models = self.train_ensemble_models(X_ensemble, y_ensemble)
                
                self.xgb_models[target] = models['xgb']
                self.lgb_models[target] = models['lgb']
                self.gbr_models[target] = models['gbr']
                self.rf_models[target] = models['rf']
                self.et_models[target] = models['et']
                
                print(f"  ✅ All ensemble models trained successfully")
        
        print("🎉 Training completed!")
    
    def predict_next_day(self, data_dict):
        """Ultra-accurate prediction with advanced stacking"""
        df = pd.DataFrame({
            'open': data_dict['open'],
            'high': data_dict['high'],
            'low': data_dict['low'],
            'close': data_dict['close']
        })
        
        print("🔮 Generating predictions...")
        
        predictions = {}
        prediction_details = {}
        
        for target in ['open', 'high', 'low', 'close']:
            model_predictions = []
            weights = []
            
            # LSTM Prediction
            if target in self.lstm_models:
                lstm_model, lookback = self.lstm_models[target]
                scaled_data = self.scalers[target].transform(df[[target]].values)
                
                X_lstm = scaled_data[-lookback:, 0]
                X_lstm = torch.FloatTensor(X_lstm).reshape(1, lookback, 1).to(self.device)
                
                lstm_model.eval()
                with torch.no_grad():
                    lstm_pred = lstm_model(X_lstm)
                    lstm_pred = lstm_pred.cpu().numpy()[0][0]
                    lstm_pred = self.scalers[target].inverse_transform([[lstm_pred]])[0][0]
                
                model_predictions.append(lstm_pred)
                weights.append(0.35)  # 35% weight
            
            # Ensemble Predictions
            df_features = self.feature_engineer.create_ultra_advanced_features(df)
            feature_cols = [col for col in df_features.columns 
                           if col not in ['open', 'high', 'low', 'close']]
            
            all_features = ['open', 'high', 'low', 'close'] + feature_cols
            X_ensemble = df_features[all_features].values[-1:].reshape(1, -1)
            X_ensemble = self.feature_scaler.transform(X_ensemble)
            
            # Get predictions from all models
            xgb_pred = self.xgb_models[target].predict(X_ensemble)[0]
            lgb_pred = self.lgb_models[target].predict(X_ensemble)[0]
            gbr_pred = self.gbr_models[target].predict(X_ensemble)[0]
            rf_pred = self.rf_models[target].predict(X_ensemble)[0]
            et_pred = self.et_models[target].predict(X_ensemble)[0]
            
            model_predictions.extend([xgb_pred, lgb_pred, gbr_pred, rf_pred, et_pred])
            weights.extend([0.20, 0.15, 0.15, 0.10, 0.05])  # Remaining 65%
            
            # Weighted ensemble
            final_pred = np.average(model_predictions, weights=weights)
            
            # Apply momentum and trend continuation
            last_values = df[target].values[-3:]
            recent_trend = (last_values[-1] - last_values[0]) / 3
            momentum_factor = 0.2
            final_pred = final_pred + (momentum_factor * recent_trend)
            
            # Store prediction details
            prediction_details[target] = {
                'models': model_predictions,
                'weights': weights,
                'final': final_pred
            }
            
            predictions[target] = round(float(final_pred), 2)
        
        # Ensure OHLC logical consistency
        predictions['high'] = max(predictions['high'], predictions['open'], predictions['close'])
        predictions['low'] = min(predictions['low'], predictions['open'], predictions['close'])
        
        # Ensure realistic price range
        recent_ranges = []
        for i in range(min(5, len(df))):
            recent_ranges.append(df['high'].iloc[-(i+1)] - df['low'].iloc[-(i+1)])
        
        avg_range = np.mean(recent_ranges) if recent_ranges else 10
        
        if predictions['high'] - predictions['low'] < avg_range * 0.3:
            mid_point = (predictions['high'] + predictions['low']) / 2
            predictions['high'] = mid_point + (avg_range * 0.4)
            predictions['low'] = mid_point - (avg_range * 0.4)
        
        if predictions['high'] - predictions['low'] > avg_range * 3:
            mid_point = (predictions['high'] + predictions['low']) / 2
            predictions['high'] = mid_point + (avg_range * 0.8)
            predictions['low'] = mid_point - (avg_range * 0.8)
        
        print("✨ Predictions generated successfully!")
        
        return predictions
