import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')



class AttentionLSTMModel(nn.Module):
    """Enhanced LSTM with Multi-Head Attention"""
    def __init__(self, input_size=1, hidden_size=128, num_layers=3, dropout=0.3, num_heads=4):
        super(AttentionLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        self.input_proj = nn.Linear(input_size, hidden_size)
        
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        self.bn1 = nn.BatchNorm1d(hidden_size * 2)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(32)
        
        self.fc1 = nn.Linear(hidden_size * 2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 16)
        self.fc5 = nn.Linear(16, 1)
        
        self.residual1 = nn.Linear(hidden_size * 2, 128)
        self.residual2 = nn.Linear(128, 64)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.elu = nn.ELU()
        self.leaky_relu = nn.LeakyReLU(0.1)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        
        x = self.input_proj(x)
        
        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(x.device)
        
        lstm_out, _ = self.lstm(x, (h0, c0))
        attn_out, _ = self.multihead_attn(lstm_out, lstm_out, lstm_out)
        
        attention_weights = torch.softmax(self.attention(attn_out), dim=1)
        context_vector = torch.sum(attention_weights * attn_out, dim=1)
        
        out = self.bn1(context_vector)
        
        identity = self.residual1(out)
        out = self.relu(self.fc1(out))
        out = self.bn2(out)
        out = self.dropout(out)
        out = out + identity
        
        identity = self.residual2(out)
        out = self.elu(self.fc2(out))
        out = self.bn3(out)
        out = self.dropout(out)
        out = out + identity
        
        out = self.leaky_relu(self.fc3(out))
        out = self.bn4(out)
        out = self.dropout(out)
        
        out = self.relu(self.fc4(out))
        out = self.dropout(out)
        
        out = self.fc5(out)
        
        return out



class TradingPlanGenerator:
    """
    ICT Trading Plan Generator
    - Generates intraday bias (Bullish/Bearish/Neutral)
    - Asian session range sweep strategy
    - London session expectations
    - New York session targets
    - Entry, Stop Loss, and Take Profit levels
    """
    
    def __init__(self, instrument='XAUUSD'):
        self.instrument = instrument
        
        # Instrument-specific configurations
        self.configs = {
            'XAUUSD': {
                'pip_value': 0.10,
                'typical_daily_range': 15.0,
                'asian_range_factor': 0.3,
                'london_range_factor': 0.5,
                'ny_range_factor': 0.4,
                'risk_reward': 2.0,
                'spread': 0.20
            },
            'EURUSD': {
                'pip_value': 0.0001,
                'typical_daily_range': 0.0080,
                'asian_range_factor': 0.25,
                'london_range_factor': 0.55,
                'ny_range_factor': 0.35,
                'risk_reward': 2.5,
                'spread': 0.0001
            }
        }
        
        self.config = self.configs.get(instrument, self.configs['XAUUSD'])
        self.decimals = 2 if instrument == 'XAUUSD' else 5
    
    def calculate_asian_range(self, predictions, historical_data):
        """Calculate Asian session range and sweep targets"""
        config = self.config
        
        # Handle both dict and DataFrame
        if isinstance(historical_data, pd.DataFrame):
            last_close = historical_data['close'].iloc[-1]
        else:
            last_close = historical_data['close'][-1]
        
        # Predicted values
        pred_open = predictions['open']
        pred_high = predictions['high']
        pred_low = predictions['low']
        pred_close = predictions['close']
        
        # Calculate expected daily range
        pred_range = pred_high - pred_low
        
        # Asian session range
        asian_range_size = pred_range * config['asian_range_factor']
        
        # Asian range high/low based on opening price
        asian_high = pred_open + (asian_range_size / 2)
        asian_low = pred_open - (asian_range_size / 2)
        
        return {
            'asian_high': round(asian_high, self.decimals),
            'asian_low': round(asian_low, self.decimals),
            'asian_range': round(asian_range_size, self.decimals),
            'asian_midpoint': round((asian_high + asian_low) / 2, self.decimals)
        }
    
    def determine_intraday_bias(self, predictions, historical_data):
        """Determine intraday bias using ICT concepts"""
        
        # Handle both dict and DataFrame
        if isinstance(historical_data, pd.DataFrame):
            last_close = historical_data['close'].iloc[-1]
            last_high = historical_data['high'].iloc[-1]
            last_low = historical_data['low'].iloc[-1]
            prev_close_3 = historical_data['close'].iloc[-3] if len(historical_data) >= 3 else last_close
        else:
            last_close = historical_data['close'][-1]
            last_high = historical_data['high'][-1]
            last_low = historical_data['low'][-1]
            prev_close_3 = historical_data['close'][-3] if len(historical_data['close']) >= 3 else last_close
        
        pred_open = predictions['open']
        pred_close = predictions['close']
        pred_high = predictions['high']
        pred_low = predictions['low']
        
        # Calculate momentum
        price_change = pred_close - pred_open
        prev_momentum = last_close - prev_close_3
        
        # Determine bias
        if price_change > 0 and prev_momentum > 0:
            bias = "BULLISH"
            strength = "Strong" if abs(price_change / pred_open) > 0.003 else "Moderate"
        elif price_change < 0 and prev_momentum < 0:
            bias = "BEARISH"
            strength = "Strong" if abs(price_change / pred_open) > 0.003 else "Moderate"
        else:
            bias = "NEUTRAL"
            strength = "Choppy"
        
        # Calculate bias confidence
        if abs(price_change) > (pred_high - pred_low) * 0.5:
            confidence = "High"
        elif abs(price_change) > (pred_high - pred_low) * 0.3:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        return {
            'bias': bias,
            'strength': strength,
            'confidence': confidence,
            'expected_move': round(abs(price_change), self.decimals)
        }
    
    def generate_ict_asian_sweep_strategy(self, predictions, historical_data, bias_info, asian_range):
        """ICT Asian Range Sweep Strategy"""
        config = self.config
        bias = bias_info['bias']
        
        pred_open = predictions['open']
        pred_high = predictions['high']
        pred_low = predictions['low']
        pred_close = predictions['close']
        
        asian_high = asian_range['asian_high']
        asian_low = asian_range['asian_low']
        
        if bias == "BULLISH":
            sweep_target = asian_low - (config['pip_value'] * 5)
            entry_price = asian_low + (config['pip_value'] * 3)
            stop_loss = sweep_target - (config['pip_value'] * 10)
            
            tp1 = asian_high
            tp2 = pred_high
            tp3 = pred_high + (pred_high - pred_low) * 0.3
            
            # Format the wait_for message correctly
            asian_low_formatted = f"{asian_low:.{self.decimals}f}"
            
            strategy = {
                'direction': 'BUY',
                'setup': 'Asian Low Sweep',
                'wait_for': f'Price sweeps below {asian_low_formatted}',
                'entry': round(entry_price, self.decimals),
                'stop_loss': round(stop_loss, self.decimals),
                'take_profit_1': round(tp1, self.decimals),
                'take_profit_2': round(tp2, self.decimals),
                'take_profit_3': round(tp3, self.decimals),
                'risk_reward_1': round((tp1 - entry_price) / (entry_price - stop_loss), 2),
                'risk_reward_2': round((tp2 - entry_price) / (entry_price - stop_loss), 2),
                'risk_reward_3': round((tp3 - entry_price) / (entry_price - stop_loss), 2)
            }
            
        elif bias == "BEARISH":
            sweep_target = asian_high + (config['pip_value'] * 5)
            entry_price = asian_high - (config['pip_value'] * 3)
            stop_loss = sweep_target + (config['pip_value'] * 10)
            
            tp1 = asian_low
            tp2 = pred_low
            tp3 = pred_low - (pred_high - pred_low) * 0.3
            
            # Format the wait_for message correctly
            asian_high_formatted = f"{asian_high:.{self.decimals}f}"
            
            strategy = {
                'direction': 'SELL',
                'setup': 'Asian High Sweep',
                'wait_for': f'Price sweeps above {asian_high_formatted}',
                'entry': round(entry_price, self.decimals),
                'stop_loss': round(stop_loss, self.decimals),
                'take_profit_1': round(tp1, self.decimals),
                'take_profit_2': round(tp2, self.decimals),
                'take_profit_3': round(tp3, self.decimals),
                'risk_reward_1': round((entry_price - tp1) / (stop_loss - entry_price), 2),
                'risk_reward_2': round((entry_price - tp2) / (stop_loss - entry_price), 2),
                'risk_reward_3': round((entry_price - tp3) / (stop_loss - entry_price), 2)
            }
            
        else:  # NEUTRAL
            strategy = {
                'direction': 'RANGE',
                'setup': 'Range Trading',
                'wait_for': 'Clear break above/below Asian range',
                'buy_entry': round(asian_low, self.decimals),
                'sell_entry': round(asian_high, self.decimals),
                'range_midpoint': asian_range['asian_midpoint'],
                'note': 'Wait for clear directional move before entering'
            }
        
        return strategy
    
    def generate_session_targets(self, predictions, bias_info, asian_range):
        """Generate targets for London and New York sessions"""
        config = self.config
        bias = bias_info['bias']
        
        pred_open = predictions['open']
        pred_high = predictions['high']
        pred_low = predictions['low']
        pred_close = predictions['close']
        pred_range = pred_high - pred_low
        
        # London Session
        london_range = pred_range * config['london_range_factor']
        
        if bias == "BULLISH":
            london_low = asian_range['asian_midpoint']
            london_high = london_low + london_range
            london_target = pred_high
        elif bias == "BEARISH":
            london_high = asian_range['asian_midpoint']
            london_low = london_high - london_range
            london_target = pred_low
        else:
            london_high = asian_range['asian_high'] + (london_range * 0.3)
            london_low = asian_range['asian_low'] - (london_range * 0.3)
            london_target = asian_range['asian_midpoint']
        
        # New York Session
        ny_range = pred_range * config['ny_range_factor']
        
        if bias == "BULLISH":
            ny_low = london_target - (ny_range * 0.3)
            ny_high = london_target + (ny_range * 0.7)
            ny_target = pred_close
        elif bias == "BEARISH":
            ny_high = london_target + (ny_range * 0.3)
            ny_low = london_target - (ny_range * 0.7)
            ny_target = pred_close
        else:
            ny_high = london_high
            ny_low = london_low
            ny_target = pred_close
        
        return {
            'london_session': {
                'expected_high': round(london_high, self.decimals),
                'expected_low': round(london_low, self.decimals),
                'target': round(london_target, self.decimals),
                'range': round(london_range, self.decimals),
                'time': '08:00-16:00 GMT',
                'characteristics': 'High volatility, major moves'
            },
            'new_york_session': {
                'expected_high': round(ny_high, self.decimals),
                'expected_low': round(ny_low, self.decimals),
                'target': round(ny_target, self.decimals),
                'range': round(ny_range, self.decimals),
                'time': '13:00-21:00 GMT',
                'characteristics': 'Continuation or reversal'
            }
        }
    
    def generate_risk_management(self, strategy, predictions):
        """Generate risk management guidelines"""
        
        if strategy['direction'] in ['BUY', 'SELL']:
            risk_pips = abs(strategy['entry'] - strategy['stop_loss'])
            
            if self.instrument == 'XAUUSD':
                risk_pips_display = risk_pips
                unit = "$"
            else:
                risk_pips_display = risk_pips / 0.0001
                unit = "pips"
            
            return {
                'max_risk_per_trade': '1-2% of account',
                'position_sizing': 'Calculate based on account size and risk per trade',
                'risk_amount': f'{risk_pips_display:.1f} {unit}',
                'suggested_lots': {
                    'conservative': '0.01 per $1000',
                    'moderate': '0.02 per $1000',
                    'aggressive': '0.03 per $1000'
                },
                'trailing_stop': {
                    'activate_at': f'TP1 ({strategy["take_profit_1"]})',
                    'trail_by': f'{risk_pips_display * 0.5:.1f} {unit}',
                    'move_to_breakeven': 'After 50% of TP1'
                },
                'partial_profit_taking': {
                    'tp1': '30% position',
                    'tp2': '40% position',
                    'tp3': '30% position (let it run)'
                }
            }
        else:
            return {
                'max_risk_per_trade': '1% of account',
                'note': 'In ranging markets, reduce position size by 50%',
                'strategy': 'Wait for clear directional move'
            }
    
    def generate_complete_plan(self, predictions, historical_data):
        """Generate complete trading plan"""
        
        # Calculate all components
        asian_range = self.calculate_asian_range(predictions, historical_data)
        bias_info = self.determine_intraday_bias(predictions, historical_data)
        strategy = self.generate_ict_asian_sweep_strategy(
            predictions, historical_data, bias_info, asian_range
        )
        session_targets = self.generate_session_targets(predictions, bias_info, asian_range)
        risk_management = self.generate_risk_management(strategy, predictions)
        
        return {
            'instrument': self.instrument,
            'date': (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d'),
            'predicted_prices': predictions,
            'intraday_bias': bias_info,
            'asian_session': {
                'range': asian_range,
                'time': '00:00-09:00 GMT',
                'characteristics': 'Range formation, liquidity sweep setup'
            },
            'london_session': session_targets['london_session'],
            'new_york_session': session_targets['new_york_session'],
            'ict_strategy': strategy,
            'risk_management': risk_management,
            'additional_notes': self._generate_additional_notes(bias_info, predictions, historical_data)
        }
    
    def _generate_additional_notes(self, bias_info, predictions, historical_data):
        """Generate additional trading notes"""
        
        notes = []
        
        # Handle both dict and DataFrame
        if isinstance(historical_data, pd.DataFrame):
            recent_ranges = []
            for i in range(max(-5, -len(historical_data)), 0):
                recent_ranges.append(historical_data['high'].iloc[i] - historical_data['low'].iloc[i])
        else:
            recent_ranges = []
            for i in range(-5, 0):
                if abs(i) <= len(historical_data['high']):
                    recent_ranges.append(historical_data['high'][i] - historical_data['low'][i])
        
        if recent_ranges:
            avg_range = np.mean(recent_ranges)
            pred_range = predictions['high'] - predictions['low']
            
            if pred_range > avg_range * 1.3:
                notes.append("⚠️ Expected high volatility - Widen stop loss")
            elif pred_range < avg_range * 0.7:
                notes.append("📊 Expected low volatility - Tighter stops acceptable")
        
        # Bias strength notes
        if bias_info['strength'] == "Strong":
            notes.append("💪 Strong directional bias - Follow the trend")
        elif bias_info['strength'] == "Moderate":
            notes.append("⚖️ Moderate bias - Wait for confirmations")
        else:
            notes.append("🔄 Choppy conditions - Consider staying out")
        
        # Session-specific notes
        if self.instrument == 'XAUUSD':
            notes.append("🏆 Best trading: London open (08:00 GMT) and NY open (13:00 GMT)")
            notes.append("📰 Watch for economic news that impacts USD and risk sentiment")
        else:  # EURUSD
            notes.append("🏦 Best trading: London session overlap with NY (13:00-16:00 GMT)")
            notes.append("📰 Watch for ECB and Fed news, economic data releases")
        
        return notes



class EnhancedXAUUSDPredictor:
    """Enhanced Predictor with Trading Plan Generation"""
    
    def __init__(self, instrument='XAUUSD'):
        self.instrument = instrument
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
        print(f"⚡ {instrument} Model initialized on: {device_name}")
        
        self.scalers = {
            'open': RobustScaler(),
            'high': RobustScaler(),
            'low': RobustScaler(),
            'close': RobustScaler()
        }
        self.feature_scaler = RobustScaler()
        
        self.lstm_models = {}
        self.xgb_models = {}
        self.lgb_models = {}
        self.cb_models = {}
        self.gbr_models = {}
        self.rf_models = {}
        
        self.training_history = {}
        self.trading_plan_generator = TradingPlanGenerator(instrument=instrument)
        
    def prepare_sequences(self, data, feature_col, lookback=7):
        scaled_data = self.scalers[feature_col].fit_transform(
            data[[feature_col]].values
        )
        
        X, y = [], []
        actual_lookback = min(lookback, max(3, len(scaled_data) // 3))
        
        if actual_lookback <= 2:
            return np.array([]), np.array([]), 1
        
        for i in range(actual_lookback, len(scaled_data)):
            X.append(scaled_data[i-actual_lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        return np.array(X), np.array(y), actual_lookback
    
    def create_advanced_features(self, data):
        """Create 60+ technical features"""
        df = data.copy()
        
        # Moving Averages
        for window in [3, 5, 7, 10, 14, 20, 30]:
            if len(df) >= window:
                df[f'sma_{window}'] = df['close'].rolling(window=window, min_periods=1).mean()
                df[f'ema_{window}'] = df['close'].ewm(span=window, adjust=False, min_periods=1).mean()
                weights = np.arange(1, window + 1)
                df[f'wma_{window}'] = df['close'].rolling(window=window, min_periods=1).apply(
                    lambda x: np.dot(x, weights[:len(x)]) / weights[:len(x)].sum() if len(x) > 0 else 0
                )
                df[f'price_to_sma_{window}'] = df['close'] / (df[f'sma_{window}'] + 1e-10)
                df[f'price_to_ema_{window}'] = df['close'] / (df[f'ema_{window}'] + 1e-10)
                df[f'distance_sma_{window}'] = df['close'] - df[f'sma_{window}']
        
        # Momentum
        for period in [1, 3, 5, 7, 14]:
            df[f'momentum_{period}'] = df['close'].diff(period)
            df[f'roc_{period}'] = df['close'].pct_change(period) * 100
        
        # RSI
        for period in [7, 14, 21]:
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period, min_periods=1).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period, min_periods=1).mean()
            rs = gain / (loss + 1e-10)
            df[f'rsi_{period}'] = 100 - (100 / (1 + rs))
        
        # Stochastic
        for period in [14]:
            low_min = df['low'].rolling(window=period, min_periods=1).min()
            high_max = df['high'].rolling(window=period, min_periods=1).max()
            df[f'stochastic_{period}'] = 100 * (df['close'] - low_min) / (high_max - low_min + 1e-10)
        
        # Bollinger Bands
        for period in [10, 20]:
            rolling_mean = df['close'].rolling(window=period, min_periods=1).mean()
            rolling_std = df['close'].rolling(window=period, min_periods=1).std()
            df[f'bb_upper_{period}'] = rolling_mean + (rolling_std * 2)
            df[f'bb_middle_{period}'] = rolling_mean
            df[f'bb_lower_{period}'] = rolling_mean - (rolling_std * 2)
            df[f'bb_width_{period}'] = df[f'bb_upper_{period}'] - df[f'bb_lower_{period}']
            df[f'bb_position_{period}'] = (df['close'] - df[f'bb_lower_{period}']) / (df[f'bb_width_{period}'] + 1e-10)
            df[f'bb_pct_b_{period}'] = (df['close'] - df[f'bb_lower_{period}']) / (df[f'bb_width_{period}'] + 1e-10)
        
        # MACD
        ema_12 = df['close'].ewm(span=12, adjust=False, min_periods=1).mean()
        ema_26 = df['close'].ewm(span=26, adjust=False, min_periods=1).mean()
        df['macd'] = ema_12 - ema_26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False, min_periods=1).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        df['macd_diff'] = df['macd'].diff()
        
        # ATR
        df['true_range'] = df[['high', 'low', 'close']].apply(
            lambda x: max(x['high'] - x['low'], 
                         abs(x['high'] - x['close']), 
                         abs(x['low'] - x['close'])), axis=1
        )
        for period in [7, 14, 21]:
            df[f'atr_{period}'] = df['true_range'].rolling(window=period, min_periods=1).mean()
            df[f'atr_pct_{period}'] = df[f'atr_{period}'] / df['close'] * 100
        
        # Price Patterns
        df['hl_range'] = df['high'] - df['low']
        df['oc_range'] = abs(df['close'] - df['open'])
        df['hl_pct'] = df['hl_range'] / df['close'] * 100
        df['oc_pct'] = df['oc_range'] / df['close'] * 100
        df['body_to_range'] = df['oc_range'] / (df['hl_range'] + 1e-10)
        df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
        df['upper_shadow_pct'] = df['upper_shadow'] / (df['hl_range'] + 1e-10)
        df['lower_shadow_pct'] = df['lower_shadow'] / (df['hl_range'] + 1e-10)
        
        # Statistical
        for window in [5, 10, 14]:
            df[f'std_{window}'] = df['close'].rolling(window=window, min_periods=1).std()
            df[f'var_{window}'] = df['close'].rolling(window=window, min_periods=1).var()
            df[f'cv_{window}'] = df[f'std_{window}'] / (df[f'sma_{window}'] + 1e-10)
            df[f'skew_{window}'] = df['close'].rolling(window=window, min_periods=3).skew()
            df[f'kurt_{window}'] = df['close'].rolling(window=window, min_periods=4).kurt()
        
        # Z-score
        for window in [10, 20]:
            mean = df['close'].rolling(window=window, min_periods=1).mean()
            std = df['close'].rolling(window=window, min_periods=1).std()
            df[f'zscore_{window}'] = (df['close'] - mean) / (std + 1e-10)
        
        # Price Position
        for window in [7, 14, 21, 30]:
            df[f'high_max_{window}'] = df['high'].rolling(window=window, min_periods=1).max()
            df[f'low_min_{window}'] = df['low'].rolling(window=window, min_periods=1).min()
            df[f'position_{window}'] = (df['close'] - df[f'low_min_{window}']) / \
                                       (df[f'high_max_{window}'] - df[f'low_min_{window}'] + 1e-10)
        
        # Trend
        for window in [3, 5, 7]:
            df[f'trend_{window}'] = df['close'].rolling(window=window, min_periods=2).apply(
                lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) >= 2 else 0
            )
        
        # ROC of indicators
        df['rsi_roc'] = df['rsi_14'].pct_change() * 100
        df['macd_roc'] = df['macd'].pct_change() * 100
        
        # Volatility
        df['volatility_7'] = df['close'].pct_change().rolling(window=7, min_periods=1).std() * 100
        df['volatility_14'] = df['close'].pct_change().rolling(window=14, min_periods=1).std() * 100
        df['volatility_ratio'] = df['volatility_7'] / (df['volatility_14'] + 1e-10)
        
        # Lag features
        for lag in [1, 2, 3, 5, 7]:
            df[f'close_lag_{lag}'] = df['close'].shift(lag)
            df[f'high_lag_{lag}'] = df['high'].shift(lag)
            df[f'low_lag_{lag}'] = df['low'].shift(lag)
            df[f'open_lag_{lag}'] = df['open'].shift(lag)
            df[f'return_lag_{lag}'] = df['close'].pct_change(lag)
        
        # Rolling returns
        for period in [3, 5, 7]:
            df[f'return_{period}'] = df['close'].pct_change(period) * 100
            df[f'log_return_{period}'] = np.log(df['close'] / df['close'].shift(period) + 1e-10) * 100
        
        df = df.bfill().ffill().fillna(0).replace([np.inf, -np.inf], 0)
        
        return df
    
    def train_lstm(self, X, y, target, lookback):
        """Train LSTM model"""
        if len(X) < 3:
            return None, lookback
        
        X_tensor = torch.FloatTensor(X).unsqueeze(-1).to(self.device)
        y_tensor = torch.FloatTensor(y).unsqueeze(-1).to(self.device)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        batch_size = max(2, min(8, len(X) // 2))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, 
                               drop_last=True if len(X) > batch_size else False)
        
        model = AttentionLSTMModel(
            input_size=1, 
            hidden_size=128, 
            num_layers=3, 
            dropout=0.3,
            num_heads=4
        ).to(self.device)
        
        criterion = nn.SmoothL1Loss()
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
        )
        
        model.train()
        best_loss = float('inf')
        patience_counter = 0
        max_patience = 30
        max_epochs = 200
        
        for epoch in range(max_epochs):
            epoch_loss = 0
            batch_count = 0
            
            for batch_X, batch_y in dataloader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
                batch_count += 1
            
            avg_loss = epoch_loss / max(batch_count, 1)
            scheduler.step(avg_loss)
            
            if avg_loss < best_loss * 0.995:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    break
        
        self.training_history[f'{target}_lstm'] = {'best_loss': best_loss, 'epochs': epoch+1}
        return model, lookback
    
    def train_ensemble_models(self, X_train, y_train):
        """Train ensemble models"""
        models = {}
        
        models['xgb'] = xgb.XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, min_child_weight=3,
            gamma=0.1, reg_alpha=0.01, reg_lambda=1.0,
            objective='reg:squarederror', random_state=42, n_jobs=-1
        )
        models['xgb'].fit(X_train, y_train, verbose=False)
        
        models['lgb'] = lgb.LGBMRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, min_child_samples=5,
            reg_alpha=0.01, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1
        )
        models['lgb'].fit(X_train, y_train)
        
        models['cb'] = cb.CatBoostRegressor(
            iterations=200, depth=6, learning_rate=0.05,
            l2_leaf_reg=1.0, random_seed=42, verbose=False
        )
        models['cb'].fit(X_train, y_train)
        
        models['gbr'] = GradientBoostingRegressor(
            n_estimators=150, max_depth=5, learning_rate=0.05,
            subsample=0.85, min_samples_split=5, min_samples_leaf=2, random_state=42
        )
        models['gbr'].fit(X_train, y_train)
        
        models['rf'] = RandomForestRegressor(
            n_estimators=150, max_depth=10, min_samples_split=5, min_samples_leaf=2,
            max_features='sqrt', random_state=42, n_jobs=-1
        )
        models['rf'].fit(X_train, y_train)
        
        return models
    
    def train(self, data_dict):
        """Main training pipeline"""
        df = pd.DataFrame(data_dict)
        
        if len(df) < 7:
            raise ValueError("❌ Need at least 7 days of data")
        
        print(f"\n{'='*70}")
        print(f"🚀 {self.instrument} PREDICTOR - TRAINING INITIATED")
        print(f"{'='*70}\n")
        
        df_features = self.create_advanced_features(df)
        feature_cols = [col for col in df_features.columns if col not in ['open', 'high', 'low', 'close']]
        
        for idx, target in enumerate(['open', 'high', 'low', 'close'], 1):
            print(f"[{idx}/4] Training {target.upper()}...")
            
            if len(df_features) > 2:
                all_features = ['open', 'high', 'low', 'close'] + feature_cols
                X_ensemble = df_features[all_features].values[:-1]
                y_ensemble = df_features[target].values[1:]
                X_ensemble = self.feature_scaler.fit_transform(X_ensemble)
                
                models = self.train_ensemble_models(X_ensemble, y_ensemble)
                self.xgb_models[target] = models['xgb']
                self.lgb_models[target] = models['lgb']
                self.cb_models[target] = models['cb']
                self.gbr_models[target] = models['gbr']
                self.rf_models[target] = models['rf']
            
            X_lstm, y_lstm, lookback = self.prepare_sequences(df, target, lookback=7)
            if len(X_lstm) >= 3:
                lstm_model, lb = self.train_lstm(X_lstm, y_lstm, target, lookback)
                if lstm_model:
                    self.lstm_models[target] = (lstm_model, lb)
        
        print(f"\n{'='*70}")
        print(f"🏆 TRAINING COMPLETE!")
        print(f"{'='*70}\n")
    
    def predict_next_day(self, data_dict):
        """Generate predictions"""
        df = pd.DataFrame(data_dict)
        
        predictions = {}
        
        for target in ['open', 'high', 'low', 'close']:
            preds = []
            weights = []
            
            if target in self.lstm_models:
                lstm_model, lookback = self.lstm_models[target]
                scaled_data = self.scalers[target].transform(df[[target]].values)
                X_lstm = torch.FloatTensor(scaled_data[-lookback:, 0]).reshape(1, lookback, 1).to(self.device)
                
                lstm_model.eval()
                with torch.no_grad():
                    lstm_pred = lstm_model(X_lstm).cpu().numpy()[0][0]
                    lstm_pred = self.scalers[target].inverse_transform([[lstm_pred]])[0][0]
                
                preds.append(lstm_pred)
                weights.append(0.30)
            
            if target in self.xgb_models:
                df_features = self.create_advanced_features(df)
                feature_cols = [col for col in df_features.columns if col not in ['open', 'high', 'low', 'close']]
                all_features = ['open', 'high', 'low', 'close'] + feature_cols
                X_ensemble = self.feature_scaler.transform(df_features[all_features].values[-1:])
                
                xgb_pred = self.xgb_models[target].predict(X_ensemble)[0]
                lgb_pred = self.lgb_models[target].predict(X_ensemble)[0]
                cb_pred = self.cb_models[target].predict(X_ensemble)[0]
                gbr_pred = self.gbr_models[target].predict(X_ensemble)[0]
                rf_pred = self.rf_models[target].predict(X_ensemble)[0]
                
                preds.extend([xgb_pred, lgb_pred, cb_pred, gbr_pred, rf_pred])
                weights.extend([0.25, 0.20, 0.15, 0.07, 0.03])
            
            base_pred = np.average(preds, weights=weights[:len(preds)])
            
            last_vals = df[target].values[-min(5, len(df)):]
            if len(last_vals) >= 3:
                trend = np.polyfit(np.arange(len(last_vals)), last_vals, 1)[0]
                final_pred = base_pred + 0.08 * trend
            else:
                final_pred = base_pred
            
            predictions[target] = round(float(final_pred), 2 if self.instrument == 'XAUUSD' else 5)
        
        # OHLC consistency
        predictions['high'] = max(predictions['high'], predictions['open'], predictions['close'])
        predictions['low'] = min(predictions['low'], predictions['open'], predictions['close'])
        
        # Range check
        recent_ranges = [df['high'].iloc[i] - df['low'].iloc[i] for i in range(-min(7, len(df)), 0)]
        avg_range = np.mean(recent_ranges)
        current_range = predictions['high'] - predictions['low']
        
        if current_range < avg_range * 0.4:
            mid = (predictions['high'] + predictions['low']) / 2
            predictions['high'] = round(mid + avg_range * 0.5, 2 if self.instrument == 'XAUUSD' else 5)
            predictions['low'] = round(mid - avg_range * 0.5, 2 if self.instrument == 'XAUUSD' else 5)
        elif current_range > avg_range * 2.5:
            mid = (predictions['high'] + predictions['low']) / 2
            predictions['high'] = round(mid + avg_range * 1.25, 2 if self.instrument == 'XAUUSD' else 5)
            predictions['low'] = round(mid - avg_range * 1.25, 2 if self.instrument == 'XAUUSD' else 5)
        
        return predictions
    
    def predict_with_trading_plan(self, data_dict):
        """Generate predictions AND complete trading plan"""
        
        # Generate price predictions
        predictions = self.predict_next_day(data_dict)
        
        # Convert to DataFrame for plan generation
        df = pd.DataFrame(data_dict)
        
        # Generate complete trading plan
        trading_plan = self.trading_plan_generator.generate_complete_plan(predictions, df)
        
        return {
            'predictions': predictions,
            'trading_plan': trading_plan
        }



# Aliases for backward compatibility
class XAUUSDPredictor(EnhancedXAUUSDPredictor):
    """XAUUSD Predictor"""
    def __init__(self):
        super().__init__(instrument='XAUUSD')


class EURUSDPredictor(EnhancedXAUUSDPredictor):
    """EURUSD Predictor"""
    def __init__(self):
        super().__init__(instrument='EURUSD')
