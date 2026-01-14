"""
strategy.py - NUMIN Deployment Strategy
Algorithmic Trading Strategy using LightGBM Classifier

This script runs continuously, fetching live round data and submitting predictions
to the NUMIN platform for automated trading simulation.

Assignment: Machine-learning Based Algorithmic Trading using NUMIN
Model: LightGBM Classifier (3-class: Buy=1, Sell=-1, Hold=0)
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import json
import time
from datetime import datetime
from numin import NuminAPI
import os
import sys

# =============================================================================
# CONFIGURATION
# =============================================================================

API_KEY = '23844e79-5970-f47d-9647-6053c02818c7'  # Replace with your actual NUMIN API key
MODEL_PATH = 'models/lgbm_model.txt'
FEATURES_PATH = 'models/feature_names.json'
PREDICTION_INTERVAL = 300  # Check for new rounds every 5 minutes (300 seconds)

# Trading parameters
BASE_STOP_LOSS = 0.015  # 1.5%
BASE_TARGET = 0.025     # 2.5%
T_LIMIT = 5             # Time limit (rounds)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def log(message):
    """Print timestamped log message"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{timestamp}] {message}")

def load_model_and_features():
    """Load trained model and feature names"""
    try:
        model = lgb.Booster(model_file=MODEL_PATH)
        with open(FEATURES_PATH, 'r') as f:
            feature_names = json.load(f)
        log(f"✓ Model loaded with {len(feature_names)} features")
        return model, feature_names
    except Exception as e:
        log(f"❌ Error loading model: {e}")
        sys.exit(1)

def engineer_features(df):
    """
    Add engineered features to match training data
    These must match exactly what was used during training
    """
    df_eng = df.copy()
    
    try:
        # Volatility ratio
        if 'High_n' in df.columns and 'Low_n' in df.columns and 'Close_n' in df.columns:
            df_eng['volatility_ratio'] = (df['High_n'] - df['Low_n']) / (df['Close_n'].abs() + 1e-10)
        
        # Momentum strength
        if 'MOM_30' in df.columns and 'RSI_14' in df.columns:
            df_eng['momentum_strength'] = df['MOM_30'] * (df['RSI_14'] - 50) / 50
        
        # Trend strength
        if 'MACD_12_26_9' in df.columns and 'MACDs_12_26_9' in df.columns:
            df_eng['trend_strength'] = df['MACD_12_26_9'] - df['MACDs_12_26_9']
        
        # Price momentum
        if 'Close_n_slope_5' in df.columns and 'Close_n_slope_10' in df.columns:
            df_eng['price_momentum'] = df['Close_n_slope_5'] * df['Close_n_slope_10']
        
        # Volume-price interaction
        if 'VOL_SMA_20' in df.columns and 'Close_n' in df.columns:
            df_eng['vol_price_strength'] = df['VOL_SMA_20'] * df['Close_n']
        
        # RSI extremes
        if 'RSI_14' in df.columns:
            df_eng['rsi_overbought'] = (df['RSI_14'] > 70).astype(int)
            df_eng['rsi_oversold'] = (df['RSI_14'] < 30).astype(int)
        
    except Exception as e:
        log(f"⚠️  Warning in feature engineering: {e}")
    
    return df_eng

def prepare_features(data, feature_names):
    """
    Prepare features for model prediction
    Handles missing features gracefully
    """
    # Engineer features first
    data = engineer_features(data)
    
    # Check for required features
    available_features = [f for f in feature_names if f in data.columns]
    missing_features = [f for f in feature_names if f not in data.columns]
    
    if missing_features:
        log(f"⚠️  Missing {len(missing_features)} features, using available {len(available_features)}")
    
    # Use available features
    if len(available_features) < len(feature_names) * 0.8:
        log(f"❌ Too many missing features ({len(missing_features)}), cannot make predictions")
        return None
    
    # Extract and clean features
    X = data[available_features].copy()
    X = X.fillna(X.median())  # Fill missing values with median
    
    return X

def generate_predictions(model, data, feature_names, round_no):
    """
    Generate trading predictions with stop-loss and target values
    
    Returns:
        DataFrame with columns: id, predictions, stop, target, tLimit, round_no
    """
    if data is None or data.empty:
        log("❌ No data to generate predictions")
        return None
    
    # Check for required columns
    if 'id' not in data.columns:
        log("❌ Missing 'id' column in data")
        return None
    
    # Prepare features
    X = prepare_features(data, feature_names)
    if X is None:
        return None
    
    try:
        # Get model predictions
        pred_proba = model.predict(X)
        pred_class = np.argmax(pred_proba, axis=1)
        confidences = np.max(pred_proba, axis=1)
        
        # Convert to 3-class trading signals
        # pred_class: 0 → -1 (Sell), 1 → 0 (Hold), 2 → 1 (Buy)
        predictions = pred_class.copy().astype(int)
        predictions[pred_class == 0] = -1  # Sell
        predictions[pred_class == 1] = 0   # Hold
        predictions[pred_class == 2] = 1   # Buy
        
        # Calculate dynamic stop-loss and targets based on confidence
        stops = np.zeros(len(predictions))
        targets = np.zeros(len(predictions))
        
        for i in range(len(predictions)):
            conf = confidences[i]
            
            if predictions[i] == 1:  # Buy signal
                # Higher confidence = wider stop/target (let winners run)
                stops[i] = -BASE_STOP_LOSS * (0.8 + 0.4 * conf)  # -1.2% to -1.8%
                targets[i] = BASE_TARGET * (0.8 + 0.6 * conf)     # 2.0% to 3.5%
                
            elif predictions[i] == -1:  # Sell signal (short position)
                stops[i] = BASE_STOP_LOSS * (0.8 + 0.4 * conf)
                targets[i] = -BASE_TARGET * (0.8 + 0.6 * conf)
                
            else:  # Hold signal
                stops[i] = 0
                targets[i] = 0
        
        # Create submission DataFrame
        submission = pd.DataFrame({
            'id': data['id'],
            'predictions': predictions,
            'stop': stops,
            'target': targets,
            'tLimit': T_LIMIT,
            'round_no': round_no
        })
        
        # Log prediction summary
        buy_count = (predictions == 1).sum()
        sell_count = (predictions == -1).sum()
        hold_count = (predictions == 0).sum()
        
        log(f"Predictions: {len(predictions)} total | Buy: {buy_count} | Sell: {sell_count} | Hold: {hold_count}")
        
        return submission
        
    except Exception as e:
        log(f"❌ Error generating predictions: {e}")
        return None

def submit_predictions(numin_client, predictions_df):
    """
    Submit predictions to NUMIN platform
    
    Args:
        numin_client: Initialized NuminAPI client
        predictions_df: DataFrame with predictions
    
    Returns:
        bool: True if submission successful, False otherwise
    """
    try:
        # Save predictions to CSV
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'submissions/submission_{timestamp}.csv'
        
        # Create submissions directory if it doesn't exist
        os.makedirs('submissions', exist_ok=True)
        
        predictions_df.to_csv(filename, index=False)
        log(f"✓ Predictions saved to {filename}")
        
        # Submit to NUMIN
        response = numin_client.submit_predictions(filename)
        
        log(f"✓ Submission successful! Response: {response}")
        return True
        
    except Exception as e:
        log(f"❌ Submission failed: {e}")
        return False

# =============================================================================
# MAIN STRATEGY LOOP
# =============================================================================

def run_strategy():
    """
    Main strategy execution loop
    Continuously monitors for new rounds and submits predictions
    """
    log("="*70)
    log("STARTING NUMIN TRADING STRATEGY")
    log("="*70)
    
    # Initialize NUMIN client
    try:
        numin_client = NuminAPI(api_key=API_KEY)
        log("✓ Connected to NUMIN API")
    except Exception as e:
        log(f"❌ Failed to connect to NUMIN API: {e}")
        sys.exit(1)
    
    # Load model
    model, feature_names = load_model_and_features()
    
    # Track last processed round to avoid duplicate submissions
    last_round_processed = None
    
    log(f"✓ Strategy initialized")
    log(f"✓ Checking for new rounds every {PREDICTION_INTERVAL} seconds")
    log("="*70)
    
    # Main loop
    while True:
        try:
            # Get current round number
            current_round = numin_client.get_current_round()
            
            # Check if this is a new round
            if current_round != last_round_processed:
                log(f"\n{'='*70}")
                log(f"NEW ROUND DETECTED: {current_round}")
                log(f"{'='*70}")
                
                # Fetch live round data
                log("Fetching round data...")
                round_data = numin_client.get_data(data_type='round')
                
                if round_data is None or round_data.empty:
                    log("⚠️  No round data available, waiting for next round")
                else:
                    log(f"✓ Received {len(round_data)} instruments")
                    
                    # Generate predictions
                    log("Generating predictions...")
                    predictions = generate_predictions(
                        model, 
                        round_data, 
                        feature_names, 
                        current_round
                    )
                    
                    if predictions is not None:
                        # Submit predictions
                        log("Submitting predictions to NUMIN...")
                        success = submit_predictions(numin_client, predictions)
                        
                        if success:
                            last_round_processed = current_round
                            log(f"✓ Round {current_round} processed successfully")
                        else:
                            log(f"⚠️  Failed to submit round {current_round}")
                    else:
                        log("⚠️  Failed to generate predictions")
                
                log(f"{'='*70}\n")
            
            else:
                # Same round, wait
                log(f"Current round: {current_round} (already processed), waiting...")
            
            # Wait before checking again
            time.sleep(PREDICTION_INTERVAL)
            
        except KeyboardInterrupt:
            log("\n" + "="*70)
            log("Strategy stopped by user")
            log("="*70)
            break
            
        except Exception as e:
            log(f"❌ Error in main loop: {e}")
            log("Waiting 60 seconds before retry...")
            time.sleep(60)

# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # Validate that API key is set
    if API_KEY == 'YOUR_API_KEY_HERE':
        print("❌ ERROR: Please set your NUMIN API_KEY in the script")
        print("   Edit strategy.py and replace 'YOUR_API_KEY_HERE' with your actual API key")
        sys.exit(1)
    
    # Validate that model files exist
    if not os.path.exists(MODEL_PATH):
        print(f"❌ ERROR: Model file not found at {MODEL_PATH}")
        sys.exit(1)
    
    if not os.path.exists(FEATURES_PATH):
        print(f"❌ ERROR: Features file not found at {FEATURES_PATH}")
        sys.exit(1)
    
    # Run the strategy
    run_strategy()