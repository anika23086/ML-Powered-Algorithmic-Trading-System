# generate_predictions.py
"""
LIVE ROUND PREDICTION GENERATOR
Fetches current round data and generates trading predictions with stop-loss/targets
Output format: id, predictions, stop, target, tLimit, round_no
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import json
import os
from datetime import datetime
from numin import NuminAPI
from config import API_KEY
import io
import zipfile

# Initialize NUMIN client
numin_client = NuminAPI(api_key=API_KEY)

def load_data_from_bytesio(data_raw):
    """
    Load data from BytesIO, handling ZIP files
    Reused from data_exploration.py
    """
    if not isinstance(data_raw, io.BytesIO):
        return data_raw
    
    data_raw.seek(0)
    first_bytes = data_raw.read(2)
    data_raw.seek(0)
    
    if first_bytes == b'PK':
        print("  ✓ Detected ZIP file, extracting...")
        with zipfile.ZipFile(data_raw, 'r') as zip_ref:
            file_list = zip_ref.namelist()
            csv_file = [f for f in file_list if f.endswith('.csv')][0]
            with zip_ref.open(csv_file) as csv_data:
                data = pd.read_csv(csv_data)
                return data
    
    try:
        data_raw.seek(0)
        data = pd.read_csv(data_raw)
        return data
    except:
        try:
            data_raw.seek(0)
            data = pd.read_pickle(data_raw)
            return data
        except:
            print(f"❌ Could not parse data. Type: {type(data_raw)}")
            return None

def engineer_features(df):
    """
    Add engineered features
    Reused from feature_engineering.py
    """
    df_eng = df.copy()
    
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
    
    return df_eng

def load_model_and_features():
    """
    Load trained model and feature names
    """
    print("\n📦 Loading trained model...")
    
    if not os.path.exists('models/lgbm_model.txt'):
        raise FileNotFoundError("❌ Model file not found! Please train the model first using model_training.py")
    
    if not os.path.exists('models/feature_names.json'):
        raise FileNotFoundError("❌ Feature names file not found! Please train the model first.")
    
    model = lgb.Booster(model_file='models/lgbm_model.txt')
    
    with open('models/feature_names.json', 'r') as f:
        feature_names = json.load(f)
    
    print(f"  ✓ Model loaded successfully")
    print(f"  ✓ Features: {len(feature_names)}")
    
    return model, feature_names

def fetch_round_data():
    """
    Fetch current round data from Numin API
    """
    print("\n🌐 Fetching current round data from Numin API...")
    
    try:
        round_data_raw = numin_client.get_data(data_type='round')
        round_data = load_data_from_bytesio(round_data_raw)
        
        if round_data is None or round_data.empty:
            raise ValueError("No round data available")
        
        print(f"  ✓ Round data fetched: {round_data.shape[0]} instruments")
        
        # Check for required columns
        if 'id' not in round_data.columns:
            raise ValueError("❌ 'id' column missing from round data")
        
        return round_data
    
    except Exception as e:
        print(f"❌ Error fetching round data: {e}")
        print("\n⚠️  FALLBACK: Using validation data as mock round data for testing...")
        
        # Fallback to validation data for testing
        if os.path.exists('data/validation_data.csv'):
            round_data = pd.read_csv('data/validation_data.csv').head(100)
            print(f"  ✓ Loaded {round_data.shape[0]} samples from validation data (mock round)")
            return round_data
        else:
            raise FileNotFoundError("No round data or fallback data available!")

def validate_features(round_data, feature_names):
    """
    Validate that all required features are present
    """
    print("\n🔍 Validating features...")
    
    missing_features = [f for f in feature_names if f not in round_data.columns]
    
    if missing_features:
        print(f"⚠️  Warning: {len(missing_features)} features missing from round data:")
        for feat in missing_features[:10]:  # Show first 10
            print(f"     - {feat}")
        
        if len(missing_features) > 10:
            print(f"     ... and {len(missing_features) - 10} more")
        
        raise ValueError(f"Cannot generate predictions with missing features!")
    
    print(f"  ✓ All {len(feature_names)} features present")
    return True

def generate_predictions(model, round_data, feature_names, t_limit=5):
    """
    Generate predictions with stop-loss and targets
    
    Parameters:
    - model: Trained LightGBM model
    - round_data: DataFrame with round data
    - feature_names: List of feature names
    - t_limit: Time limit parameter (default=5)
    
    Returns:
    - submission_df: DataFrame with required columns
    """
    print("\n🎯 Generating predictions...")
    
    # Prepare features
    X = round_data[feature_names].copy()
    X = X.fillna(X.median())  # Handle any missing values
    
    # Generate predictions
    pred_proba = model.predict(X)
    pred_class = np.argmax(pred_proba, axis=1)
    confidences = np.max(pred_proba, axis=1)
    
    # Convert to signals: 0 -> -1 (Sell), 1 -> 0 (Hold), 2 -> 1 (Buy)
    predictions = pred_class.copy().astype(int)
    predictions[pred_class == 0] = -1  # Sell
    predictions[pred_class == 1] = 0   # Hold
    predictions[pred_class == 2] = 1   # Buy
    
    print(f"\n📊 Prediction Distribution:")
    print(f"  Buy (1):   {(predictions == 1).sum():4d} ({(predictions == 1).sum()/len(predictions)*100:.1f}%)")
    print(f"  Hold (0):  {(predictions == 0).sum():4d} ({(predictions == 0).sum()/len(predictions)*100:.1f}%)")
    print(f"  Sell (-1): {(predictions == -1).sum():4d} ({(predictions == -1).sum()/len(predictions)*100:.1f}%)")
    
    # Calculate confidence-based stops and targets
    base_stop = 0.015
    base_target = 0.025
    
    stops = np.zeros(len(predictions))
    targets = np.zeros(len(predictions))
    
    for i in range(len(predictions)):
        conf = confidences[i]
        
        if predictions[i] == 1:  # Buy signal
            # Stop-loss: negative (below entry)
            # Target: positive (above entry)
            stops[i] = -base_stop * (0.8 + 0.4 * conf)
            targets[i] = base_target * (0.8 + 0.6 * conf)
        
        elif predictions[i] == -1:  # Sell signal
            # Stop-loss: positive (above entry, since we're short)
            # Target: negative (below entry, since we're short)
            stops[i] = base_stop * (0.8 + 0.4 * conf)
            targets[i] = -base_target * (0.8 + 0.6 * conf)
        
        else:  # Hold signal (no position)
            stops[i] = 0
            targets[i] = 0
    
    # Get round number (if available)
    if 'round_no' in round_data.columns:
        round_no = round_data['round_no'].iloc[0] if not round_data['round_no'].isna().all() else 1
    else:
        round_no = 1  # Default
        print(f"  ⚠️  'round_no' not in data, using default: {round_no}")
    
    # Create submission DataFrame
    submission_df = pd.DataFrame({
        'id': round_data['id'],
        'predictions': predictions,
        'stop': stops,
        'target': targets,
        'tLimit': t_limit,
        'round_no': int(round_no)
    })
    
    print(f"\n✓ Generated {len(submission_df)} predictions")
    
    return submission_df

def validate_submission(submission_df):
    """
    Validate submission format
    """
    print("\n✅ Validating submission format...")
    
    required_cols = ['id', 'predictions', 'stop', 'target', 'tLimit', 'round_no']
    missing_cols = [col for col in required_cols if col not in submission_df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Check value ranges
    assert submission_df['predictions'].isin([-1, 0, 1]).all(), "Predictions must be -1, 0, or 1"
    assert submission_df['tLimit'].notna().all(), "tLimit cannot have NaN values"
    assert submission_df['round_no'].notna().all(), "round_no cannot have NaN values"
    
    # Check for NaN values
    nan_counts = submission_df[required_cols].isna().sum()
    if nan_counts.any():
        print(f"⚠️  Warning: Found NaN values:")
        print(nan_counts[nan_counts > 0])
    
    print("  ✓ All required columns present")
    print("  ✓ Predictions are valid (-1, 0, 1)")
    print("  ✓ No critical NaN values")
    
    return True

def save_submission(submission_df, output_dir='submissions'):
    """
    Save submission file
    """
    os.makedirs(output_dir, exist_ok=True)
    
    round_no = submission_df['round_no'].iloc[0]
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{output_dir}/submission_round{round_no}_{timestamp}.csv"
    
    submission_df.to_csv(filename, index=False)
    
    print(f"\n💾 Submission saved: {filename}")
    
    # Also save as latest
    latest_filename = f"{output_dir}/submission_latest.csv"
    submission_df.to_csv(latest_filename, index=False)
    print(f"💾 Latest submission: {latest_filename}")
    
    return filename

def print_submission_summary(submission_df):
    """
    Print summary statistics of the submission
    """
    print("\n" + "="*70)
    print("SUBMISSION SUMMARY")
    print("="*70)
    
    print(f"\n📋 Basic Info:")
    print(f"  Total instruments: {len(submission_df)}")
    print(f"  Round number: {submission_df['round_no'].iloc[0]}")
    print(f"  Time limit (tLimit): {submission_df['tLimit'].iloc[0]}")
    
    print(f"\n🎯 Signal Distribution:")
    buy_count = (submission_df['predictions'] == 1).sum()
    hold_count = (submission_df['predictions'] == 0).sum()
    sell_count = (submission_df['predictions'] == -1).sum()
    
    print(f"  Buy (1):   {buy_count:4d} ({buy_count/len(submission_df)*100:5.1f}%)")
    print(f"  Hold (0):  {hold_count:4d} ({hold_count/len(submission_df)*100:5.1f}%)")
    print(f"  Sell (-1): {sell_count:4d} ({sell_count/len(submission_df)*100:5.1f}%)")
    
    # Active trades (Buy or Sell)
    active_trades = submission_df[submission_df['predictions'] != 0]
    
    if len(active_trades) > 0:
        print(f"\n💼 Active Trades (Buy/Sell): {len(active_trades)}")
        print(f"\n  Stop-Loss Statistics:")
        print(f"    Mean: {active_trades['stop'].mean():.4f}")
        print(f"    Min:  {active_trades['stop'].min():.4f}")
        print(f"    Max:  {active_trades['stop'].max():.4f}")
        
        print(f"\n  Target Statistics:")
        print(f"    Mean: {active_trades['target'].mean():.4f}")
        print(f"    Min:  {active_trades['target'].min():.4f}")
        print(f"    Max:  {active_trades['target'].max():.4f}")
        
        # Risk-reward ratio
        avg_risk = abs(active_trades['stop'].mean())
        avg_reward = abs(active_trades['target'].mean())
        rr_ratio = avg_reward / avg_risk if avg_risk > 0 else 0
        
        print(f"\n  Risk-Reward Ratio: {rr_ratio:.2f}")
    
    print("\n" + "="*70)

def main(t_limit=5):
    """
    Main execution function
    
    Parameters:
    - t_limit: Time limit parameter (default=5)
    """
    print("\n" + "="*70)
    print("NUMIN PREDICTION GENERATOR")
    print("="*70)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Step 1: Load model
        model, feature_names = load_model_and_features()
        
        # Step 2: Fetch round data
        round_data = fetch_round_data()
        
        # Step 3: Engineer features
        print("\n🔧 Engineering features...")
        round_data = engineer_features(round_data)
        print("  ✓ Features engineered")
        
        # Step 4: Validate features
        validate_features(round_data, feature_names)
        
        # Step 5: Generate predictions
        submission_df = generate_predictions(model, round_data, feature_names, t_limit)
        
        # Step 6: Validate submission
        validate_submission(submission_df)
        
        # Step 7: Print summary
        print_submission_summary(submission_df)
        
        # Step 8: Save submission
        filename = save_submission(submission_df)
        
        print("\n" + "="*70)
        print("✅ PREDICTION GENERATION COMPLETE!")
        print("="*70)
        print(f"\n📁 Submission file ready: {filename}")
        print("\n💡 Next steps:")
        print("   1. Review the submission summary above")
        print("   2. Submit the CSV file via Numin platform (if supported)")
        print("   3. Or use this file in your strategy.py deployment script")
        
        return submission_df
        
    except Exception as e:
        print("\n" + "="*70)
        print("❌ ERROR DURING PREDICTION GENERATION")
        print("="*70)
        print(f"\nError: {str(e)}")
        print("\n🔧 Troubleshooting:")
        print("   1. Ensure model is trained (run model_training.py)")
        print("   2. Check if round data is available from Numin API")
        print("   3. Verify all required features are present")
        print("   4. Check logs above for specific error details")
        raise

if __name__ == "__main__":
    # Run prediction generation
    submission_df = main(t_limit=5)
    
    # Optional: Display first few rows
    print("\n📄 First 10 rows of submission:")
    print(submission_df.head(10).to_string(index=False))