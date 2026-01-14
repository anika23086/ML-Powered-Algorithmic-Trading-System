# feature_engineering.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

def create_trading_signals(df, target_col='target_5', buy_threshold=0.001, sell_threshold=-0.001):
    """
    Convert continuous returns into discrete trading signals
    REDUCED THRESHOLDS to be more aggressive
    
    Parameters:
    - buy_threshold: Returns above this = Buy (1)
    - sell_threshold: Returns below this = Sell (-1)
    - Between thresholds = Hold (0)
    """
    signals = pd.Series(0, index=df.index)  # Default to Hold
    
    signals[df[target_col] > buy_threshold] = 1   # Buy
    signals[df[target_col] < sell_threshold] = -1  # Sell
    
    return signals

def prepare_features(df, target_col='target_5', is_training=True):
    """
    Prepare features and labels for model training
    
    Returns:
    - X: Feature matrix
    - y: Labels (if training data)
    - feature_names: List of feature column names
    """
    # Columns to exclude from features
    exclude_cols = ['id', 'era', 'target_5', 'target_10', 'target_5_val', 'target_10_val']
    
    # Get feature columns
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Create feature matrix
    X = df[feature_cols].copy()
    
    # Handle missing values (fill with median)
    X = X.fillna(X.median())
    
    if is_training:
        # Create trading signals from target
        y = create_trading_signals(df, target_col=target_col)
        
        # Remove rows where target is NaN
        valid_idx = df[target_col].notna()
        X = X[valid_idx]
        y = y[valid_idx]
        
        return X, y, feature_cols
    else:
        return X, None, feature_cols

def select_top_features(X, y, feature_names, n_features=40):
    """
    Select top features based on importance
    INCREASED to 40 features for better signal capture
    """
    from sklearn.ensemble import RandomForestClassifier
    
    print(f"\nSelecting top {n_features} features...")
    
    # Quick feature importance using Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)
    rf.fit(X, y)
    
    # Get feature importances
    importances = pd.DataFrame({
        'feature': feature_names,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 15 Most Important Features:")
    print(importances.head(15))
    
    # Select top features
    top_features = importances.head(n_features)['feature'].tolist()
    
    return top_features, importances

def engineer_additional_features(df):
    """
    Create additional features if needed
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

def print_signal_distribution(y, dataset_name="Dataset"):
    """
    Print the distribution of trading signals
    """
    print(f"\n{dataset_name} Signal Distribution:")
    print(f"  Buy (1):   {(y == 1).sum():4d} ({(y == 1).sum() / len(y) * 100:.1f}%)")
    print(f"  Hold (0):  {(y == 0).sum():4d} ({(y == 0).sum() / len(y) * 100:.1f}%)")
    print(f"  Sell (-1): {(y == -1).sum():4d} ({(y == -1).sum() / len(y) * 100:.1f}%)")
    print(f"  Total:     {len(y):4d}")

if __name__ == "__main__":
    # Load saved data
    print("Loading data...")
    train_df = pd.read_csv('data/training_data.csv')
    val_df = pd.read_csv('data/validation_data.csv')
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Validation data shape: {val_df.shape}")
    
    # Engineer additional features
    print("\nEngineering features...")
    train_df = engineer_additional_features(train_df)
    val_df = engineer_additional_features(val_df)
    
    # Prepare features and labels with LOWER THRESHOLDS
    print("\nPreparing features and labels (with adjusted thresholds)...")
    X_train, y_train, feature_names = prepare_features(train_df, target_col='target_5', is_training=True)
    X_val, y_val, _ = prepare_features(val_df, target_col='target_5', is_training=True)
    
    print(f"\nTraining features shape: {X_train.shape}")
    print(f"Validation features shape: {X_val.shape}")
    
    # Print signal distributions
    print_signal_distribution(y_train, "Training")
    print_signal_distribution(y_val, "Validation")
    
    # Select top features (increased to 40)
    top_features, feature_importances = select_top_features(X_train, y_train, feature_names, n_features=40)
    
    # Filter to top features
    X_train_selected = X_train[top_features]
    X_val_selected = X_val[top_features]
    
    print(f"\nSelected features shape: {X_train_selected.shape}")
    
    # Save processed data and feature info
    print("\nSaving processed data...")
    X_train_selected.to_csv('data/X_train.csv', index=False)
    X_val_selected.to_csv('data/X_val.csv', index=False)
    pd.Series(y_train).to_csv('data/y_train.csv', index=False, header=['signal'])
    pd.Series(y_val).to_csv('data/y_val.csv', index=False, header=['signal'])
    
    # Save feature names and importances
    with open('data/selected_features.txt', 'w') as f:
        for feat in top_features:
            f.write(f"{feat}\n")
    
    feature_importances.to_csv('data/feature_importances.csv', index=False)
    
    print("\n✓ Feature engineering complete!")
    print(f"✓ Selected {len(top_features)} features")
    print("✓ Data saved to data/ directory")
    print("\nIMPROVEMENTS MADE:")
    print("  - Reduced thresholds (0.001 vs 0.002) for more signals")
    print("  - Increased features (40 vs 30) for better learning")
    print("  - Added 5+ new engineered features")