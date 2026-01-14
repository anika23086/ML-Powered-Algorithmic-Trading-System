# model_training.py
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns

def train_lightgbm_model(X_train, y_train, X_val, y_val):
    """
    Train LightGBM classifier with improved parameters
    """
    print("\n" + "="*60)
    print("TRAINING IMPROVED LIGHTGBM MODEL")
    print("="*60)
    
    # Improved parameters to reduce overfitting
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.03,        # Lower learning rate
        'num_leaves': 20,              # Reduced complexity
        'max_depth': 6,                # Shallower trees
        'min_child_samples': 30,       # More samples per leaf
        'subsample': 0.7,              # More regularization
        'colsample_bytree': 0.7,       # Feature sampling
        'reg_alpha': 0.3,              # L1 regularization
        'reg_lambda': 0.3,             # L2 regularization
        'scale_pos_weight': 1.5,       # Help with imbalanced classes
        'random_state': 42,
        'verbose': -1,
        'n_jobs': -1
    }
    
    # Convert labels from {-1, 0, 1} to {0, 1, 2} for LightGBM
    y_train_lgb = y_train.copy()
    y_train_lgb[y_train == -1] = 0  # Sell -> 0
    y_train_lgb[y_train == 0] = 1   # Hold -> 1
    y_train_lgb[y_train == 1] = 2   # Buy -> 2
    
    y_val_lgb = y_val.copy()
    y_val_lgb[y_val == -1] = 0
    y_val_lgb[y_val == 0] = 1
    y_val_lgb[y_val == 1] = 2
    
    # Create datasets
    train_data = lgb.Dataset(X_train, label=y_train_lgb)
    val_data = lgb.Dataset(X_val, label=y_val_lgb, reference=train_data)
    
    # Train model
    print("\nTraining model with regularization...")
    model = lgb.train(
        params,
        train_data,
        num_boost_round=300,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'val'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30),
            lgb.log_evaluation(period=30)
        ]
    )
    
    print(f"\n✓ Best iteration: {model.best_iteration}")
    print(f"✓ Best score: {model.best_score['val']['multi_logloss']:.4f}")
    
    return model

def evaluate_model(model, X_train, y_train, X_val, y_val):
    """
    Evaluate model performance with detailed metrics
    """
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Get predictions
    y_train_pred_proba = model.predict(X_train)
    y_train_pred = np.argmax(y_train_pred_proba, axis=1)
    
    y_val_pred_proba = model.predict(X_val)
    y_val_pred = np.argmax(y_val_pred_proba, axis=1)
    
    # Convert back to {-1, 0, 1}
    y_train_pred[y_train_pred == 0] = -1  # 0 -> Sell
    y_train_pred[y_train_pred == 1] = 0   # 1 -> Hold
    y_train_pred[y_train_pred == 2] = 1   # 2 -> Buy
    
    y_val_pred[y_val_pred == 0] = -1
    y_val_pred[y_val_pred == 1] = 0
    y_val_pred[y_val_pred == 2] = 1
    
    # Training accuracy
    train_acc = accuracy_score(y_train, y_train_pred)
    print(f"\nTraining Accuracy: {train_acc:.4f}")
    
    # Validation accuracy
    val_acc = accuracy_score(y_val, y_val_pred)
    print(f"Validation Accuracy: {val_acc:.4f}")
    
    # Check prediction distribution
    print("\n" + "="*60)
    print("PREDICTION DISTRIBUTION (Validation)")
    print("="*60)
    print(f"  Predicted Buy (1):   {(y_val_pred == 1).sum():4d} ({(y_val_pred == 1).sum() / len(y_val_pred) * 100:.1f}%)")
    print(f"  Predicted Hold (0):  {(y_val_pred == 0).sum():4d} ({(y_val_pred == 0).sum() / len(y_val_pred) * 100:.1f}%)")
    print(f"  Predicted Sell (-1): {(y_val_pred == -1).sum():4d} ({(y_val_pred == -1).sum() / len(y_val_pred) * 100:.1f}%)")
    
    # Classification report
    print("\n" + "="*60)
    print("VALIDATION CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_val, y_val_pred, 
                                target_names=['Sell (-1)', 'Hold (0)', 'Buy (1)'],
                                zero_division=0))
    
    # Confusion matrix
    cm = confusion_matrix(y_val, y_val_pred, labels=[-1, 0, 1])
    print("\n" + "="*60)
    print("CONFUSION MATRIX (Validation)")
    print("="*60)
    print("              Predicted")
    print("              Sell  Hold  Buy")
    print(f"Actual Sell   {cm[0][0]:4d}  {cm[0][1]:4d} {cm[0][2]:4d}")
    print(f"       Hold   {cm[1][0]:4d}  {cm[1][1]:4d} {cm[1][2]:4d}")
    print(f"       Buy    {cm[2][0]:4d}  {cm[2][1]:4d} {cm[2][2]:4d}")
    
    # Calculate per-class accuracy
    print("\n" + "="*60)
    print("PER-CLASS PERFORMANCE")
    print("="*60)
    sell_acc = cm[0][0] / cm[0].sum() if cm[0].sum() > 0 else 0
    hold_acc = cm[1][1] / cm[1].sum() if cm[1].sum() > 0 else 0
    buy_acc = cm[2][2] / cm[2].sum() if cm[2].sum() > 0 else 0
    
    print(f"Sell Recall:  {sell_acc:.2%} ({cm[0][0]}/{cm[0].sum()})")
    print(f"Hold Recall:  {hold_acc:.2%} ({cm[1][1]}/{cm[1].sum()})")
    print(f"Buy Recall:   {buy_acc:.2%} ({cm[2][2]}/{cm[2].sum()})")
    
    return y_val_pred, y_val_pred_proba

def plot_feature_importance(model, feature_names, top_n=25):
    """
    Plot top feature importances
    """
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False).head(top_n)
    
    plt.figure(figsize=(10, 10))
    plt.barh(range(len(importance_df)), importance_df['importance'])
    plt.yticks(range(len(importance_df)), importance_df['feature'])
    plt.xlabel('Importance (Gain)')
    plt.title(f'Top {top_n} Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('models/feature_importance.png', dpi=150, bbox_inches='tight')
    print("\n✓ Feature importance plot saved to models/feature_importance.png")
    plt.close()

def save_model(model, feature_names, save_dir='models'):
    """
    Save model and configuration
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    # Save LightGBM model
    model.save_model(f'{save_dir}/lgbm_model.txt')
    print(f"\n✓ Model saved to {save_dir}/lgbm_model.txt")
    
    # Save feature names
    with open(f'{save_dir}/feature_names.json', 'w') as f:
        json.dump(feature_names, f, indent=2)
    print(f"✓ Feature names saved to {save_dir}/feature_names.json")
    
    # Save model config
    config = {
        'model_type': 'LightGBM',
        'num_features': len(feature_names),
        'classes': ['Sell (-1)', 'Hold (0)', 'Buy (1)'],
        'best_iteration': model.best_iteration,
        'best_score': model.best_score
    }
    
    with open(f'{save_dir}/model_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Model config saved to {save_dir}/model_config.json")

if __name__ == "__main__":
    # Load processed data
    print("Loading processed data...")
    X_train = pd.read_csv('data/X_train.csv')
    X_val = pd.read_csv('data/X_val.csv')
    y_train = pd.read_csv('data/y_train.csv')['signal'].values
    y_val = pd.read_csv('data/y_val.csv')['signal'].values
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")
    
    # Train model
    model = train_lightgbm_model(X_train, y_train, X_val, y_val)
    
    # Evaluate model
    y_val_pred, y_val_pred_proba = evaluate_model(model, X_train, y_train, X_val, y_val)
    
    # Plot feature importance
    plot_feature_importance(model, X_train.columns.tolist())
    
    # Save model
    save_model(model, X_train.columns.tolist())
    
    print("\n" + "="*60)
    print("MODEL TRAINING COMPLETE!")
    print("="*60)
    print("\nIMPROVEMENTS MADE:")
    print("  - Lower learning rate (0.03 vs 0.05)")
    print("  - Stronger regularization (L1=0.3, L2=0.3)")
    print("  - Reduced tree complexity (depth=6, leaves=20)")
    print("  - Better class weight balancing")
    print("\nNext steps:")
    print("1. Review improved metrics above")
    print("2. If validation accuracy > 40%, proceed to backtesting")
    print("3. If still overfitting, we may need to simplify further")