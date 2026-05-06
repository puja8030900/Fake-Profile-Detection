import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.feature_engineering import create_advanced_features

def preprocess_dataframes(train_df, test_df):
    print("\n[STEP] Data Preprocessing Pipeline")
    print("="*50)
    
    train_processed = train_df.copy()
    test_processed = test_df.copy()
    
    numeric_cols = ['followers', 'following', 'posts', 'bio_length', 'username_length']
    for col in numeric_cols:
        if col in train_processed.columns:
            median_val = train_processed[col].median()
            train_processed[col].fillna(median_val, inplace=True)
            test_processed[col].fillna(median_val, inplace=True)
            print(f"   - {col}: filled with median ({median_val:.0f})")
    
    if 'profile_pic' in train_processed.columns:
        train_processed['profile_pic'].fillna(0, inplace=True)
        test_processed['profile_pic'].fillna(0, inplace=True)
    
    before_train = len(train_processed)
    train_processed = train_processed.drop_duplicates()
    print(f"   Training: removed {before_train - len(train_processed)} duplicates")
    
    before_test = len(test_processed)
    test_processed = test_processed.drop_duplicates()
    print(f"   Test: removed {before_test - len(test_processed)} duplicates")
    
    for col in numeric_cols:
        if col in train_processed.columns:
            Q1 = train_processed[col].quantile(0.25)
            Q3 = train_processed[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            train_processed[col] = train_processed[col].clip(lower, upper)
            test_processed[col] = test_processed[col].clip(lower, upper)
    
    scaler = StandardScaler()
    train_processed[numeric_cols] = scaler.fit_transform(train_processed[numeric_cols])
    test_processed[numeric_cols] = scaler.transform(test_processed[numeric_cols])
    print(f"   - Scaled {len(numeric_cols)} features")
    
    os.makedirs('model', exist_ok=True)
    joblib.dump(scaler, 'model/scaler.pkl')
    
    train_processed = create_advanced_features(train_processed)
    test_processed = create_advanced_features(test_processed)
    
    train_processed.to_csv('dataset/instagram_train_processed.csv', index=False)
    test_processed.to_csv('dataset/instagram_test_processed.csv', index=False)
    print("   - Saved processed datasets")
    
    return train_processed, test_processed, scaler