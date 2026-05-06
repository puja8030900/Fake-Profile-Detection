import pandas as pd
import numpy as np
import os

def load_instagram_datasets(train_path='dataset/instagram_train.csv', 
                           test_path='dataset/instagram_test.csv'):
    """
    Load and map your Instagram CSV columns to expected names.
    """
    print("="*60)
    print("📊 LOADING INSTAGRAM DATASETS")
    print("="*60)
    
    if not os.path.exists(train_path):
        print(f"❌ Training file not found: {train_path}")
        return None, None
    if not os.path.exists(test_path):
        print(f"❌ Test file not found: {test_path}")
        return None, None
    
    # Load raw CSVs
    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)
    
    print(f"\n📂 Raw training columns: {list(train_raw.columns)}")
    print(f"📂 Raw test columns: {list(test_raw.columns)}")
    
    # Define column mapping
    column_mapping = {
        '#followers': 'followers',
        '#follows': 'following',
        '#posts': 'posts',
        'description length': 'bio_length',
        'nums/length username': 'username_length',
        'profile pic': 'profile_pic',
        'fake': 'label'
    }
    
    # Apply mapping (only columns that exist)
    train_df = train_raw.rename(columns=column_mapping)
    test_df = test_raw.rename(columns=column_mapping)
    
    # Keep only required columns
    required_cols = ['followers', 'following', 'posts', 'bio_length', 
                     'username_length', 'profile_pic', 'label']
    
    for col in required_cols:
        if col not in train_df.columns:
            # If missing, create with safe default
            if col == 'profile_pic':
                train_df[col] = 1
                test_df[col] = 1
            elif col == 'bio_length':
                train_df[col] = 50
                test_df[col] = 50
            elif col == 'username_length':
                train_df[col] = 10
                test_df[col] = 10
            else:
                train_df[col] = 0
                test_df[col] = 0
            print(f"⚠️ Column '{col}' missing – created with default values")
    
    train_df = train_df[required_cols]
    test_df = test_df[required_cols]
    
    # Ensure label is integer 0/1
    train_df['label'] = train_df['label'].astype(int)
    test_df['label'] = test_df['label'].astype(int)
    
    # Convert profile_pic to integer (in case it's string)
    train_df['profile_pic'] = train_df['profile_pic'].astype(int)
    test_df['profile_pic'] = test_df['profile_pic'].astype(int)
    
    # Clean extreme values (optional)
    for col in ['followers', 'following', 'posts']:
        train_df[col] = train_df[col].clip(0, 10_000_000)
        test_df[col] = test_df[col].clip(0, 10_000_000)
    
    print(f"\n✅ Mapped training shape: {train_df.shape}")
    print(f"✅ Mapped test shape: {test_df.shape}")
    print(f"Final columns: {list(train_df.columns)}")
    
    print(f"\n📊 Training - Genuine: {(train_df['label']==0).sum()}, Fake: {(train_df['label']==1).sum()}")
    print(f"📊 Test - Genuine: {(test_df['label']==0).sum()}, Fake: {(test_df['label']==1).sum()}")
    
    return train_df, test_df

def create_sample_data_if_needed():
    """Fallback: create sample data (should not trigger now)"""
    print("Creating sample datasets...")
    os.makedirs('dataset', exist_ok=True)
    np.random.seed(42)
    train_df = pd.DataFrame({
        'followers': np.random.randint(0, 50000, 5000),
        'following': np.random.randint(0, 5000, 5000),
        'posts': np.random.randint(0, 5000, 5000),
        'bio_length': np.random.randint(0, 500, 5000),
        'username_length': np.random.randint(3, 30, 5000),
        'profile_pic': np.random.choice([0,1], 5000, p=[0.2,0.8]),
        'label': np.random.choice([0,1], 5000, p=[0.6,0.4])
    })
    test_df = pd.DataFrame({
        'followers': np.random.randint(0, 50000, 1000),
        'following': np.random.randint(0, 5000, 1000),
        'posts': np.random.randint(0, 5000, 1000),
        'bio_length': np.random.randint(0, 500, 1000),
        'username_length': np.random.randint(3, 30, 1000),
        'profile_pic': np.random.choice([0,1], 1000, p=[0.2,0.8]),
        'label': np.random.choice([0,1], 1000, p=[0.6,0.4])
    })
    train_df.to_csv('dataset/instagram_train.csv', index=False)
    test_df.to_csv('dataset/instagram_test.csv', index=False)
    print("Sample datasets created.")