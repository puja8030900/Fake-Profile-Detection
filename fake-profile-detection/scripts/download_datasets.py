"""
Download datasets from Kaggle (requires Kaggle API)
Alternative: Manual download links provided
"""

import os
import requests
import pandas as pd
from pathlib import Path

def download_instagram_dataset():
    """Download Instagram Fake Account Dataset"""
    print("📥 Downloading Instagram Dataset...")
    
    # Method 1: Using Kaggle API (if configured)
    # os.system("kaggle datasets download free4ever1/instagram-fake-spammer-genuine-accounts")
    
    # Method 2: Sample data creation (for demonstration)
    # Create sample data structure
    np.random.seed(42)
    n_samples = 5000
    
    insta_data = {
        'followers': np.random.randint(0, 50000, n_samples),
        'following': np.random.randint(0, 5000, n_samples),
        'posts': np.random.randint(0, 5000, n_samples),
        'bio_length': np.random.randint(0, 500, n_samples),
        'username_length': np.random.randint(3, 30, n_samples),
        'profile_pic': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
        'label': np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    }
    
    # Make fake accounts have different patterns
    fake_indices = np.where(np.array(insta_data['label']) == 1)[0]
    insta_data['followers'][fake_indices] = np.random.randint(0, 1000, len(fake_indices))
    insta_data['following'][fake_indices] = np.random.randint(1000, 10000, len(fake_indices))
    insta_data['bio_length'][fake_indices] = np.random.randint(0, 50, len(fake_indices))
    
    df = pd.DataFrame(insta_data)
    df.to_csv('dataset/instagram_fake.csv', index=False)
    print(f"✅ Created Instagram dataset with {len(df)} samples")
    return df

def download_twitter_dataset():
    """Download Twitter Bot Detection Dataset"""
    print("📥 Downloading Twitter Dataset...")
    
    np.random.seed(42)
    n_samples = 4000
    
    twitter_data = {
        'followers_count': np.random.randint(0, 100000, n_samples),
        'friends_count': np.random.randint(0, 5000, n_samples),
        'statuses_count': np.random.randint(0, 10000, n_samples),
        'description_length': np.random.randint(0, 300, n_samples),
        'screen_name_length': np.random.randint(3, 20, n_samples),
        'default_profile': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'label': np.random.choice([0, 1], n_samples, p=[0.55, 0.45])
    }
    
    # Adjust for bot patterns
    bot_indices = np.where(np.array(twitter_data['label']) == 1)[0]
    twitter_data['followers_count'][bot_indices] = np.random.randint(0, 500, len(bot_indices))
    twitter_data['friends_count'][bot_indices] = np.random.randint(500, 5000, len(bot_indices))
    twitter_data['description_length'][bot_indices] = np.random.randint(0, 30, len(bot_indices))
    
    df = pd.DataFrame(twitter_data)
    df.to_csv('dataset/twitter_bots.csv', index=False)
    print(f"✅ Created Twitter dataset with {len(df)} samples")
    return df

if __name__ == "__main__":
    # Create dataset directory
    Path("dataset").mkdir(exist_ok=True)
    
    print("="*50)
    print("📊 DATASET PREPARATION")
    print("="*50)
    
    insta_df = download_instagram_dataset()
    twitter_df = download_twitter_dataset()
    
    print("\n📈 Dataset Summary:")
    print(f"Instagram: {len(insta_df)} samples")
    print(f"Twitter: {len(twitter_df)} samples")
    print("\n💡 Note: For real datasets, download from:")
    print("   - Instagram: https://www.kaggle.com/datasets/free4ever1/instagram-fake-spammer-genuine-accounts")
    print("   - Twitter: https://www.kaggle.com/datasets/goyaladi/twitter-bot-detection-dataset")