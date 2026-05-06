import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess():
    """Complete data preprocessing pipeline"""
    print("🔄 Starting Data Preprocessing Pipeline...")
    print("="*50)
    
    # Load datasets
    print("📂 Loading datasets...")
    insta_df = pd.read_csv('dataset/instagram_fake.csv')
    twitter_df = pd.read_csv('dataset/twitter_bots.csv')
    
    print(f"   Instagram: {insta_df.shape[0]} rows, {insta_df.shape[1]} columns")
    print(f"   Twitter: {twitter_df.shape[0]} rows, {twitter_df.shape[1]} columns")
    
    # Standardize column names
    print("\n🔄 Standardizing column names...")
    insta_renamed = insta_df.rename(columns={
        'followers': 'followers',
        'following': 'following',
        'posts': 'posts',
        'bio_length': 'bio_length',
        'username_length': 'username_length',
        'profile_pic': 'profile_pic',
        'label': 'label'
    })
    
    twitter_renamed = twitter_df.rename(columns={
        'followers_count': 'followers',
        'friends_count': 'following',
        'statuses_count': 'posts',
        'description_length': 'bio_length',
        'screen_name_length': 'username_length',
        'default_profile': 'profile_pic',
        'label': 'label'
    })
    
    # Select common columns
    common_cols = ['followers', 'following', 'posts', 'bio_length', 'username_length', 'profile_pic', 'label']
    insta_selected = insta_renamed[common_cols]
    twitter_selected = twitter_renamed[common_cols]
    
    # Combine datasets
    print("\n🔗 Combining datasets...")
    combined_df = pd.concat([insta_selected, twitter_selected], ignore_index=True)
    print(f"   Combined shape: {combined_df.shape}")
    
    # Handle missing values
    print("\n🧹 Handling missing values...")
    missing_before = combined_df.isnull().sum().sum()
    combined_df.fillna({
        'followers': combined_df['followers'].median(),
        'following': combined_df['following'].median(),
        'posts': combined_df['posts'].median(),
        'bio_length': 0,
        'username_length': 10,
        'profile_pic': 0
    }, inplace=True)
    print(f"   Filled {missing_before} missing values")
    
    # Remove duplicates
    print("\n🗑️ Removing duplicates...")
    before = len(combined_df)
    combined_df = combined_df.drop_duplicates()
    after = len(combined_df)
    print(f"   Removed {before - after} duplicate rows")
    
    # Handle outliers using IQR
    print("\n📊 Handling outliers...")
    for col in ['followers', 'following', 'posts']:
        Q1 = combined_df[col].quantile(0.25)
        Q3 = combined_df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((combined_df[col] < lower) | (combined_df[col] > upper)).sum()
        combined_df[col] = combined_df[col].clip(lower, upper)
        print(f"   {col}: capped {outliers} outliers")
    
    # Feature scaling
    print("\n⚖️ Applying feature scaling...")
    scaler = StandardScaler()
    scale_cols = ['followers', 'following', 'posts', 'bio_length', 'username_length']
    combined_df[scale_cols] = scaler.fit_transform(combined_df[scale_cols])
    print(f"   Scaled {len(scale_cols)} features")
    
    # Save processed data
    print("\n💾 Saving processed dataset...")
    combined_df.to_csv('dataset/combined_dataset.csv', index=False)
    
    # Save scaler
    import joblib
    joblib.dump(scaler, 'model/scaler.pkl')
    print("   Saved scaler to model/scaler.pkl")
    
    # Print statistics
    print("\n" + "="*50)
    print("📊 FINAL DATASET STATISTICS")
    print("="*50)
    print(f"Total samples: {len(combined_df)}")
    print(f"Features: {len(combined_df.columns)}")
    print(f"Real accounts (0): {(combined_df['label'] == 0).sum()} ({(combined_df['label'] == 0).mean()*100:.1f}%)")
    print(f"Fake accounts (1): {(combined_df['label'] == 1).sum()} ({(combined_df['label'] == 1).mean()*100:.1f}%)")
    
    return combined_df, scaler

if __name__ == "__main__":
    df, scaler = load_and_preprocess()
    print("\n✅ Preprocessing complete! Ready for feature engineering.")