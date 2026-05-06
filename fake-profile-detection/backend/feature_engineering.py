import pandas as pd
import numpy as np

def create_advanced_features(df):
    """
    Create industry-standard features for fake profile detection
    
    These features are based on real-world patterns observed in fake accounts:
    1. Fake accounts typically follow many but have few followers (low ratio)
    2. Engagement rates are abnormally high or low
    3. Usernames often contain numbers and special characters
    4. Bios are either very short or promotional (long)
    5. Profile completeness is often low for fake accounts
    """
    print("\n🔨 Creating Advanced Features...")
    print("="*40)
    
    df_copy = df.copy()
    
    # 1. Followers-Following Ratio
    # Why: Real influencers have ratio >1, fake accounts often follow many but have few followers
    print("✓ Creating followers_following_ratio...")
    df_copy['followers_following_ratio'] = df_copy['followers'] / (df_copy['following'] + 1)
    df_copy['followers_following_ratio'] = df_copy['followers_following_ratio'].clip(0, 10)
    
    # 2. Engagement Rate Proxy
    # Why: Fake accounts show abnormal posting patterns (too frequent or too rare)
    print("✓ Creating engagement_rate_proxy...")
    df_copy['engagement_rate_proxy'] = df_copy['posts'] / (df_copy['followers'] + 1)
    df_copy['engagement_rate_proxy'] = df_copy['engagement_rate_proxy'].clip(0, 5)
    
    # 3. Username Suspicious Score
    # Why: Spammers use predictable patterns (numbers, underscores, unusual length)
    print("✓ Creating username_suspicious_score...")
    def get_username_score(length):
        if length < 4 or length > 25:
            return 1.0  # Very suspicious
        elif length < 6 or length > 18:
            return 0.6  # Moderately suspicious
        elif length < 8 or length > 15:
            return 0.3  # Slightly suspicious
        else:
            return 0.1  # Normal
        
    df_copy['username_suspicious_score'] = df_copy['username_length'].apply(get_username_score)
    
    # 4. Account Activity Score
    # Why: Bots show either hyperactive or completely inactive behavior
    print("✓ Creating account_activity_score...")
    df_copy['account_activity_score'] = (
        (df_copy['posts'] / (df_copy['posts'].max() + 1)) * 0.4 +
        (1 / (df_copy['following'] + 1)) * 0.3 +
        (df_copy['followers'] / (df_copy['followers'].max() + 1)) * 0.3
    )
    
    # 5. Bio Length Score
    # Why: Real users write meaningful bios (50-150 chars), fakes write very short or spammy long bios
    print("✓ Creating bio_length_score...")
    def get_bio_score(length):
        if 50 <= length <= 150:
            return 0.1  # Good bio length
        elif length < 20:
            return 0.8  # Too short
        elif length > 200:
            return 0.7  # Too long (spam)
        elif length < 50:
            return 0.4  # Slightly short
        else:
            return 0.3  # Slightly long
    
    df_copy['bio_length_score'] = df_copy['bio_length'].apply(get_bio_score)
    
    # 6. Profile Completeness Score
    # Why: Fake accounts often have incomplete profiles
    print("✓ Creating profile_completeness...")
    df_copy['profile_completeness'] = (
        (df_copy['profile_pic'] * 0.4) +
        ((df_copy['bio_length'] > 0).astype(int) * 0.3) +
        ((df_copy['username_length'] > 3).astype(int) * 0.3)
    )
    
    # 7. Follower-Following Difference
    # Why: Real accounts have more followers than following
    print("✓ Creating follower_following_diff...")
    df_copy['follower_following_diff'] = df_copy['followers'] - df_copy['following']
    
    # 8. Posts Per Follower Ratio
    # Why: Fake accounts often have high post count relative to followers
    print("✓ Creating posts_per_follower...")
    df_copy['posts_per_follower'] = df_copy['posts'] / (df_copy['followers'] + 1)
    df_copy['posts_per_follower'] = df_copy['posts_per_follower'].clip(0, 2)
    
    print("\n" + "="*40)
    print(f"✅ Added {df_copy.shape[1] - df.shape[1]} new features")
    print(f"Total features now: {df_copy.shape[1]}")
    
    return df_copy

def get_feature_importance_description():
    """Returns descriptions of why each feature is important"""
    return {
        'followers_following_ratio': 'Critical - Fake accounts typically have ratio < 0.5',
        'engagement_rate_proxy': 'Important - Abnormal posting patterns indicate bots',
        'username_suspicious_score': 'High - Spammers use predictable username patterns',
        'account_activity_score': 'Medium - Activity patterns distinguish humans from bots',
        'bio_length_score': 'Medium - Real users write meaningful bios',
        'profile_completeness': 'Low - But helps identify throwaway accounts',
        'follower_following_diff': 'High - Real influencers have positive difference',
        'posts_per_follower': 'Medium - Fake accounts often spam content'
    }

if __name__ == "__main__":
    # Test the feature engineering
    test_df = pd.DataFrame({
        'followers': [1000, 50, 5000],
        'following': [500, 2000, 800],
        'posts': [200, 10, 1000],
        'bio_length': [120, 15, 300],
        'username_length': [12, 5, 20],
        'profile_pic': [1, 0, 1],
        'label': [0, 1, 0]
    })
    
    enhanced_df = create_advanced_features(test_df)
    print("\n📊 Sample of engineered features:")
    print(enhanced_df[['followers_following_ratio', 'username_suspicious_score', 
                       'bio_length_score', 'profile_completeness']].head())