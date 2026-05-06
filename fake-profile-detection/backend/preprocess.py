import pandas as pd
import numpy as np
import joblib
import os

# Global variables
scaler = None
feature_columns = None

def load_artifacts():
    """Load scaler and feature columns"""
    global scaler, feature_columns
    
    try:
        scaler = joblib.load('model/scaler.pkl')
        feature_columns = joblib.load('model/feature_columns.pkl')
        print("✅ Loaded preprocessing artifacts")
        return True
    except Exception as e:
        print(f"⚠️ Could not load artifacts: {e}")
        return False

def preprocess_single_profile(data):
    """
    Preprocess a single profile for prediction
    
    Args:
        data: Dictionary with profile attributes
            - followers: int
            - following: int
            - posts: int
            - bio_length: int
            - username_length: int
            - profile_pic: str ('yes' or 'no')
    
    Returns:
        DataFrame with preprocessed features ready for prediction
    """
    
    # Load artifacts if not loaded
    if scaler is None or feature_columns is None:
        load_artifacts()
    
    # Extract values
    followers = int(data.get('followers', 0))
    following = int(data.get('following', 0))
    posts = int(data.get('posts', 0))
    bio_length = int(data.get('bio_length', 0))
    username_length = int(data.get('username_length', 0))
    profile_pic = 1 if data.get('profile_pic', 'no') == 'yes' else 0
    
    # Create base DataFrame
    base_df = pd.DataFrame([[
        followers, following, posts, bio_length, username_length, profile_pic
    ]], columns=['followers', 'following', 'posts', 'bio_length', 'username_length', 'profile_pic'])
    
    # Apply feature engineering (same as training)
    # 1. Followers-Following Ratio
    followers_following_ratio = followers / (following + 1)
    followers_following_ratio = min(max(followers_following_ratio, 0), 10)
    
    # 2. Engagement Rate Proxy
    engagement_rate_proxy = posts / (followers + 1)
    engagement_rate_proxy = min(max(engagement_rate_proxy, 0), 5)
    
    # 3. Username Suspicious Score
    if username_length < 4 or username_length > 25:
        username_suspicious_score = 1.0
    elif username_length < 6 or username_length > 18:
        username_suspicious_score = 0.6
    elif username_length < 8 or username_length > 15:
        username_suspicious_score = 0.3
    else:
        username_suspicious_score = 0.1
    
    # 4. Account Activity Score
    max_posts = 10000
    account_activity_score = (
        (posts / (max_posts + 1)) * 0.4 +
        (1 / (following + 1)) * 0.3 +
        (followers / (followers + 1)) * 0.3
    )
    
    # 5. Bio Length Score
    if 50 <= bio_length <= 150:
        bio_length_score = 0.1
    elif bio_length < 20:
        bio_length_score = 0.8
    elif bio_length > 200:
        bio_length_score = 0.7
    elif bio_length < 50:
        bio_length_score = 0.4
    else:
        bio_length_score = 0.3
    
    # 6. Profile Completeness
    profile_completeness = (
        (profile_pic * 0.4) +
        (1 if bio_length > 0 else 0) * 0.3 +
        (1 if username_length > 3 else 0) * 0.3
    )
    
    # 7. Follower-Following Difference
    follower_following_diff = followers - following
    
    # 8. Posts Per Follower
    posts_per_follower = posts / (followers + 1)
    posts_per_follower = min(max(posts_per_follower, 0), 2)
    
    # 9. Growth Potential
    growth_potential = (
        (followers_following_ratio / 10) * 0.4 +
        (1 - username_suspicious_score) * 0.3 +
        (1 - bio_length_score) * 0.3
    )
    
    # Create complete feature vector
    feature_dict = {
        'followers': followers,
        'following': following,
        'posts': posts,
        'bio_length': bio_length,
        'username_length': username_length,
        'profile_pic': profile_pic,
        'followers_following_ratio': followers_following_ratio,
        'engagement_rate_proxy': engagement_rate_proxy,
        'username_suspicious_score': username_suspicious_score,
        'account_activity_score': account_activity_score,
        'bio_length_score': bio_length_score,
        'profile_completeness': profile_completeness,
        'follower_following_diff': follower_following_diff,
        'posts_per_follower': posts_per_follower,
        'growth_potential': growth_potential
    }
    
    # Apply scaling if scaler is available
    if scaler is not None:
        scale_cols = ['followers', 'following', 'posts', 'bio_length', 'username_length']
        try:
            scaled_values = scaler.transform([[feature_dict[col] for col in scale_cols]])
            for i, col in enumerate(scale_cols):
                feature_dict[col] = scaled_values[0][i]
        except:
            pass  # Use raw values if scaling fails
    
    # Convert to DataFrame with correct column order
    df = pd.DataFrame([feature_dict])
    
    # Ensure column order matches training
    if feature_columns is not None:
        df = df[feature_columns]
    
    return df

def get_prediction_explanation(features, prediction, confidence):
    """Generate human-readable explanation of the prediction"""
    
    explanations = []
    
    if prediction == 1:  # Fake account
        explanations.append("⚠️ This profile shows several suspicious patterns:\n")
        
        # Extract feature values (handle both DataFrame and dict)
        if hasattr(features, 'iloc'):
            ratio = features['followers_following_ratio'].iloc[0] if 'followers_following_ratio' in features else 0
            username_score = features['username_suspicious_score'].iloc[0] if 'username_suspicious_score' in features else 0
            bio_score = features['bio_length_score'].iloc[0] if 'bio_length_score' in features else 0
            profile_pic = features['profile_pic'].iloc[0] if 'profile_pic' in features else 0
            engagement = features['engagement_rate_proxy'].iloc[0] if 'engagement_rate_proxy' in features else 0
        else:
            ratio = features.get('followers_following_ratio', 0)
            username_score = features.get('username_suspicious_score', 0)
            bio_score = features.get('bio_length_score', 0)
            profile_pic = features.get('profile_pic', 0)
            engagement = features.get('engagement_rate_proxy', 0)
        
        if ratio < 0.5:
            explanations.append("• Very low followers/following ratio (follows many but has few followers)")
        if username_score > 0.6:
            explanations.append("• Unusual username pattern (length or composition is suspicious)")
        if bio_score > 0.6:
            explanations.append("• Bio length is abnormal (too short or too long)")
        if profile_pic == 0:
            explanations.append("• Missing profile picture (common in fake accounts)")
        if engagement > 3:
            explanations.append("• Abnormal engagement rate (posts too many or too few)")
            
        if len(explanations) == 1:
            explanations.append("• Multiple behavioral patterns indicate automated/spam behavior")
            
    else:  # Genuine account
        explanations.append("✅ This profile appears genuine based on:\n")
        
        if hasattr(features, 'iloc'):
            ratio = features['followers_following_ratio'].iloc[0] if 'followers_following_ratio' in features else 0
            username_score = features['username_suspicious_score'].iloc[0] if 'username_suspicious_score' in features else 0
            bio_score = features['bio_length_score'].iloc[0] if 'bio_length_score' in features else 0
            profile_pic = features['profile_pic'].iloc[0] if 'profile_pic' in features else 0
        else:
            ratio = features.get('followers_following_ratio', 0)
            username_score = features.get('username_suspicious_score', 0)
            bio_score = features.get('bio_length_score', 0)
            profile_pic = features.get('profile_pic', 0)
        
        if ratio > 1:
            explanations.append("• Healthy followers/following ratio")
        if username_score < 0.3:
            explanations.append("• Normal username pattern")
        if 0.1 <= bio_score <= 0.4:
            explanations.append("• Appropriate bio length")
        if profile_pic == 1:
            explanations.append("• Has profile picture set")
            
        if len(explanations) == 1:
            explanations.append("• Overall profile pattern matches genuine accounts")
    
    explanations.append(f"\n📊 Confidence Score: {confidence*100:.1f}%")
    explanations.append("\n💡 Recommendation: " + (
        "Verify this account through additional means before trusting content." if prediction == 1 
        else "This account shows typical genuine user behavior."
    ))
    
    return "\n".join(explanations)