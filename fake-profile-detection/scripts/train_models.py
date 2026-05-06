import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def train_models(train_df, test_df):
    """
    Train multiple models using Instagram train/test datasets
    """
    print("\n" + "="*60)
    print("🤖 MACHINE LEARNING MODEL TRAINING")
    print("="*60)
    
    # Prepare features and target
    feature_cols = [col for col in train_df.columns if col != 'label']
    X_train = train_df[feature_cols]
    y_train = train_df['label']
    X_test = test_df[feature_cols]
    y_test = test_df['label']
    
    print(f"\n📊 Dataset Information:")
    print(f"   Training features: {X_train.shape}")
    print(f"   Test features: {X_test.shape}")
    print(f"   Features used: {len(feature_cols)}")
    
    # Display class distribution
    print(f"\n📈 Class Distribution:")
    print(f"   Training - Genuine: {(y_train==0).sum()}, Fake: {(y_train==1).sum()}")
    print(f"   Test - Genuine: {(y_test==0).sum()}, Fake: {(y_test==1).sum()}")
    
    # Initialize models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, C=1.0),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, 
            random_state=42, 
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2
        ),
        'XGBoost': XGBClassifier(
            n_estimators=100, 
            learning_rate=0.1, 
            max_depth=6,
            random_state=42, 
            eval_metric='logloss',
            use_label_encoder=False
        )
    }
    
    # Train and evaluate
    results = {}
    best_model = None
    best_f1 = 0
    
    print("\n" + "="*60)
    print("🚀 TRAINING MODELS")
    print("="*60)
    
    for name, model in models.items():
        print(f"\n📊 Training {name}...")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict on test set
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Cross-validation on training set
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
        
        results[name] = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'CV Mean': cv_scores.mean(),
            'CV Std': cv_scores.std()
        }
        
        print(f"   ✅ Accuracy: {accuracy:.4f}")
        print(f"   ✅ Precision: {precision:.4f}")
        print(f"   ✅ Recall: {recall:.4f}")
        print(f"   ✅ F1 Score: {f1:.4f}")
        print(f"   ✅ CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Track best model
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name
    
    # Results comparison
    print("\n" + "="*60)
    print("📊 MODEL COMPARISON TABLE")
    print("="*60)
    
    results_df = pd.DataFrame(results).T
    print(results_df.round(4))
    
    # Detailed report for best model
    print("\n" + "="*60)
    print(f"🏆 BEST MODEL: {best_model_name}")
    print("="*60)
    
    y_pred_best = best_model.predict(X_test)
    
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred_best, target_names=['Genuine', 'Fake']))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_best)
    print("\n📊 Confusion Matrix:")
    print("                 Predicted")
    print("                 Genuine  Fake")
    print(f"Actual Genuine    {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"       Fake       {cm[1,0]:5d}  {cm[1,1]:5d}")
    
    # Calculate additional metrics
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    sensitivity = tp / (tp + fn)
    
    print(f"\n📈 Additional Metrics:")
    print(f"   Sensitivity (True Positive Rate): {sensitivity:.4f}")
    print(f"   Specificity (True Negative Rate): {specificity:.4f}")
    print(f"   False Positive Rate: {(1-specificity):.4f}")
    
    # Feature importance (for tree-based models)
    if hasattr(best_model, 'feature_importances_'):
        print("\n🎯 Top 10 Most Important Features:")
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        for idx, row in feature_importance.head(10).iterrows():
            print(f"   {idx+1}. {row['feature']}: {row['importance']:.4f}")
        
        # Plot feature importance
        plt.figure(figsize=(10, 8))
        plt.barh(feature_importance['feature'][:10], feature_importance['importance'][:10])
        plt.xlabel('Importance Score')
        plt.title(f'Top 10 Features - {best_model_name}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=100)
        print("\n   ✓ Saved feature importance plot to feature_importance.png")
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Genuine', 'Fake'],
                yticklabels=['Genuine', 'Fake'])
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=100)
    print("   ✓ Saved confusion matrix to confusion_matrix.png")
    
    # Save model and artifacts
    print("\n💾 Saving model and artifacts...")
    os.makedirs('model', exist_ok=True)
    joblib.dump(best_model, 'model/fake_detector.pkl')
    joblib.dump(X_train.columns.tolist(), 'model/feature_columns.pkl')
    
    # Save training metadata
    metadata = {
        'best_model': best_model_name,
        'accuracy': results[best_model_name]['Accuracy'],
        'f1_score': results[best_model_name]['F1 Score'],
        'precision': results[best_model_name]['Precision'],
        'recall': results[best_model_name]['Recall'],
        'features_used': len(X_train.columns),
        'training_samples': len(X_train),
        'test_samples': len(X_test)
    }
    joblib.dump(metadata, 'model/training_metadata.pkl')
    
    print("   ✅ Model saved to: model/fake_detector.pkl")
    print("   ✅ Features saved to: model/feature_columns.pkl")
    print("   ✅ Metadata saved to: model/training_metadata.pkl")
    
    return best_model, results_df, metadata

if __name__ == "__main__":
    import os
    import sys
    
    # Load processed datasets
    print("📂 Loading processed datasets...")
    
    train_path = 'dataset/instagram_train_processed.csv'
    test_path = 'dataset/instagram_test_processed.csv'
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        print(f"   Loaded training data: {train_df.shape}")
        print(f"   Loaded test data: {test_df.shape}")
        
        # Train models
        model, results, metadata = train_models(train_df, test_df)
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        print(f"\n🏆 Best Model: {metadata['best_model']}")
        print(f"📈 Test Accuracy: {metadata['accuracy']:.2%}")
        print(f"📈 F1 Score: {metadata['f1_score']:.4f}")
        print("\n🚀 Next step: Run python backend/app.py to start the API")
        
    else:
        print("❌ Processed datasets not found!")
        print("Please run: python scripts/preprocess_data.py first")