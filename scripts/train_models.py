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
import os
import warnings
warnings.filterwarnings('ignore')

def train_models(train_df, test_df):
    print("\n" + "="*60)
    print("MACHINE LEARNING MODEL TRAINING")
    print("="*60)
    
    feature_cols = [col for col in train_df.columns if col != 'label']
    X_train = train_df[feature_cols]
    y_train = train_df['label']
    X_test = test_df[feature_cols]
    y_test = test_df['label']
    
    print(f"\n[INFO] Training: {X_train.shape}, Test: {X_test.shape}")
    print(f"[INFO] Features: {len(feature_cols)}")
    print(f"[DIST] Train - Genuine: {(y_train==0).sum()}, Fake: {(y_train==1).sum()}")
    print(f"[DIST] Test  - Genuine: {(y_test==0).sum()}, Fake: {(y_test==1).sum()}")
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
        'XGBoost': XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6,
                                 random_state=42, eval_metric='logloss', use_label_encoder=False)
    }
    
    results = {}
    best_model = None
    best_f1 = 0
    
    print("\n" + "="*60)
    print("TRAINING MODELS")
    print("="*60)
    
    for name, model in models.items():
        print(f"\n[Training] {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring='f1').mean()
        
        results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1, 'CV': cv}
        print(f"   Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}, CV: {cv:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name
    
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    print(pd.DataFrame(results).T.round(4))
    
    print("\n" + "="*60)
    print(f"BEST MODEL: {best_model_name}")
    print("="*60)
    
    y_pred_best = best_model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_best, target_names=['Genuine','Fake']))
    
    cm = confusion_matrix(y_test, y_pred_best)
    tn, fp, fn, tp = cm.ravel()
    print("\nConfusion Matrix:")
    print(f"               Predicted")
    print(f"               Genuine  Fake")
    print(f"Actual Genuine   {tn:5d}  {fp:5d}")
    print(f"       Fake      {fn:5d}  {tp:5d}")
    
    os.makedirs('model', exist_ok=True)
    joblib.dump(best_model, 'model/fake_detector.pkl')
    joblib.dump(X_train.columns.tolist(), 'model/feature_columns.pkl')
    
    metadata = {
        'best_model': best_model_name,
        'accuracy': results[best_model_name]['Accuracy'],
        'f1_score': results[best_model_name]['F1']
    }
    joblib.dump(metadata, 'model/training_metadata.pkl')
    
    print("\n[OK] Model saved to model/fake_detector.pkl")
    return best_model, results, metadata

if __name__ == "__main__":
    train_path = 'dataset/instagram_train_processed.csv'
    test_path = 'dataset/instagram_test_processed.csv'
    if os.path.exists(train_path) and os.path.exists(test_path):
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        train_models(train_df, test_df)
        print("\n[DONE] Training complete.")
    else:
        print("[ERROR] Processed datasets not found. Run preprocessing first.")