#!/usr/bin/env python
"""
One-click startup script for Fake Profile Detection System with your datasets
Run: python run.py
"""

import subprocess
import sys
import os
import time
import webbrowser
import pandas as pd

def check_requirements():
    """Check if required packages are installed"""
    print("📦 Checking requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "show", "flask"], 
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("✅ Requirements already installed")
        return True
    except:
        print("⚠️ Installing requirements...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        return True

def check_datasets():
    """Check if your Instagram datasets exist"""
    print("\n📂 Checking datasets...")
    
    train_path = 'dataset/instagram_train.csv'
    test_path = 'dataset/instagram_test.csv'
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        # Load and display info
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        print(f"✅ Found training dataset: {len(train_df)} samples")
        print(f"✅ Found test dataset: {len(test_df)} samples")
        return True
    else:
        print("⚠️ Dataset files not found!")
        print("   Expected files:")
        print(f"   - {train_path}")
        print(f"   - {test_path}")
        print("\n📝 Your CSV files should have these columns:")
        print("   followers, following, posts, bio_length, username_length, profile_pic, label")
        
        response = input("\nCreate sample datasets for testing? (y/n): ")
        if response.lower() == 'y':
            from scripts.load_instagram_data import create_sample_data_if_needed
            create_sample_data_if_needed()
            return True
        return False

def run_preprocessing():
    """Run data preprocessing"""
    print("\n🔄 Running data preprocessing...")
    try:
        result = subprocess.run([sys.executable, "scripts/preprocess_data.py"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Preprocessing complete")
            return True
        else:
            print(f"❌ Preprocessing failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Preprocessing failed: {e}")
        return False

def train_model():
    """Train the ML model"""
    print("\n🤖 Training ML model...")
    try:
        result = subprocess.run([sys.executable, "scripts/train_models.py"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Model training complete")
            return True
        else:
            print(f"❌ Model training failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Model training failed: {e}")
        return False

def start_flask():
    """Start Flask backend server"""
    print("\n🌐 Starting Flask backend server...")
    original_dir = os.getcwd()
    os.chdir('backend')
    process = subprocess.Popen([sys.executable, "app.py"], 
                               stdout=subprocess.PIPE, 
                               stderr=subprocess.PIPE)
    os.chdir(original_dir)
    return process

def main():
    print("="*60)
    print("🚀 FAKE PROFILE DETECTION SYSTEM")
    print("="*60)
    print("\n📌 Using your Instagram Train/Test datasets")
    
    # Create necessary directories
    os.makedirs("dataset", exist_ok=True)
    os.makedirs("model", exist_ok=True)
    os.makedirs("notebooks", exist_ok=True)
    
    # Step 1: Check requirements
    if not check_requirements():
        print("Failed to install requirements")
        return
    
    # Step 2: Check datasets
    if not check_datasets():
        print("No datasets available. Exiting...")
        return
    
    # Step 3: Preprocess data
    if not run_preprocessing():
        print("Preprocessing failed. Exiting...")
        return
    
    # Step 4: Train model
    if not train_model():
        print("Model training failed. Exiting...")
        return
    
    # Step 5: Start Flask server
    flask_process = start_flask()
    
    # Wait for server to start
    print("\n⏳ Waiting for server to start...")
    time.sleep(5)
    
    # Open browser
    print("\n🌍 Opening web interface...")
    webbrowser.open("http://localhost:5000")
    
    frontend_path = os.path.abspath("frontend/index.html")
    if os.path.exists(frontend_path):
        webbrowser.open(f"file://{frontend_path}")
    
    print("\n" + "="*60)
    print("✅ SYSTEM READY!")
    print("="*60)
    print("📍 Backend API: http://localhost:5000")
    print("📍 Frontend UI: file://" + frontend_path)
    print("\n📊 API Test Commands:")
    print("   curl http://localhost:5000/health")
    print("   curl -X POST http://localhost:5000/predict -H 'Content-Type: application/json' -d '{\"followers\":1500,\"following\":500,\"posts\":200,\"bio_length\":120,\"username_length\":12,\"profile_pic\":\"yes\"}'")
    print("\nPress Ctrl+C to stop the server")
    print("="*60)
    
    try:
        flask_process.wait()
    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down...")
        flask_process.terminate()
        flask_process.wait()
        print("✅ System stopped")

if __name__ == "__main__":
    main()