import subprocess
import sys
import os
import time
import webbrowser
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scripts.load_instagram_data import load_instagram_datasets
from scripts.preprocess_data import preprocess_dataframes
from scripts.train_models import train_models

def check_requirements():
    print("Checking requirements...")
    subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], capture_output=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], capture_output=True)
    return True

def run_pipeline():
    print("Loading datasets...")
    train_df, test_df = load_instagram_datasets()
    if train_df is None or test_df is None:
        print("Dataset loading failed.")
        return False
    
    print("Preprocessing...")
    train_proc, test_proc, _ = preprocess_dataframes(train_df, test_df)
    
    print("Training...")
    model, _, _ = train_models(train_proc, test_proc)
    return True

def start_flask():
    print("\nStarting Flask backend...")
    return subprocess.Popen([sys.executable, "backend/app.py"], 
                            creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0)

def main():
    print("="*60)
    print("FAKE PROFILE DETECTION SYSTEM")
    print("="*60)
    check_requirements()
    if not run_pipeline():
        print("Pipeline failed. Exiting.")
        return
    flask_proc = start_flask()
    time.sleep(5)
    webbrowser.open("http://localhost:5000")
    print("\nSystem ready. Press Ctrl+C to stop.")
    try:
        flask_proc.wait()
    except KeyboardInterrupt:
        flask_proc.terminate()
        print("Stopped.")

if __name__ == "__main__":
    main()