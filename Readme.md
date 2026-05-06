🔍 Fake Profile Detection System

A Machine Learning based web application that detects fake social media profiles using profile statistics such as followers, posts, bio length, etc.
The system includes data preprocessing, model training, backend API, and frontend UI.

📌 Project Overview

Social media platforms suffer from fake accounts, bots, and spam profiles.
This project uses Machine Learning to classify whether a profile is Real or Fake.

The system provides:

Dataset preprocessing
Feature engineering
ML model training
Flask API for prediction
Web interface for user interaction
🚀 Features

✅ Detect fake profiles using ML
✅ Instagram dataset support
✅ Telegram bot dataset included
✅ Automatic preprocessing & training script
✅ REST API for predictions
✅ Simple frontend interface
✅ One-click run script

🧠 Machine Learning Pipeline
Data Collection
Data Preprocessing
Feature Engineering
Model Training
Model Evaluation
Prediction API Deployment
📂 Project Structure
fake-profile-detection/
│
├── backend/
│   ├── app.py                  # Flask API server
│   ├── preprocess.py
│   ├── feature_engineering.py
│   └── model_utils.py
│
├── frontend/
│   ├── index.html              # UI page
│   ├── script.js               # Frontend logic
│   └── style.css               # Styling
│
├── dataset/
│   ├── instagram/
│   │   ├── train.csv
│   │   └── test.csv
│   └── telegram/
│       └── bot_detection_data.csv
│
├── model/
│   ├── fake_detector.pkl
│   ├── scaler.pkl
│   └── feature_columns.pkl
│
├── scripts/
│   ├── preprocess_data.py
│   ├── train_models.py
│   ├── evaluate_model.py
│   └── download_datasets.py
│
├── notebooks/
│   └── eda_analysis.ipynb
│
├── requirements.txt
└── run.py                      # One-click startup script
⚙️ Installation
1️⃣ Clone the repository
git clone https://github.com/your-username/fake-profile-detection.git
cd fake-profile-detection
2️⃣ Install dependencies
pip install -r requirements.txt
▶️ Run the Project (One Click)

Simply run:

python run.py

This script will automatically:

Check requirements
Verify datasets
Preprocess data
Train ML model
Start Flask backend
Open frontend in browser
🌐 Web Application

After running the project:

Backend API → http://localhost:5000

Frontend UI → opens automatically

📊 Input Features Used

The model predicts using the following profile features:

Feature	Description
followers	Number of followers
following	Number of following
posts	Total posts
bio_length	Bio text length
username_length	Username length
profile_pic	Has profile picture (Yes/No)
🔌 API Endpoints
Health Check
GET /health
Predict Fake Profile
POST /predict
Content-Type: application/json
Example Request
{
  "followers":1500,
  "following":500,
  "posts":200,
  "bio_length":120,
  "username_length":12,
  "profile_pic":"yes"
}
Example Response
{
  "prediction": "Real",
  "confidence": 0.93
}
🤖 Model Training

To manually train the model:

python scripts/preprocess_data.py
python scripts/train_models.py
python scripts/evaluate_model.py
📈 Dataset

This project uses:

Instagram fake profile dataset
Telegram bot detection dataset

Datasets are stored inside the dataset/ folder.

🧪 Jupyter Notebook

Exploratory Data Analysis available in:

notebooks/eda_analysis.ipynb
💡 Future Improvements
Deep learning model integration
Live social media scraping
Deployment on cloud (AWS/Heroku)
User authentication system
Dashboard analytics
👨‍💻 Author

Pooja
 MCA / Student Project