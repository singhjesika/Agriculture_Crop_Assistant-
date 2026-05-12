# 🌾 Agriculture Crop Assistant System

An AI-powered smart farming assistant built with Python & Streamlit that helps farmers make better decisions.

![Dashboard Preview](screenshot.png)

---

## 🚀 Features

| Feature | Description |
|---|---|
| 🌱 Crop Recommendation | Suggests best crops based on NPK, pH, temperature & rainfall |
| 🧪 Fertilizer Suggestion | Smart fertilizer advice with deficiency detection |
| 📈 Yield Prediction | Crop yield forecasting with profit & revenue calculator |
| 🍃 Disease Detection | Plant disease detection from leaf images |
| ⛅ Weather Info | Real-time weather with farming advisory |
| 🤖 AI Farm Advisor | AI chatbot supporting 11 Indian languages + English |
| 📊 Mandi Price Tracker | Live mandi prices with MSP advisory & sell timing |
| 🌊 Irrigation Scheduler | 7-day smart irrigation plan |
| 📄 Soil Report Card | Professional PDF soil health report |
| 🔄 Crop Rotation Planner | Season-wise crop rotation suggestions |
| 🧮 NPK Calculator | Calculate exact NPK fertilizer quantities |
| 📅 Crop Calendar Planner | Stage-wise crop calendar with Gantt chart |
| 🐛 Pest Alert Tracker | Pest sighting log with chemical & organic treatment |
| 💹 Farm Profit Dashboard | Track revenue, cost, profit & ROI across crops |

---

## 📸 Screenshots "C:\Users\DELL\Pictures\Screenshots\Screenshot 2026-05-12 162922.png,  "C:\Users\DELL\Pictures\Screenshots\Screenshot 2026-05-12 163014.png" , "C:\Users\DELL\Pictures\Screenshots\Screenshot 2026-05-12 164915.png" , "C:\Users\DELL\Pictures\Screenshots\Screenshot 2026-05-12 164955.png".

### Crop Recommendation & Soil Health
- Top 3 crop recommendations with confidence %
- Soil health score out of 100
- Soil nutrient profile chart (N, P, K)

### Crop Calendar Planner
- Gantt chart with live "Today" marker
- Stage-wise status (Active Now / Upcoming)
- Sowing → Harvest timeline

### Farm Profit Dashboard
- Season summary with Total Revenue, Cost, Net Profit
- ROI calculator per crop
- Best crop detection

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | Python |
| AI Chatbot | Groq AI (llama-3.3-70b) |
| Charts | Plotly |
| PDF Export | ReportLab |
| ML Models | Scikit-learn |
| Weather | OpenWeatherMap API |

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/singhjesika/Agriculture_Crop_Assistant-.git
cd Agriculture_Crop_Assistant-
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your API keys
Create `.streamlit/secrets.toml` file:
```toml
GROQ_API_KEY = "your-groq-api-key-here"
OPENWEATHER_API_KEY = "your-openweather-key-here"
```

- 🔑 Groq API (free) → https://console.groq.com
- 🌦️ OpenWeather API (free) → https://openweathermap.org/api

### 4. Run the app
```bash
python -m streamlit run crop.py
```

---

## 🌍 Supported Languages

English, Hindi, Tamil, Telugu, Marathi, Bengali, Gujarati, Kannada, Punjabi, Odia, Malayalam

---

## 📁 Project Structure
Agriculture_Crop_Assistant/
├── crop.py                  # Main Streamlit app
├── requirements.txt
├── models/
│   ├── crop_recommender.py
│   ├── fertilizer.py
│   ├── yield_predictor.py
│   └── disease_detector.py
└── services/
└── weather_service.py

---

## 👨‍💻 Developer

Made with ❤️ by [Jesika Pratap Singh](https://github.com/singhjesika)

⭐ If you found this helpful, please give it a star on GitHub!
