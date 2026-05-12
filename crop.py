import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from models.crop_recommender import CropRecommender
from models.fertilizer import FertilizerAdvisor
from models.yield_predictor import YieldPredictor
from models.disease_detector import DiseaseDetector
from services.weather_service import WeatherService

st.set_page_config(page_title="🌾 Agriculture Crop Assistant", layout="wide", initial_sidebar_state="expanded")

st.title("🌾 Agriculture Crop Assistant System")

MENU_OPTIONS = [
    "🌱 Crop Recommendation",
    "🧪 Fertilizer Suggestion",
    "📈 Yield Prediction",
    "🍃 Disease Detection",
    "⛅ Weather Info",
    "🤖 AI Farm Advisor",
    "📊 Mandi Price Tracker",
    "🌊 Irrigation Scheduler",
    "📄 Soil Report Card",
    "🔄 Crop Rotation Planner",
    "🧮 NPK Calculator",
    "📅 Crop Calendar Planner",
    "🐛 Pest Alert Tracker",
    "💹 Farm Profit Dashboard",
]

menu = st.sidebar.selectbox("Select Service", MENU_OPTIONS)


@st.cache_resource
def load_crop_model():
    return CropRecommender()

@st.cache_resource
def load_fertilizer_model():
    return FertilizerAdvisor()

@st.cache_resource
def load_yield_model():
    return YieldPredictor()

@st.cache_resource
def load_disease_model():
    return DiseaseDetector()

def get_weather_service():
    try:
        key = st.secrets["OPENWEATHER_API_KEY"]
        return WeatherService(api_key=key)
    except Exception:
        return None

def get_groq_client():
    try:
        import groq
        return groq.Groq(api_key=st.secrets["GROQ_API_KEY"])
    except Exception:
        return None


if menu == "🌱 Crop Recommendation":
    st.header("🌱 Crop Recommendation")

    col1, col2 = st.columns(2)
    with col1:
        N = st.number_input("Nitrogen (kg/ha)", min_value=0, max_value=200, value=50)
        P = st.number_input("Phosphorus (kg/ha)", min_value=0, max_value=200, value=40)
        K = st.number_input("Potassium (kg/ha)", min_value=0, max_value=200, value=40)
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1, format="%.1f")
    with col2:
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=25.0, step=0.5, format="%.1f")
        humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=70)
        rainfall = st.number_input("Rainfall (mm)", min_value=0, max_value=5000, value=100)

    if st.button("🌱 Recommend Crop", use_container_width=True):
        model = load_crop_model()
        result = model.predict(N, P, K, temperature, humidity, ph, rainfall)
        health_score = model.get_soil_health_score(N, P, K, ph)

        st.success(f"🌱 Recommended Crop: **{result['best_crop']}** ({result['confidence']}% confidence)")

        st.subheader("🏆 Top 3 Crop Recommendations")
        cols = st.columns(3)
        for i, item in enumerate(result["top3"]):
            with cols[i]:
                st.metric(f"#{i+1} Choice", item["crop"], f"{item['probability']}%")

        st.subheader("🌡️ Soil Health Score")
        st.progress(int(health_score))
        if health_score >= 75:
            st.success(f"Soil Health Score: {health_score}/100 — Excellent condition")
        elif health_score >= 50:
            st.warning(f"Soil Health Score: {health_score}/100 — Moderate, can be improved")
        else:
            st.error(f"Soil Health Score: {health_score}/100 — Needs attention")

        st.subheader("📊 Soil Nutrient Profile")
        soil_df = pd.DataFrame({"Nutrient": ["N", "P", "K"], "Value (kg/ha)": [N, P, K], "Optimal": [80, 40, 40]})
        fig = px.bar(soil_df.melt(id_vars="Nutrient", var_name="Type", value_name="kg/ha"),
                     x="Nutrient", y="kg/ha", color="Type", barmode="group")
        st.plotly_chart(fig, use_container_width=True)

        if ph < 5.5:
            st.warning("⚠️ Soil too acidic — apply 2–3 t/ha lime to raise pH.")
        elif ph > 7.5:
            st.warning("⚠️ Soil too alkaline — apply gypsum or organic matter.")
        else:
            st.info("✅ Soil pH is in the healthy range for most crops.")


elif menu == "🧪 Fertilizer Suggestion":
    st.header("🧪 Fertilizer Suggestion")

    crop = st.text_input("Crop Name", placeholder="e.g. wheat, rice, maize")
    col1, col2 = st.columns(2)
    with col1:
        nitrogen = st.number_input("Nitrogen (kg/ha)", min_value=0, max_value=200, value=30)
        phosphorus = st.number_input("Phosphorus (kg/ha)", min_value=0, max_value=200, value=30)
    with col2:
        potassium = st.number_input("Potassium (kg/ha)", min_value=0, max_value=200, value=30)
        area = st.number_input("Field Area (acres)", min_value=1, max_value=1000, value=1)

    if st.button("🧪 Suggest Fertilizer", use_container_width=True):
        advisor = load_fertilizer_model()
        result = advisor.suggest(crop, nitrogen, phosphorus, potassium)

        st.success(f"🧪 Recommended: **{result['fertilizer']}**")

        col_a, col_b = st.columns(2)
        with col_a:
            st.info(f"**Application:** {result['application_time']}")
        with col_b:
            dose = result['dose_kg_per_acre']
            try:
                st.info(f"**Total for {area} acres:** {round(float(dose) * area)} kg")
            except Exception:
                st.info(f"**Dose:** {dose}")

        if result["notes"]:
            st.caption(f"💡 {result['notes']}")

        deficiencies = result.get("deficiencies", [])
        if deficiencies:
            st.subheader("⚠️ Deficiency Fixes")
            fixes = advisor.get_deficiency_fixes(deficiencies)
            for nutrient, fix in fixes.items():
                with st.expander(f"{'N' if nutrient=='N' else 'P' if nutrient=='P' else 'K'} Deficiency"):
                    st.write(f"**Chemical:** {fix['fertilizer']}")
                    st.write(f"**Organic:** {fix['organic']}")

        crop_req = advisor.get_crop_npk_requirement(crop)
        if crop_req:
            st.subheader(f"📋 {crop.capitalize()} NPK Requirements")
            req_df = pd.DataFrame({
                "Nutrient": ["N", "P", "K"],
                "Crop Need (kg/ha)": [crop_req["N"], crop_req["P"], crop_req["K"]],
                "Your Soil (kg/ha)": [nitrogen, phosphorus, potassium],
            })
            fig = px.bar(req_df.melt(id_vars="Nutrient", var_name="Type", value_name="kg/ha"),
                         x="Nutrient", y="kg/ha", color="Type", barmode="group",
                         color_discrete_map={"Crop Need (kg/ha)": "#27ae60", "Your Soil (kg/ha)": "#3498db"})
            st.plotly_chart(fig, use_container_width=True)


elif menu == "📈 Yield Prediction":
    st.header("📈 Yield Prediction")

    col1, col2 = st.columns(2)
    with col1:
        crop = st.text_input("Crop Name", placeholder="e.g. wheat, rice")
        area = st.number_input("Area (acres)", min_value=1, max_value=1000, value=1)
        rainfall = st.number_input("Rainfall (mm)", min_value=0, max_value=5000, value=100)
    with col2:
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=25.0, step=0.5, format="%.1f")
        humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=70)
        market_price = st.number_input("Market Price (₹/quintal)", min_value=0, value=2000, step=100)
        input_cost = st.number_input("Input Cost (₹)", min_value=0, value=5000, step=500)

    if st.button("📈 Predict Yield", use_container_width=True):
        yp = load_yield_model()
        result = yp.predict(crop, area, rainfall, temperature, humidity)
        predicted = result["yield_quintals"]
        source_note = " (ML model)" if result["source"] == "ml" else " (estimate)"

        st.success(f"📈 Predicted Yield: **{predicted} quintals**{source_note}")

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Predicted Yield", f"{predicted} q")
        col_b.metric("Crop Average", f"{result['crop_avg']} q")
        col_c.metric("Crop Max Possible", f"{result['crop_max']} q")

        st.subheader("💰 Profit Estimator")
        revenue = predicted * market_price
        profit = revenue - input_cost
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated Revenue", f"₹{revenue:,.0f}")
        m2.metric("Input Cost", f"₹{input_cost:,.0f}")
        m3.metric("Net Profit", f"₹{profit:,.0f}", delta="Profit" if profit > 0 else "Loss")

        st.subheader("📊 Yield Trend (Historical & Predicted)")
        trend_df = pd.DataFrame({
            "Year": result["trend_years"],
            "Yield (quintals)": result["trend_values"],
        })
        fig = px.line(trend_df, x="Year", y="Yield (quintals)", markers=True,
                      title=f"{crop.capitalize()} Yield Trend")
        fig.add_scatter(x=[2025], y=[predicted], mode="markers",
                        marker=dict(size=12, color="red", symbol="star"),
                        name="Your Prediction")
        st.plotly_chart(fig, use_container_width=True)


elif menu == "🍃 Disease Detection":
    st.header("🍃 Disease Detection")

    input_method = st.radio("Choose Input Method", ["📁 Upload Image", "📷 Use Camera"])

    if input_method == "📁 Upload Image":
        uploaded_file = st.file_uploader("🍃 Upload Leaf Image", type=["jpg", "png", "jpeg"])
    else:
        uploaded_file = st.camera_input("📷 Take a Photo of the Leaf")

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Leaf Image", use_container_width=True)
        detector = load_disease_model()
        result = detector.detect(uploaded_file)

        if "error" in result:
            st.error(f"Detection failed: {result['error']}")
        else:
            if result["is_healthy"]:
                st.success(f"✅ {result['label']} — No disease found!")
            else:
                severity_color = {"low": "info", "medium": "warning", "high": "error", "critical": "error"}.get(result["severity"], "info")
                getattr(st, severity_color)(f"⚠️ Disease Detected: **{result['label']}**")

            st.progress(min(100, int(result["confidence"])))
            st.caption(f"Confidence: {result['confidence']}%")

            if not result["is_healthy"]:
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("💊 Chemical Treatment")
                    st.write(result["chemical_treatment"])
                with col2:
                    st.subheader("🌿 Organic Treatment")
                    st.write(result["organic_treatment"])

                st.subheader("🏆 Top Detections")
                for i, item in enumerate(result.get("top3", [])):
                    st.write(f"**#{i+1}** {item['label']} — {item['confidence']}%")


elif menu == "⛅ Weather Info":
    st.header("⛅ Weather Information")

    city = st.text_input("Enter City Name", placeholder="e.g. Lucknow, Bareilly, Agra")

    if st.button("⛅ Get Weather", use_container_width=True):
        svc = get_weather_service()
        if svc is None:
            st.error("Weather API key not configured. Add OPENWEATHER_API_KEY to your .streamlit/secrets.toml file.")
        else:
            with st.spinner("Fetching weather data..."):
                weather = svc.get_weather(city)

            if not weather.get("success"):
                st.error(f"❌ {weather.get('error', 'Unknown error')}")
            else:
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("🌡️ Temperature", f"{weather['temperature']}°C", f"Feels {weather['feels_like']}°C")
                col2.metric("💧 Humidity", f"{weather['humidity']}%")
                col3.metric("🌬️ Wind Speed", f"{weather['wind_speed']} km/h")
                col4.metric("☁️ Condition", weather["description"])

                st.subheader("🌾 Farming Advisory")
                advice = svc.get_farming_advice(weather)
                for level, msg in advice:
                    getattr(st, level)(msg)

                st.subheader("📅 5-Day Forecast")
                forecast = svc.get_forecast(city)
                if forecast:
                    fc_df = pd.DataFrame(forecast)
                    fig = go.Figure()
                    fig.add_trace(go.Bar(x=fc_df["date"], y=fc_df["rain_mm"], name="Rain (mm)", yaxis="y2",
                                         marker_color="rgba(52,152,219,0.4)"))
                    fig.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["max_temp"], name="Max Temp", mode="lines+markers", line=dict(color="#e74c3c")))
                    fig.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["min_temp"], name="Min Temp", mode="lines+markers", line=dict(color="#3498db")))
                    fig.update_layout(
                        yaxis=dict(title="Temperature (°C)"),
                        yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right"),
                        hovermode="x unified", title=f"5-Day Forecast — {city.capitalize()}"
                    )
                    st.plotly_chart(fig, use_container_width=True)


elif menu == "🤖 AI Farm Advisor":
    st.header("🤖 AI Farm Advisor")
    st.caption("Ask me anything about crops, soil, pests, weather, fertilizers, or farming in India!")

    with st.sidebar:
        st.markdown("---")
        st.subheader("🌾 Farm Context (Optional)")
        ctx_state  = st.text_input("State", placeholder="e.g. Uttar Pradesh")
        ctx_crop   = st.text_input("Current Crop", placeholder="e.g. Wheat")
        ctx_area   = st.text_input("Farm Area", placeholder="e.g. 5 acres")
        ctx_season = st.selectbox("Season", ["", "Kharif (Jun–Nov)", "Rabi (Nov–Apr)", "Zaid (Apr–Jun)"])
        ctx_soil   = st.selectbox("Soil Type", ["", "Alluvial", "Black", "Red", "Laterite", "Sandy", "Clay"])
        st.markdown("---")
        st.subheader("🌐 Language")
        lang = st.selectbox("Reply in", [
            "English", "Hindi (हिंदी)", "Tamil (தமிழ்)", "Telugu (తెలుగు)",
            "Marathi (मराठी)", "Bengali (বাংলা)", "Gujarati (ગુજરાતી)",
            "Kannada (ಕನ್ನಡ)", "Punjabi (ਪੰਜਾਬੀ)", "Odia (ଓଡ଼ିଆ)", "Malayalam (മലയാളം)",
        ])
        st.markdown("---")
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.session_state.last_processed_len = 0
            st.rerun()

    ctx_parts = [f"State: {ctx_state}" if ctx_state else "",
                 f"Crop: {ctx_crop}" if ctx_crop else "",
                 f"Farm area: {ctx_area}" if ctx_area else "",
                 f"Season: {ctx_season}" if ctx_season else "",
                 f"Soil: {ctx_soil}" if ctx_soil else ""]
    context_str = ", ".join(p for p in ctx_parts if p) or "not provided"

    LANG_MAP = {
        "English": "Always reply in clear, simple English.",
        "Hindi (हिंदी)": "Always reply in Hindi (Devanagari). Use simple, rural-friendly Hindi.",
        "Tamil (தமிழ்)": "Always reply in Tamil script.",
        "Telugu (తెలుగు)": "Always reply in Telugu script.",
        "Marathi (मराठी)": "Always reply in Marathi (Devanagari).",
        "Bengali (বাংলা)": "Always reply in Bengali script.",
        "Gujarati (ગુજરાતી)": "Always reply in Gujarati script.",
        "Kannada (ಕನ್ನಡ)": "Always reply in Kannada script.",
        "Punjabi (ਪੰਜਾਬੀ)": "Always reply in Punjabi (Gurmukhi script).",
        "Odia (ଓଡ଼ିଆ)": "Always reply in Odia script.",
        "Malayalam (മലയാളം)": "Always reply in Malayalam script.",
    }
    lang_instruction = LANG_MAP.get(lang, "Always reply in clear, simple English.")

    SYSTEM_PROMPT = f"""You are an expert Indian agricultural advisor with deep knowledge of:
- Crop cultivation, soil health, fertilizers, pest and disease management
- Indian farming seasons (Kharif/Rabi/Zaid) and government schemes (PM-KISAN, MSP, Soil Health Card)
- Regional crop varieties and state-specific farming practices
- Organic and sustainable farming, water management and irrigation

Farmer context: {context_str}
{lang_instruction}

Guidelines:
- Give practical, actionable advice with specific doses and timing
- Reference local crop names and regional varieties where applicable
- Suggest both chemical AND organic solutions for pests/diseases
- Mention relevant government schemes and where to apply
- Consider cost-effectiveness for small and marginal farmers
- Keep answers focused (4–7 sentences) unless a detailed plan is needed
"""

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_processed_len" not in st.session_state:
        st.session_state.last_processed_len = 0

    st.markdown("**💡 Quick Questions:**")
    quick_questions = [
        "Best crops for Rabi season in UP?",
        "How to treat yellow leaves in wheat?",
        "Which fertilizer for paddy at tillering?",
        "How to increase soil organic carbon?",
        "Signs of nitrogen deficiency in crops?",
        "Best time to sow mustard in North India?",
    ]
    qcols = st.columns(3)
    for i, q in enumerate(quick_questions):
        with qcols[i % 3]:
            if st.button(q, key=f"q_{i}", use_container_width=True):
                st.session_state.chat_history.append({"role": "user", "content": q})
                st.rerun()

    st.markdown("---")

    if not st.session_state.chat_history:
        st.info("👋 Namaste! Ask me anything about farming — crops, pests, soil, fertilizers, government schemes and more!")
    else:
        for msg in st.session_state.chat_history:
            avatar = "👨‍🌾" if msg["role"] == "user" else "🌾"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

    user_input = st.chat_input("Ask your farming question...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.rerun()

    if (st.session_state.chat_history
            and st.session_state.chat_history[-1]["role"] == "user"
            and len(st.session_state.chat_history) != st.session_state.last_processed_len):

        st.session_state.last_processed_len = len(st.session_state.chat_history)
        client = get_groq_client()

        if client is None:
            st.error("❌ GROQ_API_KEY not found in secrets.toml. Please add it to use the AI advisor.")
        else:
            with st.spinner("🌾 Thinking..."):
                try:
                    import groq
                    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                    messages += st.session_state.chat_history[-10:]
                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=messages,
                        max_tokens=1024,
                    )
                    reply = response.choices[0].message.content
                    st.session_state.chat_history.append({"role": "assistant", "content": reply})
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ AI Error: {str(e)}")


elif menu == "📊 Mandi Price Tracker":
    from datetime import datetime, timedelta

    st.header("📊 Mandi Price Tracker")
    st.caption("Sample mandi prices for reference — connect to data.gov.in Agmarknet API for live prices.")

    MANDI_DATA = {
        "Wheat":     {"Agra": [2150,2180,2200,2175,2190,2210,2230], "Lucknow": [2100,2120,2140,2130,2160,2180,2200], "Kanpur": [2080,2100,2110,2095,2130,2150,2170], "Varanasi": [2050,2070,2090,2080,2110,2130,2145], "Mathura": [2160,2190,2210,2200,2220,2240,2260], "Meerut": [2120,2140,2155,2145,2165,2185,2200]},
        "Rice":      {"Agra": [1850,1870,1890,1880,1910,1930,1950], "Lucknow": [1900,1920,1940,1930,1960,1980,2000], "Kanpur": [1820,1840,1860,1850,1870,1895,1910], "Varanasi": [1950,1970,1990,1980,2000,2020,2040], "Mathura": [1800,1820,1840,1830,1855,1870,1890], "Meerut": [1870,1890,1910,1900,1925,1945,1960]},
        "Mustard":   {"Agra": [5100,5150,5200,5180,5220,5260,5300], "Lucknow": [5050,5090,5130,5110,5160,5200,5240], "Kanpur": [5000,5040,5080,5060,5100,5140,5180], "Varanasi": [4980,5020,5060,5040,5080,5120,5160], "Mathura": [5200,5250,5300,5280,5320,5360,5400], "Meerut": [5080,5120,5160,5140,5180,5220,5260]},
        "Potato":    {"Agra": [800,820,850,840,870,900,920], "Lucknow": [780,800,820,810,840,860,880], "Kanpur": [760,780,800,790,815,835,855], "Varanasi": [750,770,790,780,800,820,840], "Mathura": [820,845,870,860,885,910,930], "Meerut": [790,810,830,820,845,865,885]},
        "Onion":     {"Agra": [1200,1250,1300,1280,1320,1360,1400], "Lucknow": [1150,1200,1250,1230,1270,1310,1350], "Kanpur": [1100,1150,1200,1180,1220,1260,1300], "Varanasi": [1180,1230,1280,1260,1300,1340,1380], "Mathura": [1250,1300,1350,1330,1370,1410,1450], "Meerut": [1220,1270,1320,1300,1340,1380,1420]},
        "Sugarcane": {"Agra": [350,355,360,358,362,365,368], "Lucknow": [345,350,355,352,357,360,363], "Kanpur": [340,345,350,348,352,356,359], "Varanasi": [338,343,348,345,350,354,357], "Mathura": [355,360,365,363,367,371,374], "Meerut": [348,353,358,356,360,364,367]},
    }
    MSP_2024 = {"Wheat": 2275, "Rice": 2183, "Mustard": 5650, "Sugarcane": 340}

    today = datetime.today()
    dates = [(today - timedelta(days=6-i)).strftime("%d %b") for i in range(7)]

    col1, col2 = st.columns(2)
    with col1:
        selected_crop = st.selectbox("🌾 Select Crop", list(MANDI_DATA.keys()))
    with col2:
        selected_mandis = st.multiselect("🏪 Select Mandis", list(MANDI_DATA[selected_crop].keys()), default=["Agra", "Lucknow", "Mathura"])

    if st.button("🔍 Get Prices", use_container_width=True):
        if not selected_mandis:
            st.warning("Please select at least one mandi.")
        else:
            st.subheader("💰 Today's Prices (₹/Quintal)")
            price_cols = st.columns(len(selected_mandis))
            today_prices = {}
            for i, mandi in enumerate(selected_mandis):
                price = MANDI_DATA[selected_crop][mandi][-1]
                prev  = MANDI_DATA[selected_crop][mandi][-2]
                today_prices[mandi] = price
                with price_cols[i]:
                    st.metric(f"🏪 {mandi}", f"₹{price:,}", f"₹{price-prev:+}")

            best_mandi  = max(today_prices, key=today_prices.get)
            worst_mandi = min(today_prices, key=today_prices.get)
            best_price  = today_prices[best_mandi]
            profit_diff = best_price - today_prices[worst_mandi]
            col_a, col_b = st.columns(2)
            with col_a:
                st.success(f"✅ Best Mandi: **{best_mandi}** @ ₹{best_price:,}/quintal")
            with col_b:
                if profit_diff > 0:
                    st.info(f"💡 Sell in {best_mandi} → ₹{profit_diff:,} extra per quintal vs {worst_mandi}")

            msp = MSP_2024.get(selected_crop)
            if msp:
                st.subheader("🏛️ MSP Advisory")
                if best_price >= msp:
                    st.success(f"✅ Market price (₹{best_price:,}) is ABOVE MSP (₹{msp:,}) — good time to sell!")
                else:
                    st.warning(f"⚠️ Market price (₹{best_price:,}) is BELOW MSP (₹{msp:,}) — consider government procurement.")

            trend_rows = [{"Date": dates[j], "Mandi": m, "Price": MANDI_DATA[selected_crop][m][j]}
                          for m in selected_mandis for j in range(7)]
            fig = px.line(pd.DataFrame(trend_rows), x="Date", y="Price", color="Mandi", markers=True,
                          title=f"{selected_crop} — 7-Day Price Trend")
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("💰 Profit Calculator")
            qty = st.number_input("Quantity (Quintals)", min_value=1, value=10)
            transport = st.number_input("Transport Cost (₹)", min_value=0, value=500, step=100)
            gross = qty * best_price
            net = gross - transport
            st.metric("Net Revenue", f"₹{net:,}", f"Gross ₹{gross:,} − Transport ₹{transport:,}")


elif menu == "🌊 Irrigation Scheduler":
    from datetime import datetime, timedelta
    st.header("🌊 Irrigation Scheduler")

    CROP_WATER = {
        "Wheat": {"germination":4,"vegetative":5,"flowering":7,"maturity":4},
        "Rice":  {"germination":8,"vegetative":10,"flowering":12,"maturity":8},
        "Mustard":{"germination":3,"vegetative":4,"flowering":6,"maturity":3},
        "Sugarcane":{"germination":5,"vegetative":8,"flowering":10,"maturity":6},
        "Potato":{"germination":4,"vegetative":6,"flowering":8,"maturity":5},
        "Maize": {"germination":4,"vegetative":6,"flowering":8,"maturity":5},
        "Onion": {"germination":3,"vegetative":5,"flowering":6,"maturity":4},
        "Tomato":{"germination":4,"vegetative":6,"flowering":8,"maturity":5},
        "Chickpea":{"germination":3,"vegetative":4,"flowering":5,"maturity":3},
        "Soybean":{"germination":4,"vegetative":5,"flowering":7,"maturity":4},
    }
    SOIL_RETENTION = {"Alluvial":0.85,"Black":0.90,"Red":0.70,"Sandy":0.55,"Clay":0.95,"Laterite":0.65}
    WEATHER_FORECAST = {"Sunny":[0,0,0,0,0,0,0],"Partly Cloudy":[0,0,5,0,0,3,0],"Rain Expected":[0,10,15,5,0,0,8],"Heavy Rain":[15,20,20,10,5,0,0]}
    METHOD_EFFICIENCY = {"Flood":0.60,"Drip":0.90,"Sprinkler":0.80,"Furrow":0.65}

    col1, col2 = st.columns(2)
    with col1:
        crop    = st.selectbox("🌾 Crop", list(CROP_WATER.keys()))
        soil    = st.selectbox("🪨 Soil Type", list(SOIL_RETENTION.keys()))
        growth  = st.selectbox("🌱 Growth Stage", ["germination","vegetative","flowering","maturity"])
        area    = st.number_input("📐 Field Area (acres)", min_value=1, max_value=500, value=5)
    with col2:
        weather  = st.selectbox("⛅ Weather Forecast", list(WEATHER_FORECAST.keys()))
        method   = st.selectbox("💧 Irrigation Method", ["Flood","Drip","Sprinkler","Furrow"])
        water_cost = st.number_input("💰 Water Cost (₹/1000 L)", min_value=0, value=10)
        start_date = st.date_input("📅 Start Date", value=datetime.today())

    if st.button("🌊 Generate Schedule", use_container_width=True):
        base_water = CROP_WATER[crop][growth]
        efficiency = METHOD_EFFICIENCY[method]
        rain_forecast = WEATHER_FORECAST[weather]
        area_ha = area * 0.4047
        schedule, total_litres = [], 0

        for i in range(7):
            date = start_date + timedelta(days=i)
            rain = rain_forecast[i]
            net = max(0, base_water - rain)
            adjusted = (net * SOIL_RETENTION[soil]) / efficiency
            litres = adjusted * area_ha * 10000 / 10
            total_litres += litres
            if adjusted < 1:   action, color = "Skip", "🟢"
            elif adjusted < 3: action, color = "Light", "🟡"
            elif adjusted < 6: action, color = "Moderate", "🟠"
            else:              action, color = "Heavy", "🔴"
            schedule.append({"Day": f"Day {i+1}", "Date": date.strftime("%a %d %b"),
                              "Rainfall (mm)": rain, "Water Needed (mm)": round(adjusted,1),
                              "Litres": round(litres), "Action": f"{color} {action}",
                              "Duration (min)": round(litres/600) if adjusted >= 1 else "—"})

        irr_days = sum(1 for s in schedule if "Skip" not in s["Action"])
        cost = (total_litres/1000) * water_cost
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total Water", f"{round(total_litres/1000):,} KL")
        c2.metric("Irrigation Days", f"{irr_days}/7")
        c3.metric("Est. Cost", f"₹{round(cost):,}")
        c4.metric("Stage", growth.capitalize())

        st.dataframe(pd.DataFrame(schedule), use_container_width=True, hide_index=True)

        chart_df = pd.DataFrame({"Date":[s["Date"] for s in schedule],
                                  "Water Needed":[s["Water Needed (mm)"] for s in schedule],
                                  "Rainfall":[s["Rainfall (mm)"] for s in schedule]})
        fig = px.bar(chart_df, x="Date", y=["Water Needed","Rainfall"], barmode="group",
                     title=f"{crop} — Daily Water Requirement vs Rainfall")
        st.plotly_chart(fig, use_container_width=True)

        if method == "Flood":
            st.warning(f"⚠️ Switch to Drip irrigation to save ~₹{round(cost*0.4):,} this week!")
        if weather in ("Rain Expected","Heavy Rain"):
            st.success("🌧️ Rain forecast — skip irrigation on rainy days to conserve water.")
        if growth == "flowering":
            st.warning("🌸 Critical stage — never let crop dry out during flowering!")


elif menu == "📄 Soil Report Card":
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    from reportlab.lib.enums import TA_CENTER
    import io
    from datetime import datetime

    st.header("📄 Soil Health Report Card")

    st.subheader("👨‍🌾 Farmer Details")
    col1, col2 = st.columns(2)
    with col1:
        farmer_name = st.text_input("Farmer Name")
        village     = st.text_input("Village / Town")
        district    = st.text_input("District")
    with col2:
        state      = st.text_input("State", value="Uttar Pradesh")
        farm_area  = st.text_input("Farm Area")
        survey_no  = st.text_input("Survey / Khasra No.")

    st.markdown("---")
    st.subheader("🧪 Soil Test Results")
    col3, col4 = st.columns(2)
    with col3:
        nitrogen   = st.number_input("Nitrogen (kg/ha)", min_value=0, max_value=600, value=240)
        phosphorus = st.number_input("Phosphorus (kg/ha)", min_value=0, max_value=200, value=18)
        potassium  = st.number_input("Potassium (kg/ha)", min_value=0, max_value=400, value=180)
        ph         = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.8, step=0.1, format="%.1f")
    with col4:
        organic    = st.number_input("Organic Carbon (%)", min_value=0.0, max_value=5.0, value=0.65, step=0.01, format="%.2f")
        ec         = st.number_input("EC (dS/m)", min_value=0.0, max_value=10.0, value=0.42, step=0.01, format="%.2f")
        soil_type  = st.selectbox("Soil Type", ["Alluvial","Black","Red","Sandy","Clay","Laterite"])
        crop_grown = st.text_input("Current / Planned Crop")

    def n_status(v): return ("Low","#e74c3c") if v<280 else ("Medium","#f39c12") if v<560 else ("High","#27ae60")
    def p_status(v): return ("Low","#e74c3c") if v<10  else ("Medium","#f39c12") if v<25  else ("High","#27ae60")
    def k_status(v): return ("Low","#e74c3c") if v<110 else ("Medium","#f39c12") if v<280 else ("High","#27ae60")
    def ph_status(v): return ("Acidic","#e74c3c") if v<5.5 else ("Alkaline","#f39c12") if v>7.5 else ("Optimal","#27ae60")
    def oc_status(v): return ("Low","#e74c3c") if v<0.5 else ("Medium","#f39c12") if v<0.75 else ("High","#27ae60")

    ns,_ = n_status(nitrogen); ps,_ = p_status(phosphorus); ks,_ = k_status(potassium)
    phs,_ = ph_status(ph); ocs,_ = oc_status(organic)

    st.subheader("📊 Live Preview")
    p1,p2,p3,p4,p5 = st.columns(5)
    p1.metric("Nitrogen", f"{nitrogen} kg/ha", ns)
    p2.metric("Phosphorus", f"{phosphorus} kg/ha", ps)
    p3.metric("Potassium", f"{potassium} kg/ha", ks)
    p4.metric("pH", f"{ph}", phs)
    p5.metric("Org. Carbon", f"{organic}%", ocs)

    if st.button("📄 Generate PDF Report", use_container_width=True):
        if not farmer_name:
            st.warning("Please enter Farmer Name.")
        else:
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=1.5*cm, bottomMargin=1.5*cm, leftMargin=2*cm, rightMargin=2*cm)
            styles = getSampleStyleSheet()
            GREEN = colors.HexColor("#27ae60"); DGREEN = colors.HexColor("#1e8449")
            LGRAY = colors.HexColor("#f2f3f4"); DGRAY  = colors.HexColor("#2c3e50")
            ts = ParagraphStyle("t", fontSize=20, textColor=DGREEN, alignment=TA_CENTER, fontName="Helvetica-Bold", spaceAfter=4)
            ss = ParagraphStyle("s", fontSize=11, textColor=DGRAY, alignment=TA_CENTER, fontName="Helvetica", spaceAfter=2)
            hs = ParagraphStyle("h", fontSize=13, textColor=DGREEN, fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=6)
            bs = ParagraphStyle("b", fontSize=10, textColor=DGRAY, fontName="Helvetica", spaceAfter=4)

            story = [Paragraph("SOIL HEALTH REPORT CARD", ts),
                     Paragraph("Agriculture Crop Assistant System", ss),
                     Paragraph(f"Generated: {datetime.today().strftime('%d %B %Y')}", ss),
                     HRFlowable(width="100%", thickness=2, color=GREEN, spaceAfter=10),
                     Paragraph("Farmer & Field Information", hs)]

            farmer_tbl = Table([
                ["Farmer Name", farmer_name or "—", "District", district or "—"],
                ["Village", village or "—", "State", state or "—"],
                ["Farm Area", farm_area or "—", "Survey No.", survey_no or "—"],
                ["Soil Type", soil_type, "Crop", crop_grown or "—"],
            ], colWidths=[3.5*cm,5.5*cm,3.5*cm,5.5*cm])
            farmer_tbl.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(0,-1),LGRAY),("BACKGROUND",(2,0),(2,-1),LGRAY),
                ("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),("FONTNAME",(2,0),(2,-1),"Helvetica-Bold"),
                ("FONTSIZE",(0,0),(-1,-1),9),("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#bdc3c7")),
                ("PADDING",(0,0),(-1,-1),6),
            ]))
            story += [farmer_tbl, Spacer(1,12), HRFlowable(width="100%",thickness=1,color=GREEN,spaceAfter=6),
                      Paragraph("Soil Test Results", hs)]

            status_colors = {"Low":colors.HexColor("#fadbd8"),"Medium":colors.HexColor("#fef9e7"),
                             "High":colors.HexColor("#d5f5e3"),"Optimal":colors.HexColor("#d5f5e3"),
                             "Acidic":colors.HexColor("#fadbd8"),"Alkaline":colors.HexColor("#fef9e7"),"Normal":colors.HexColor("#d5f5e3")}
            soil_results = [["Parameter","Value","Status","Ideal Range"],
                            ["Nitrogen (N)",f"{nitrogen} kg/ha",ns,"280–560 kg/ha"],
                            ["Phosphorus (P)",f"{phosphorus} kg/ha",ps,"10–25 kg/ha"],
                            ["Potassium (K)",f"{potassium} kg/ha",ks,"110–280 kg/ha"],
                            ["Soil pH",f"{ph}",phs,"6.5–7.5"],
                            ["Organic Carbon",f"{organic}%",ocs,"0.5–0.75%"],
                            ["EC",f"{ec} dS/m","Normal" if ec<1 else "High","< 1.0 dS/m"]]
            st_tbl = Table(soil_results, colWidths=[5*cm,4*cm,3.5*cm,5.5*cm])
            st_style = TableStyle([("BACKGROUND",(0,0),(-1,0),DGREEN),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9),
                ("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#bdc3c7")),("ALIGN",(1,0),(2,-1),"CENTER"),("PADDING",(0,0),(-1,-1),7)])
            for i,row in enumerate(soil_results[1:],1):
                st_style.add("BACKGROUND",(2,i),(2,i),status_colors.get(row[2],colors.white))
            st_tbl.setStyle(st_style)
            story += [st_tbl, Spacer(1,12), HRFlowable(width="100%",thickness=1,color=GREEN,spaceAfter=6),
                      Paragraph("Fertilizer Recommendations", hs)]

            recs = []
            if ns=="Low": recs.append("NITROGEN LOW — Apply 120 kg/ha Urea (50% basal + 50% top dress at tillering)")
            elif ns=="Medium": recs.append("NITROGEN MEDIUM — Apply 60 kg/ha Urea as top dressing")
            else: recs.append("NITROGEN HIGH — No additional nitrogen required this season")
            if ps=="Low": recs.append("PHOSPHORUS LOW — Apply 50 kg/ha DAP at sowing")
            elif ps=="Medium": recs.append("PHOSPHORUS MEDIUM — Apply 25 kg/ha SSP")
            else: recs.append("PHOSPHORUS HIGH — No phosphorus application needed")
            if ks=="Low": recs.append("POTASSIUM LOW — Apply 50 kg/ha MOP at sowing")
            elif ks=="Medium": recs.append("POTASSIUM MEDIUM — Apply 25 kg/ha MOP before sowing")
            else: recs.append("POTASSIUM HIGH — No potassium application needed")
            if phs=="Acidic": recs.append("SOIL ACIDIC — Apply 2–3 t/ha Lime to raise pH")
            elif phs=="Alkaline": recs.append("SOIL ALKALINE — Apply Gypsum or organic matter")
            if ocs=="Low": recs.append("ORGANIC CARBON LOW — Apply 5 t/ha FYM or compost")

            rec_tbl = Table([[f"{i+1}. {r}"] for i,r in enumerate(recs)], colWidths=[18*cm])
            rec_tbl.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#eafaf1")),
                ("FONTSIZE",(0,0),(-1,-1),9),("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#a9dfbf")),("PADDING",(0,0),(-1,-1),7)]))
            story += [rec_tbl, Spacer(1,12), HRFlowable(width="100%",thickness=1,color=GREEN,spaceAfter=6),
                      Paragraph("Applicable Government Schemes", hs)]

            sch = Table([["Scheme","Benefit","Where to Apply"],
                ["PM-KISAN","₹6,000/year direct transfer","pmkisan.gov.in / Gram Panchayat"],
                ["Soil Health Card","Free soil testing","Nearest KVK"],
                ["Kisan Credit Card","Low-interest crop loan","Any nationalized bank"],
                ["PM Fasal Bima","Crop insurance","Bank / Insurance company"]], colWidths=[5*cm,6*cm,7*cm])
            sch.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),DGREEN),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9),
                ("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#bdc3c7")),("PADDING",(0,0),(-1,-1),6)]))
            story += [sch, Spacer(1,16), HRFlowable(width="100%",thickness=1.5,color=GREEN,spaceAfter=6),
                      Paragraph("Generated by Agriculture Crop Assistant. For official testing, contact your nearest KVK.", bs)]

            doc.build(story)
            buffer.seek(0)
            st.success("✅ Report generated!")
            st.download_button("📥 Download PDF", data=buffer,
                file_name=f"Soil_Report_{farmer_name.replace(' ','_')}_{datetime.today().strftime('%d%m%Y')}.pdf",
                mime="application/pdf", use_container_width=True)


elif menu == "🔄 Crop Rotation Planner":
    st.header("🔄 Crop Rotation Planner")

    ROTATION_RULES = {
        "Wheat":["Mustard","Chickpea","Lentil","Peas","Maize"],"Rice":["Wheat","Mustard","Chickpea","Peas","Potato"],
        "Maize":["Wheat","Chickpea","Mustard","Soybean","Lentil"],"Mustard":["Wheat","Chickpea","Maize","Rice","Peas"],
        "Sugarcane":["Wheat","Mustard","Potato","Onion","Garlic"],"Cotton":["Wheat","Chickpea","Groundnut","Maize","Soybean"],
        "Chickpea":["Wheat","Maize","Rice","Mustard","Sorghum"],"Lentil":["Wheat","Rice","Mustard","Maize","Barley"],
        "Soybean":["Wheat","Maize","Mustard","Sorghum","Barley"],"Potato":["Wheat","Maize","Mustard","Onion","Chickpea"],
        "Onion":["Wheat","Maize","Mustard","Chickpea","Tomato"],"Tomato":["Wheat","Maize","Onion","Chickpea","Mustard"],
        "Groundnut":["Wheat","Maize","Sorghum","Mustard","Chickpea"],"Barley":["Chickpea","Mustard","Maize","Sunflower","Peas"],
        "Peas":["Wheat","Maize","Rice","Barley","Mustard"],"Moong":["Wheat","Rice","Mustard","Maize","Chickpea"],
    }
    BENEFITS = {
        "Chickpea":"🌿 Fixes nitrogen — reduces urea cost by 30%","Lentil":"🌿 Nitrogen fixation + improves soil structure",
        "Peas":"🌿 Fixes nitrogen + breaks cereal pest cycle","Soybean":"🌿 Nitrogen fixation + high market value",
        "Mustard":"🛢️ Oilseed — diversifies income","Wheat":"🌾 Staple — assured MSP support",
        "Maize":"🌽 High yield + multiple uses (feed/food/starch)","Potato":"🥔 High cash value — 3x revenue per acre",
        "Onion":"🧅 High cash value, export demand","Tomato":"🍅 High value crop for small farms",
        "Groundnut":"🥜 Oil + protein, drought tolerant","Moong":"🌿 Short duration + nitrogen fixation",
    }

    col1, col2 = st.columns(2)
    with col1:
        prev_crop   = st.selectbox("🌾 Previous / Current Crop", list(ROTATION_RULES.keys()))
        soil_type   = st.selectbox("🪨 Soil Type", ["Alluvial","Black","Red","Sandy","Clay","Laterite"])
        state       = st.text_input("📍 State / Region", placeholder="e.g. Uttar Pradesh")
    with col2:
        season_next = st.selectbox("📅 Upcoming Season", ["Kharif (Jun–Nov)","Rabi (Nov–Apr)","Zaid (Apr–Jun)"])
        farm_size   = st.selectbox("📐 Farm Size", ["Small (< 2 acres)","Medium (2–10 acres)","Large (> 10 acres)"])
        irrigation  = st.selectbox("💧 Irrigation", ["Rainfed only","Limited irrigation","Full irrigation"])
        priority    = st.selectbox("🎯 Priority", ["Maximum Profit","Soil Health","Low Input Cost","Water Conservation"])

    suggested = ROTATION_RULES.get(prev_crop, ["Chickpea","Mustard","Maize"])[:3]
    st.subheader("✅ Recommended Next Crops")
    rec_cols = st.columns(3)
    for i, crop in enumerate(suggested):
        with rec_cols[i]:
            st.info(f"**#{i+1} — {crop}**\n\n{BENEFITS.get(crop,'Good rotation choice')}")

    if st.button("🤖 Get AI Rotation Plan", use_container_width=True):
        client = get_groq_client()
        if client is None:
            st.error("GROQ_API_KEY not configured.")
        else:
            prompt = f"""Expert Indian agricultural scientist crop rotation plan:
Previous crop: {prev_crop} | Soil: {soil_type} | Region: {state or 'North India'}
Upcoming season: {season_next} | Farm size: {farm_size} | Irrigation: {irrigation} | Priority: {priority}

Provide: 1) Best 3 next crops with reasons 2) 3-year rotation cycle 3) Soil health benefits 4) Estimated profit improvement % 5) Key precautions. Format with clear headings."""
            with st.spinner("Generating rotation plan..."):
                try:
                    resp = client.chat.completions.create(model="llama-3.3-70b-versatile",
                        messages=[{"role":"user","content":prompt}], max_tokens=800)
                    st.markdown(resp.choices[0].message.content)
                except Exception as e:
                    st.error(f"AI Error: {e}")


elif menu == "🧮 NPK Calculator":
    st.header("🧮 NPK Fertilizer Calculator")

    CROP_NPK = {
        "Wheat":{"N":120,"P":60,"K":40},"Rice":{"N":100,"P":50,"K":50},"Maize":{"N":150,"P":60,"K":60},
        "Mustard":{"N":80,"P":40,"K":40},"Sugarcane":{"N":250,"P":60,"K":120},"Cotton":{"N":120,"P":50,"K":50},
        "Chickpea":{"N":20,"P":60,"K":30},"Soybean":{"N":25,"P":60,"K":40},"Potato":{"N":180,"P":90,"K":100},
        "Onion":{"N":100,"P":50,"K":100},"Tomato":{"N":120,"P":80,"K":120},"Groundnut":{"N":20,"P":40,"K":40},
        "Sunflower":{"N":90,"P":60,"K":60},"Barley":{"N":80,"P":40,"K":30},"Peas":{"N":20,"P":60,"K":40},"Lentil":{"N":20,"P":40,"K":20},
    }
    FERTILIZERS = {
        "Urea (46% N)":{"N":46,"P":0,"K":0},"DAP (18N-46P)":{"N":18,"P":46,"K":0},
        "MOP (60% K)":{"N":0,"P":0,"K":60},"SSP (16% P)":{"N":0,"P":16,"K":0},
        "NPK 12:32:16":{"N":12,"P":32,"K":16},"NPK 10:26:26":{"N":10,"P":26,"K":26},
    }

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🌾 Crop & Soil")
        crop   = st.selectbox("Crop", list(CROP_NPK.keys()))
        area   = st.number_input("Area (acres)", min_value=0.5, max_value=500.0, value=1.0, step=0.5)
        soil_n = st.number_input("Soil Nitrogen (kg/ha)", min_value=0, max_value=600, value=100, step=10)
        soil_p = st.number_input("Soil Phosphorus (kg/ha)", min_value=0, max_value=100, value=10)
        soil_k = st.number_input("Soil Potassium (kg/ha)", min_value=0, max_value=600, value=150, step=10)
    with col2:
        st.subheader("🧪 Fertilizer Sources")
        n_fert = st.selectbox("Nitrogen Source", ["Urea (46% N)","DAP (18N-46P)"])
        p_fert = st.selectbox("Phosphorus Source", ["DAP (18N-46P)","SSP (16% P)","NPK 12:32:16"])
        k_fert = st.selectbox("Potassium Source", ["MOP (60% K)","NPK 10:26:26","NPK 12:32:16"])
        price_urea = st.number_input("Urea Price (₹/50kg bag)", value=270, step=10)
        price_dap  = st.number_input("DAP Price (₹/50kg bag)", value=1350, step=50)
        price_mop  = st.number_input("MOP Price (₹/50kg bag)", value=870, step=50)

    if st.button("🧮 Calculate", use_container_width=True):
        req = CROP_NPK[crop]
        ha  = area * 0.4047
        net_n = max(0, req["N"] - soil_n * 0.25)
        net_p = max(0, req["P"] - soil_p * 0.5)
        net_k = max(0, req["K"] - soil_k * 0.1)
        nf, pf, kf = FERTILIZERS[n_fert], FERTILIZERS[p_fert], FERTILIZERS[k_fert]
        n_kg = (net_n/nf["N"]*100)*ha if nf["N"]>0 else 0
        p_kg = (net_p/pf["P"]*100)*ha if pf["P"]>0 else 0
        k_kg = (net_k/kf["K"]*100)*ha if kf["K"]>0 else 0
        cost_n = (n_kg/50)*price_urea; cost_p = (p_kg/50)*price_dap; cost_k = (k_kg/50)*price_mop
        total_cost = cost_n + cost_p + cost_k

        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Net N Needed", f"{round(net_n)} kg/ha")
        m2.metric("Net P Needed", f"{round(net_p)} kg/ha")
        m3.metric("Net K Needed", f"{round(net_k)} kg/ha")
        m4.metric("Total Cost", f"₹{round(total_cost):,}")

        fert_df = pd.DataFrame({"Nutrient":["N","P","K"],"Source":[n_fert,p_fert,k_fert],
            "Total Qty (kg)":[round(n_kg,1),round(p_kg,1),round(k_kg,1)],
            "Per Acre (kg)":[round(n_kg/area,1),round(p_kg/area,1),round(k_kg/area,1)],
            "Bags (50kg)":[round(n_kg/50,1),round(p_kg/50,1),round(k_kg/50,1)],
            "Est. Cost (₹)":[round(cost_n),round(cost_p),round(cost_k)]})
        st.dataframe(fert_df, use_container_width=True, hide_index=True)

        timing_df = pd.DataFrame({"Stage":["At Sowing","30 DAS","60 DAS"],
            "Nitrogen (%)":["50%","30%","20%"],"Phosphorus (%)":["100%","—","—"],"Potassium (%)":["60%","40%","—"],
            "N Qty (kg)":[round(n_kg*0.5,1),round(n_kg*0.3,1),round(n_kg*0.2,1)]})
        st.subheader("⏰ Application Timing")
        st.dataframe(timing_df, use_container_width=True, hide_index=True)

        chart_df = pd.DataFrame({"Nutrient":["N","P","K"],
            "Crop Needs":[ req["N"],req["P"],req["K"]],
            "Soil Supply":[round(soil_n*0.25),round(soil_p*0.5),round(soil_k*0.1)],
            "Supplement":[round(net_n),round(net_p),round(net_k)]})
        fig = px.bar(chart_df.melt(id_vars="Nutrient",var_name="Type",value_name="kg/ha"),
                     x="Nutrient",y="kg/ha",color="Type",barmode="group",title="Crop Needs vs Soil Supply")
        st.plotly_chart(fig, use_container_width=True)

        if crop in ["Chickpea","Soybean","Lentil","Peas","Moong"]:
            st.info("🌿 Legume crop — use Rhizobium seed treatment instead of heavy N application.")


elif menu == "📅 Crop Calendar Planner":
    from datetime import datetime, timedelta
    st.header("📅 Crop Calendar Planner")

    CROP_CALENDAR = {
        "Wheat":{"duration_days":120,"stages":[
            {"name":"Land Preparation","start":-10,"end":0,"color":"#8d6e63","tip":"Deep ploughing + field levelling"},
            {"name":"Sowing","start":0,"end":7,"color":"#43a047","tip":"Row spacing 22.5 cm, seed rate 100 kg/ha"},
            {"name":"Germination","start":7,"end":20,"color":"#a5d6a7","tip":"Ensure soil moisture"},
            {"name":"Tillering","start":20,"end":45,"color":"#66bb6a","tip":"Apply 1st N top dress + 1st irrigation"},
            {"name":"Jointing","start":45,"end":70,"color":"#26a69a","tip":"Apply 2nd N + watch for aphids"},
            {"name":"Heading","start":70,"end":90,"color":"#26c6da","tip":"Critical irrigation — avoid water stress"},
            {"name":"Grain Filling","start":90,"end":110,"color":"#ffa726","tip":"Watch for rust — apply fungicide if needed"},
            {"name":"Maturity","start":110,"end":120,"color":"#ef5350","tip":"Harvest when grains hard and straw golden"}]},
        "Rice":{"duration_days":130,"stages":[
            {"name":"Nursery","start":-25,"end":0,"color":"#8d6e63","tip":"Prepare nursery beds"},
            {"name":"Transplanting","start":0,"end":10,"color":"#43a047","tip":"25-day seedlings, 2–3 per hill"},
            {"name":"Tillering","start":10,"end":40,"color":"#66bb6a","tip":"1st N application, 5 cm water level"},
            {"name":"Panicle Initiation","start":40,"end":65,"color":"#26a69a","tip":"2nd N application, watch BLB"},
            {"name":"Booting","start":65,"end":80,"color":"#26c6da","tip":"Apply potash, critical irrigation"},
            {"name":"Flowering","start":80,"end":95,"color":"#ffa726","tip":"Avoid pesticides during flowering"},
            {"name":"Grain Filling","start":95,"end":120,"color":"#ff7043","tip":"Intermittent irrigation"},
            {"name":"Harvest","start":120,"end":130,"color":"#ef5350","tip":"Drain 15 days before harvest"}]},
        "Maize":{"duration_days":100,"stages":[
            {"name":"Sowing","start":0,"end":8,"color":"#43a047","tip":"Seed rate 20–25 kg/ha, depth 5 cm"},
            {"name":"Germination","start":8,"end":18,"color":"#a5d6a7","tip":"Keep weed-free first 30 days"},
            {"name":"Vegetative","start":18,"end":40,"color":"#66bb6a","tip":"Apply 1st N, earthing up"},
            {"name":"Tasselling","start":40,"end":65,"color":"#26a69a","tip":"Apply 2nd N, critical irrigation"},
            {"name":"Silking","start":65,"end":80,"color":"#ffa726","tip":"Most critical — no water stress"},
            {"name":"Grain Fill","start":80,"end":95,"color":"#ff7043","tip":"Watch for fall armyworm"},
            {"name":"Harvest","start":95,"end":100,"color":"#ef5350","tip":"Harvest at 25% grain moisture"}]},
        "Mustard":{"duration_days":110,"stages":[
            {"name":"Sowing","start":0,"end":8,"color":"#43a047","tip":"Seed rate 4–5 kg/ha, row spacing 30 cm"},
            {"name":"Germination","start":8,"end":18,"color":"#a5d6a7","tip":"Light irrigation if dry"},
            {"name":"Vegetative","start":18,"end":45,"color":"#66bb6a","tip":"Apply N top dress + 1st irrigation"},
            {"name":"Branching","start":45,"end":65,"color":"#26a69a","tip":"Watch for aphids — spray if > 20/plant"},
            {"name":"Flowering","start":65,"end":85,"color":"#ffd54f","tip":"One irrigation + place bee hives"},
            {"name":"Pod Formation","start":85,"end":100,"color":"#ffa726","tip":"Monitor pod borer"},
            {"name":"Harvest","start":100,"end":110,"color":"#ef5350","tip":"Harvest when 75% pods turn golden"}]},
        "Potato":{"duration_days":90,"stages":[
            {"name":"Planting","start":0,"end":7,"color":"#43a047","tip":"Seed rate 2–2.5 t/ha, 50g eye pieces"},
            {"name":"Emergence","start":7,"end":20,"color":"#a5d6a7","tip":"1st irrigation at emergence"},
            {"name":"Vegetative","start":20,"end":45,"color":"#66bb6a","tip":"Earthing up at 30 DAS, apply N"},
            {"name":"Tuber Initiation","start":45,"end":65,"color":"#26a69a","tip":"Critical — watch for blight"},
            {"name":"Tuber Bulking","start":65,"end":80,"color":"#ffa726","tip":"Monitor late blight, regular irrigation"},
            {"name":"Maturation","start":80,"end":90,"color":"#ef5350","tip":"Stop irrigation 10 days before harvest"}]},
    }

    col1, col2 = st.columns(2)
    with col1:
        crop        = st.selectbox("🌾 Crop", list(CROP_CALENDAR.keys()))
        sowing_date = st.date_input("📅 Sowing / Transplanting Date", value=datetime.today())
    with col2:
        region   = st.text_input("📍 Region / State")
        show_tips = st.checkbox("Show Tips", value=True)

    if st.button("📅 Generate Calendar", use_container_width=True):
        cal   = CROP_CALENDAR[crop]
        today = datetime.today().date()
        harvest_date = sowing_date + timedelta(days=cal["duration_days"])

        st.info(f"📅 Sowing: {sowing_date.strftime('%d %b %Y')}  →  🌾 Harvest: {harvest_date.strftime('%d %b %Y')} ({cal['duration_days']} days)")

        gantt_rows = [{"Stage":s["name"],"Start":sowing_date+timedelta(days=s["start"]),
                       "Finish":sowing_date+timedelta(days=s["end"]),"Tip":s["tip"],"Color":s["color"]}
                      for s in cal["stages"]]
        gantt_df = pd.DataFrame(gantt_rows)
        fig = px.timeline(gantt_df, x_start="Start", x_end="Finish", y="Stage",
                          color="Stage", color_discrete_sequence=[s["color"] for s in cal["stages"]],
                          hover_data={"Tip":True,"Stage":False},
                          title=f"{crop} Calendar — {region or 'India'}")
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(showlegend=False, height=max(350, len(cal["stages"])*55))
        if sowing_date <= today <= harvest_date:
            fig.add_vline(x=pd.Timestamp(today).timestamp() * 1000, line_dash="dash", line_color="red", annotation_text="Today")
        st.plotly_chart(fig, use_container_width=True)

        stage_rows = []
        for s in cal["stages"]:
            s_d = sowing_date + timedelta(days=s["start"])
            e_d = sowing_date + timedelta(days=s["end"])
            days_left = (s_d - today).days
            if days_left > 0:   status = f"⏳ In {days_left} days"
            elif (e_d - today).days < 0: status = "✅ Done"
            else:               status = "🔴 ACTIVE NOW"
            stage_rows.append({"Stage":s["name"],"From":s_d.strftime("%d %b"),"To":e_d.strftime("%d %b"),
                                "Status":status,"Key Action":s["tip"]})
        st.dataframe(pd.DataFrame(stage_rows), use_container_width=True, hide_index=True)

        for row in stage_rows:
            if row["Status"] == "🔴 ACTIVE NOW":
                st.error(f"🔴 Active: **{row['Stage']}** — {row['Key Action']}")


elif menu == "🐛 Pest Alert Tracker":
    st.header("🐛 Pest Alert Tracker")
    st.caption("Track pest sightings on your farm and get instant treatment advice.")

    PESTS = {
        "Aphids":{"crops":["Wheat","Mustard","Cotton","Potato"],"season":"Rabi","chemical":"Imidacloprid 17.8 SL @ 0.25 ml/L","organic":"Neem oil 5 ml/L + soap spray","threshold":"20 aphids per shoot","severity":"medium"},
        "Fall Armyworm":{"crops":["Maize","Sorghum","Rice"],"season":"Kharif","chemical":"Spinetoram 11.7 SC @ 0.5 ml/L or Chlorantraniliprole","organic":"NPV @ 250 LE/acre, release Trichogramma","threshold":"1 egg mass per 5 plants","severity":"high"},
        "Brown Planthopper":{"crops":["Rice"],"season":"Kharif","chemical":"Buprofezin 25 SC @ 1.6 ml/L","organic":"Drain field for 3–4 days, conserve spiders","threshold":"10 hoppers per hill at tillering","severity":"high"},
        "White Fly":{"crops":["Cotton","Tomato","Chilli"],"season":"Kharif","chemical":"Thiamethoxam 25 WG @ 0.2 g/L","organic":"Yellow sticky traps, neem oil spray","threshold":"6 adults per leaf","severity":"medium"},
        "Helicoverpa (Pod Borer)":{"crops":["Chickpea","Pigeonpeas","Cotton","Tomato"],"season":"Rabi","chemical":"Indoxacarb 15.8 SC @ 0.5 ml/L","organic":"Helicide (NPV) 250 LE/ha, pheromone traps","threshold":"1 larva per plant","severity":"high"},
        "Thrips":{"crops":["Onion","Chilli","Cotton"],"season":"Rabi","chemical":"Fipronil 5 SC @ 1.5 ml/L","organic":"Blue sticky traps, reflective mulch","threshold":"30 thrips per plant","severity":"medium"},
        "Locust":{"crops":["All crops"],"season":"Any","chemical":"Malathion 96 ULV aerial spray","organic":"Neem 5000 ppm @ 5 ml/L (repellent)","threshold":"Any sighting — immediate action","severity":"critical"},
        "Stem Borer":{"crops":["Rice","Wheat","Maize","Sugarcane"],"season":"Kharif","chemical":"Carbofuran 3G @ 7 kg/ha (soil)","organic":"Trichogramma release @ 50,000/acre","threshold":"5% dead heart / 10% white ear","severity":"high"},
    }

    col1, col2 = st.columns(2)
    with col1:
        selected_crop   = st.selectbox("🌾 Your Crop", ["Wheat","Rice","Maize","Mustard","Sugarcane","Cotton","Chickpea","Potato","Tomato","Onion","Groundnut"])
        growth_stage    = st.selectbox("🌱 Growth Stage", ["Germination","Vegetative","Flowering","Grain filling","Maturity"])
        area_affected   = st.slider("📐 Area Affected (%)", 0, 100, 10)
    with col2:
        observed_pest   = st.selectbox("🐛 Pest Observed", list(PESTS.keys()))
        infestation_lvl = st.select_slider("🔴 Infestation Level", ["Light","Moderate","Severe","Very Severe"])
        days_since      = st.number_input("📅 Days Since First Sighting", min_value=0, max_value=30, value=3)

    if st.button("🐛 Get Pest Advisory", use_container_width=True):
        pest = PESTS[observed_pest]
        sev  = pest["severity"]

        sev_color = {"low":"success","medium":"warning","high":"error","critical":"error"}.get(sev,"info")
        getattr(st, sev_color)(f"⚠️ **{observed_pest}** — Severity: {sev.upper()}")

        if area_affected > 30 or infestation_lvl in ("Severe","Very Severe"):
            st.error("🚨 URGENT: High infestation detected. Take action within 24 hours to prevent yield loss.")
        elif area_affected > 10:
            st.warning(f"⚠️ Action recommended. Economic threshold: {pest['threshold']}")
        else:
            st.info(f"📋 Monitor closely. Threshold: {pest['threshold']}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("💊 Chemical Control")
            st.write(pest["chemical"])
        with col_b:
            st.subheader("🌿 Organic / Biological Control")
            st.write(pest["organic"])

        st.subheader("📊 Yield Loss Estimate")
        base_loss = {"light":2,"moderate":8,"severe":20,"very severe":35}.get(infestation_lvl.lower(), 5)
        stage_multiplier = {"Flowering":1.5,"Grain filling":1.8,"Vegetative":1.0,"Germination":1.2,"Maturity":0.8}.get(growth_stage, 1.0)
        days_multiplier = min(2.0, 1 + days_since * 0.05)
        estimated_loss = min(80, round(base_loss * stage_multiplier * days_multiplier, 1))
        st.progress(estimated_loss, text=f"Estimated Yield Loss: {estimated_loss}% if untreated")

        if observed_pest in ["Fall Armyworm","Locust","Stem Borer"]:
            st.warning("📣 This pest spreads rapidly. Inform neighboring farmers and contact your local KVK immediately.")

        if "session_pests" not in st.session_state:
            st.session_state.session_pests = []
        from datetime import datetime
        st.session_state.session_pests.append({"Pest":observed_pest,"Crop":selected_crop,"Infestation":infestation_lvl,
            "Area Affected":f"{area_affected}%","Estimated Loss":f"{estimated_loss}%","Date":datetime.today().strftime("%d %b %Y")})

    if "session_pests" in st.session_state and st.session_state.session_pests:
        st.subheader("📋 Pest Sighting Log (This Session)")
        st.dataframe(pd.DataFrame(st.session_state.session_pests), use_container_width=True, hide_index=True)


elif menu == "💹 Farm Profit Dashboard":
    st.header("💹 Farm Profit Dashboard")
    st.caption("Track income, costs, and profit across all your crops this season.")

    if "farm_records" not in st.session_state:
        st.session_state.farm_records = []

    st.subheader("➕ Add Crop Record")
    col1, col2, col3 = st.columns(3)
    with col1:
        fc_crop   = st.text_input("Crop Name", key="fc_crop", placeholder="e.g. Wheat")
        fc_area   = st.number_input("Area (acres)", min_value=0.1, value=1.0, step=0.5, key="fc_area")
        fc_season = st.selectbox("Season", ["Kharif 2025","Rabi 2025-26","Zaid 2026"], key="fc_season")
    with col2:
        fc_yield_q   = st.number_input("Actual Yield (quintals)", min_value=0.0, value=18.0, step=0.5, key="fc_yield")
        fc_price     = st.number_input("Selling Price (₹/quintal)", min_value=0, value=2200, step=50, key="fc_price")
        fc_govt_sub  = st.number_input("Govt Subsidy Received (₹)", min_value=0, value=0, step=500, key="fc_sub")
    with col3:
        fc_seed    = st.number_input("Seed Cost (₹)", min_value=0, value=1500, step=100, key="fc_seed")
        fc_fert    = st.number_input("Fertilizer Cost (₹)", min_value=0, value=3000, step=100, key="fc_fert")
        fc_labour  = st.number_input("Labour Cost (₹)", min_value=0, value=2000, step=100, key="fc_labour")
        fc_other   = st.number_input("Other Costs (₹)", min_value=0, value=500, step=100, key="fc_other")

    if st.button("➕ Add Record", use_container_width=True):
        if fc_crop:
            revenue  = fc_yield_q * fc_price + fc_govt_sub
            total_cost = fc_seed + fc_fert + fc_labour + fc_other
            profit   = revenue - total_cost
            roi      = round((profit / total_cost * 100) if total_cost > 0 else 0, 1)
            st.session_state.farm_records.append({
                "Crop": fc_crop.capitalize(), "Season": fc_season, "Area (acres)": fc_area,
                "Yield (q)": fc_yield_q, "Price (₹/q)": fc_price,
                "Revenue (₹)": revenue, "Total Cost (₹)": total_cost,
                "Profit (₹)": profit, "ROI (%)": roi,
                "Yield/acre": round(fc_yield_q / fc_area, 1),
            })
            st.success(f"✅ Added {fc_crop} — Profit: ₹{profit:,} | ROI: {roi}%")
        else:
            st.warning("Please enter a crop name.")

    if st.session_state.farm_records:
        df = pd.DataFrame(st.session_state.farm_records)
        st.markdown("---")
        st.subheader("📊 Season Summary")
        total_revenue = df["Revenue (₹)"].sum()
        total_cost    = df["Total Cost (₹)"].sum()
        total_profit  = df["Profit (₹)"].sum()
        avg_roi       = df["ROI (%)"].mean()
        best_crop     = df.loc[df["Profit (₹)"].idxmax(), "Crop"]

        m1,m2,m3,m4,m5 = st.columns(5)
        m1.metric("Total Revenue", f"₹{total_revenue:,.0f}")
        m2.metric("Total Cost", f"₹{total_cost:,.0f}")
        m3.metric("Net Profit", f"₹{total_profit:,.0f}", delta="Profit" if total_profit>0 else "Loss")
        m4.metric("Avg ROI", f"{avg_roi:.1f}%")
        m5.metric("Best Crop", best_crop)

        st.subheader("📋 All Records")
        st.dataframe(df, use_container_width=True, hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            fig = px.bar(df, x="Crop", y="Profit (₹)", color="Season",
                         title="Profit by Crop", color_discrete_sequence=px.colors.qualitative.Set2)
            st.plotly_chart(fig, use_container_width=True)
        with col_b:
            fig2 = px.scatter(df, x="Area (acres)", y="Yield/acre", size="Revenue (₹)",
                              color="Crop", title="Yield Efficiency by Crop & Area")
            st.plotly_chart(fig2, use_container_width=True)

        fig3 = px.bar(df.melt(id_vars="Crop", value_vars=["Revenue (₹)","Total Cost (₹)","Profit (₹)"],
                               var_name="Type", value_name="Amount"),
                      x="Crop", y="Amount", color="Type", barmode="group",
                      title="Revenue vs Cost vs Profit Comparison")
        st.plotly_chart(fig3, use_container_width=True)

        if st.button("🗑️ Clear All Records", use_container_width=True):
            st.session_state.farm_records = []
            st.rerun()
    else:
        st.info("No records yet. Add your first crop above to start tracking profits.")