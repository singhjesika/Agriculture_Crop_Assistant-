import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import streamlit as st
import pandas as pd
import plotly.express as px
import groq

from models.crop_recommender import CropRecommender
from models.fertilizer import FertilizerAdvisor
from models.yield_predictor import YieldPredictor
from models.disease_detector import DiseaseDetector
from services.weather_service import WeatherService


st.set_page_config(page_title="🌾 Agriculture Crop Assistant", layout="wide")

st.title("🌾 Agriculture Crop Assistant System")

menu = st.sidebar.selectbox(
    "Select Service",
    ["🌱 Crop Recommendation", "🧪 Fertilizer Suggestion", "📈 Yield Prediction",
     "🍃 Disease Detection", "⛅ Weather Info", "🤖 AI Farm Advisor", "📊 Mandi Price Tracker", "🌊 Irrigation Scheduler", "📄 Soil Report Card"]
)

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


# ------------------ Crop Recommendation ------------------
if menu == "🌱 Crop Recommendation":
    st.header("🌱 Crop Recommendation")

    col1, col2 = st.columns(2)

    with col1:
        N = st.number_input("Nitrogen (kg/ha)", min_value=0, max_value=200, value=50, step=1)
        P = st.number_input("Phosphorus (kg/ha)", min_value=0, max_value=200, value=40, step=1)
        K = st.number_input("Potassium (kg/ha)", min_value=0, max_value=200, value=40, step=1)
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1, format="%.1f")

    with col2:
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=25.0, step=0.5, format="%.1f")
        humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=70, step=1)
        rainfall = st.number_input("Rainfall (mm)", min_value=0, max_value=5000, value=100, step=1)

    if st.button("🌱 Recommend Crop"):
        model = load_crop_model()
        result = model.predict(N, P, K, temperature, humidity, ph, rainfall)
        st.success(f"🌱 Recommended Crop: {result}")

        st.subheader("📊 Your Soil Profile")
        soil_data = {"Nutrient": ["Nitrogen", "Phosphorus", "Potassium"], "Value (kg/ha)": [N, P, K]}
        st.bar_chart(pd.DataFrame(soil_data).set_index("Nutrient"))

        st.subheader("💡 Soil pH Advisory")
        if ph < 5.5:
            st.warning("⚠️ Soil is too acidic. Consider adding lime to raise pH.")
        elif ph > 7.5:
            st.warning("⚠️ Soil is too alkaline. Consider adding sulfur or organic matter.")
        else:
            st.info("✅ Soil pH is in a healthy range for most crops.")


# ------------------ Fertilizer Suggestion ------------------
elif menu == "🧪 Fertilizer Suggestion":
    st.header("🧪 Fertilizer Suggestion")

    crop = st.text_input("Crop Name")

    col1, col2 = st.columns(2)
    with col1:
        nitrogen = st.number_input("Nitrogen Level (kg/ha)", min_value=0, max_value=200, value=30, step=1)
        phosphorus = st.number_input("Phosphorus Level (kg/ha)", min_value=0, max_value=200, value=30, step=1)
    with col2:
        potassium = st.number_input("Potassium Level (kg/ha)", min_value=0, max_value=200, value=30, step=1)
        area = st.number_input("Field Area (acres)", min_value=1, max_value=1000, value=1, step=1)

    if st.button("🧪 Suggest Fertilizer"):
        fert = load_fertilizer_model()
        result = fert.suggest(crop, nitrogen, phosphorus, potassium)
        st.success(f"🧪 Suggested Fertilizer: {result}")

        st.subheader("⚠️ Deficiency Advisory")
        if nitrogen < 20:
            st.warning("🟡 Low Nitrogen → Apply Urea or Ammonium Nitrate")
        if phosphorus < 15:
            st.warning("🟠 Low Phosphorus → Apply DAP (Di-Ammonium Phosphate)")
        if potassium < 15:
            st.warning("🔴 Low Potassium → Apply MOP (Muriate of Potash)")

        st.subheader("📦 Estimated Quantity Needed")
        st.info(f"For {area} acres → Apply approximately **{round(area * 50)} kg** of recommended fertilizer.")


# ------------------ Yield Prediction ------------------
elif menu == "📈 Yield Prediction":
    st.header("📈 Yield Prediction")

    col1, col2 = st.columns(2)
    with col1:
        crop = st.text_input("Crop Name")
        area = st.number_input("Area (acres)", min_value=1, max_value=1000, value=1, step=1)
        rainfall = st.number_input("Rainfall (mm)", min_value=0, max_value=5000, value=100, step=1)
    with col2:
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=25.0, step=0.5, format="%.1f")
        humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=70, step=1)
        market_price = st.number_input("Market Price (₹/quintal)", min_value=0, value=2000, step=100)
        input_cost = st.number_input("Input Cost (₹)", min_value=0, value=5000, step=500)

    if st.button("📈 Predict Yield"):
        yp = load_yield_model()
        result = yp.predict(crop, area, rainfall, temperature, humidity)
        st.success(f"📈 Predicted Yield: {result}")

        st.subheader("💰 Profit Estimator")
        try:
            yield_value = float(str(result).split()[0])
            revenue = yield_value * market_price
            profit = revenue - input_cost
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Estimated Revenue", f"₹{revenue:,.0f}")
            col_b.metric("Input Cost", f"₹{input_cost:,.0f}")
            col_c.metric("Net Profit", f"₹{profit:,.0f}", delta=f"{'Profit' if profit > 0 else 'Loss'}")
        except:
            st.info("Enter numeric yield to see profit estimate.")

        st.subheader("📊 Yield Trend (Last 5 Years)")
        trend_data = pd.DataFrame({
            "Year": [2020, 2021, 2022, 2023, 2024],
            "Yield (quintals)": [18, 20, 17, 22, 21]
        })
        fig = px.line(trend_data, x="Year", y="Yield (quintals)", markers=True, title=f"{crop} Yield Trend")
        st.plotly_chart(fig, use_container_width=True)


# ------------------ Disease Detection ------------------
elif menu == "🍃 Disease Detection":
    st.header("🍃 Disease Detection")

    input_method = st.radio("Choose Input Method", ["📁 Upload Image", "📷 Use Camera"])

    if input_method == "📁 Upload Image":
        uploaded_file = st.file_uploader("🍃 Upload Leaf Image", type=["jpg", "png", "jpeg"])
    else:
        uploaded_file = st.camera_input("📷 Take a Photo of the Leaf")

    if uploaded_file is not None:
        st.image(uploaded_file, caption="🍃 Uploaded Image", use_container_width=True)

        detector = load_disease_model()
        result = detector.detect(uploaded_file)

        result_str = str(result)
        lines = result_str.split("\n")
        first_line = lines[0]

        try:
            confidence = int(''.join(filter(str.isdigit, first_line.split("%")[0][-3:])))
        except:
            confidence = 70

        disease_label = first_line.split("(")[0].strip()

        st.success(f"🔍 Disease Detected: {disease_label}")

        st.subheader("📊 Detection Confidence")
        st.progress(confidence)
        st.caption(f"{confidence}% confidence")

        if len(lines) > 1:
            for line in lines[1:]:
                if line.strip():
                    st.info(line.strip())


# ------------------ Weather Info ------------------
elif menu == "⛅ Weather Info":
    st.header("⛅ Weather Information")

    st.caption("💡 Tip: Enter your nearest town or district name for accurate results.")
    city = st.text_input("Enter City Name", placeholder="e.g. Lucknow, Pilibhit, Agra")

    if st.button("⛅ Get Weather"):
        weather = WeatherService()
        result = weather.get_weather(city)
        st.write(result)

        st.subheader("🌾 Farming Advisory")
        if isinstance(result, dict):
            temp = result.get("temperature", result.get("temp", 0))
            humidity = result.get("humidity", 0)
            rain_chance = result.get("rain_probability", 0)
            condition = result.get("condition", "").lower()

            if "rain" in condition or rain_chance > 70:
                st.warning("🌧️ High chance of rain. Avoid irrigation and harvesting today.")
            if humidity > 80:
                st.warning("💧 High humidity detected. Watch out for fungal disease risk.")
            if temp > 38:
                st.warning("🌡️ Extreme heat. Ensure crops are adequately watered.")
            elif temp > 30:
                st.warning("☀️ Hot conditions. Ensure adequate soil moisture for crops.")
            elif temp < 10:
                st.warning("❄️ Cold conditions. Protect crops from frost damage.")
            else:
                st.success("✅ Weather conditions are favorable for farming today.")


# ================== 🤖 AI Farm Advisor  ==================
elif menu == "🤖 AI Farm Advisor":
    st.header("🤖 AI Farm Advisor")
    st.caption("Ask me anything about crops, soil, pests, weather, fertilizers, or farming practices in India!")

    # ── Sidebar context panel ──────────────────────────────────────────
    with st.sidebar:
        st.markdown("---")
        st.subheader("🌾 Your Farm Context (Optional)")
        st.caption("Fill these to get personalised advice")
        ctx_state   = st.text_input("State",        placeholder="e.g. Uttar Pradesh")
        ctx_crop    = st.text_input("Current Crop",  placeholder="e.g. Wheat")
        ctx_area    = st.text_input("Farm Area",     placeholder="e.g. 5 acres")
        ctx_season  = st.selectbox("Season", ["", "Kharif (Jun–Nov)", "Rabi (Nov–Apr)", "Zaid (Apr–Jun)"])
        ctx_soil    = st.selectbox("Soil Type", ["", "Alluvial", "Black", "Red", "Laterite", "Sandy", "Clay"])

        st.markdown("---")
        st.subheader("🌐 Language")
        lang = st.selectbox("Reply in", [
            "English",
            "Hindi (हिंदी)",
            "Tamil (தமிழ்)",
            "Telugu (తెలుగు)",
            "Marathi (मराठी)",
            "Bengali (বাংলা)",
            "Gujarati (ગુજરાતી)",
            "Kannada (ಕನ್ನಡ)",
            "Punjabi (ਪੰਜਾਬੀ)",
            "Odia (ଓଡ଼ିଆ)",
            "Malayalam (മലയാളം)",
        ])

        st.markdown("---")
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

    # ── Build system prompt ───────────────────────────────────────────
    context_parts = []
    if ctx_state:  context_parts.append(f"State: {ctx_state}")
    if ctx_crop:   context_parts.append(f"Crop: {ctx_crop}")
    if ctx_area:   context_parts.append(f"Farm area: {ctx_area}")
    if ctx_season: context_parts.append(f"Season: {ctx_season}")
    if ctx_soil:   context_parts.append(f"Soil type: {ctx_soil}")
    context_str = (", ".join(context_parts)) if context_parts else "not provided"

    LANG_MAP = {
        "English":            "Always reply in clear, simple English.",
        "Hindi (हिंदी)":      "Always reply in Hindi (Devanagari script). Use simple, rural-friendly Hindi.",
        "Tamil (தமிழ்)":      "Always reply in Tamil script. Use simple Tamil suitable for farmers.",
        "Telugu (తెలుగు)":    "Always reply in Telugu script. Use simple Telugu suitable for farmers.",
        "Marathi (मराठी)":    "Always reply in Marathi (Devanagari script). Use simple rural Marathi.",
        "Bengali (বাংলা)":    "Always reply in Bengali script. Use simple Bengali for farmers.",
        "Gujarati (ગુજરાતી)": "Always reply in Gujarati script. Use simple Gujarati for farmers.",
        "Kannada (ಕನ್ನಡ)":   "Always reply in Kannada script. Use simple Kannada for farmers.",
        "Punjabi (ਪੰਜਾਬੀ)":  "Always reply in Punjabi (Gurmukhi script). Use simple Punjabi for farmers.",
        "Odia (ଓଡ଼ିଆ)":      "Always reply in Odia script. Use simple Odia for farmers.",
        "Malayalam (മലയാളം)": "Always reply in Malayalam script. Use simple Malayalam for farmers.",
    }
    lang_instruction = LANG_MAP.get(lang, "Always reply in clear, simple English.")

    SYSTEM_PROMPT = f"""You are an expert Indian agricultural advisor with deep knowledge of:
- Crop cultivation, soil health, fertilizers, and pest/disease management
- Indian farming practices, seasons (Kharif/Rabi/Zaid), and government schemes (PM-KISAN, MSP, soil health cards)
- Regional crop varieties suited to different Indian states
- Organic and sustainable farming practices
- Water management and irrigation techniques

Farmer's context: {context_str}

{lang_instruction}

Guidelines:
- Give practical, actionable advice suited for farmers worldwide
- Mention specific fertilizer names, doses, and timing when relevant
- Reference local/regional crop names and varieties where applicable
- Keep answers concise but complete (3-6 sentences usually)
- If asked about government schemes, provide accurate scheme names for that country
- Always consider cost-effectiveness for small, marginal and large-scale farmers
- When disease/pest is mentioned, suggest both chemical AND organic solutions
- Consider local climate, soil conditions and farming practices of the farmer's region
- Provide advice relevant to both developing and developed agricultural systems
- Use metric units by default but mention imperial units where commonly used
"""

    # ── Session state for chat history ───────────────────────────────
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # ── Quick-question chips ──────────────────────────────────────────
    st.markdown("**💡 Quick Questions:**")
    quick_cols = st.columns(3)
    quick_questions = [
        "Best crops for Rabi season in UP?",
        "How to treat yellow leaves in wheat?",
        "Which fertilizer for paddy at tillering stage?",
        "How to increase soil organic carbon?",
        "Signs of nitrogen deficiency in crops?",
        "Best time to sow mustard in North India?",
    ]
    for i, q in enumerate(quick_questions):
        with quick_cols[i % 3]:
            if st.button(q, key=f"quick_{i}", use_container_width=True):
                st.session_state.chat_history.append({"role": "user", "content": q})
                st.rerun()

    st.markdown("---")

    # ── Render existing chat messages ────────────────────────────────
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_history:
            st.info("👋 Namaste! I'm your AI Farm Advisor. Ask me anything about farming — crops, pests, soil, fertilizers, schemes, and more!")
        else:
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    with st.chat_message("user", avatar="👨‍🌾"):
                        st.markdown(msg["content"])
                else:
                    with st.chat_message("assistant", avatar="🌾"):
                        st.markdown(msg["content"])

    # ── Chat input ────────────────────────────────────────────────────
    user_input = st.chat_input("Ask your farming question here... (e.g. 'My wheat leaves are turning yellow, what should I do?')")

    # ── Process new message (typed OR quick-question chip) ───────────
    # Detect if we need to generate a reply: last message is from user and has no reply yet
    needs_reply = (
        st.session_state.chat_history
        and st.session_state.chat_history[-1]["role"] == "user"
        and (len(st.session_state.chat_history) < 2
             or st.session_state.chat_history[-2]["role"] != "user")
        # more robust: check that we don't already have an assistant reply for this turn
    )
    # Actually simpler: just check last message role
    needs_reply = bool(
        st.session_state.chat_history
        and st.session_state.chat_history[-1]["role"] == "user"
    )
    # But we only want to generate once — so track with a flag
    if "last_processed_len" not in st.session_state:
        st.session_state.last_processed_len = 0

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.rerun()

    # Generate AI reply if last message is user and we haven't replied yet
    if (st.session_state.chat_history
            and st.session_state.chat_history[-1]["role"] == "user"
            and len(st.session_state.chat_history) != st.session_state.last_processed_len):

        st.session_state.last_processed_len = len(st.session_state.chat_history)

        with st.spinner("🌾 Thinking..."):
            try:
                client = groq.Groq(api_key=st.secrets["GROQ_API_KEY"])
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
                st.error(f"❌ Error: {str(e)}")

# ================== 📊 Mandi Price Tracker (NEW FEATURE) ==================
elif menu == "📊 Mandi Price Tracker":
    import requests
    from datetime import datetime, timedelta
    import random

    st.header("📊 Mandi Price Tracker")
    st.caption("Check live mandi prices for your crop across major markets in India")

    # ------------------ Sample Data (Fallback) ------------------
    MANDI_DATA = {
        "Wheat": {
            "Agra":      [2150, 2180, 2200, 2175, 2190, 2210, 2230],
            "Lucknow":   [2100, 2120, 2140, 2130, 2160, 2180, 2200],
            "Kanpur":    [2080, 2100, 2110, 2095, 2130, 2150, 2170],
            "Varanasi":  [2050, 2070, 2090, 2080, 2110, 2130, 2145],
            "Mathura":   [2160, 2190, 2210, 2200, 2220, 2240, 2260],
            "Meerut":    [2120, 2140, 2155, 2145, 2165, 2185, 2200],
        },
        "Rice": {
            "Agra":      [1850, 1870, 1890, 1880, 1910, 1930, 1950],
            "Lucknow":   [1900, 1920, 1940, 1930, 1960, 1980, 2000],
            "Kanpur":    [1820, 1840, 1860, 1850, 1870, 1895, 1910],
            "Varanasi":  [1950, 1970, 1990, 1980, 2000, 2020, 2040],
            "Mathura":   [1800, 1820, 1840, 1830, 1855, 1870, 1890],
            "Meerut":    [1870, 1890, 1910, 1900, 1925, 1945, 1960],
        },
        "Mustard": {
            "Agra":      [5100, 5150, 5200, 5180, 5220, 5260, 5300],
            "Lucknow":   [5050, 5090, 5130, 5110, 5160, 5200, 5240],
            "Kanpur":    [5000, 5040, 5080, 5060, 5100, 5140, 5180],
            "Varanasi":  [4980, 5020, 5060, 5040, 5080, 5120, 5160],
            "Mathura":   [5200, 5250, 5300, 5280, 5320, 5360, 5400],
            "Meerut":    [5080, 5120, 5160, 5140, 5180, 5220, 5260],
        },
        "Potato": {
            "Agra":      [800,  820,  850,  840,  870,  900,  920],
            "Lucknow":   [780,  800,  820,  810,  840,  860,  880],
            "Kanpur":    [760,  780,  800,  790,  815,  835,  855],
            "Varanasi":  [750,  770,  790,  780,  800,  820,  840],
            "Mathura":   [820,  845,  870,  860,  885,  910,  930],
            "Meerut":    [790,  810,  830,  820,  845,  865,  885],
        },
        "Sugarcane": {
            "Agra":      [350,  355,  360,  358,  362,  365,  368],
            "Lucknow":   [345,  350,  355,  352,  357,  360,  363],
            "Kanpur":    [340,  345,  350,  348,  352,  356,  359],
            "Varanasi":  [338,  343,  348,  345,  350,  354,  357],
            "Mathura":   [355,  360,  365,  363,  367,  371,  374],
            "Meerut":    [348,  353,  358,  356,  360,  364,  367],
        },
        "Onion": {
            "Agra":      [1200, 1250, 1300, 1280, 1320, 1360, 1400],
            "Lucknow":   [1150, 1200, 1250, 1230, 1270, 1310, 1350],
            "Kanpur":    [1100, 1150, 1200, 1180, 1220, 1260, 1300],
            "Varanasi":  [1180, 1230, 1280, 1260, 1300, 1340, 1380],
            "Mathura":   [1250, 1300, 1350, 1330, 1370, 1410, 1450],
            "Meerut":    [1220, 1270, 1320, 1300, 1340, 1380, 1420],
        },
    }

    MSP_2024 = {
        "Wheat":     2275,
        "Rice":      2183,
        "Mustard":   5650,
        "Potato":    None,
        "Sugarcane": 340,
        "Onion":     None,
    }

    # ------------------ UI ------------------
    col1, col2 = st.columns(2)
    with col1:
        selected_crop = st.selectbox(
            "🌾 Select Crop",
            ["Wheat", "Rice", "Mustard", "Potato", "Sugarcane", "Onion", "Gram (Chana)", "Lentil (Masoor)", "Peas (Matar)", "Soybean", "Maize", "Barley", "Groundnut", "Turmeric", "Garlic"]
        )
    with col2:
        selected_mandis = st.multiselect(
            "🏪 Select Mandis to Compare",
            ["Agra", "Lucknow", "Kanpur", "Varanasi", "Mathura", "Meerut"],
            default=["Agra", "Lucknow", "Mathura"]
        )

    if st.button("🔍 Get Mandi Prices", use_container_width=True):
        if not selected_mandis:
            st.warning("⚠️ Please select at least one mandi.")
        else:
            st.markdown("---")

            # ── Generate last 7 days dates ──
            today = datetime.today()
            dates = [(today - timedelta(days=6 - i)).strftime("%d %b") for i in range(7)]

            # ── Today's price cards ──
            st.subheader("💰 Today's Prices (₹/Quintal)")
            price_cols = st.columns(len(selected_mandis))
            today_prices = {}

            for i, mandi in enumerate(selected_mandis):
                price = MANDI_DATA[selected_crop][mandi][-1]
                prev  = MANDI_DATA[selected_crop][mandi][-2]
                delta = price - prev
                today_prices[mandi] = price
                with price_cols[i]:
                    st.metric(
                        label=f"🏪 {mandi}",
                        value=f"₹{price:,}",
                        delta=f"₹{delta:+} vs yesterday"
                    )

            st.markdown("---")

            # ── Best mandi to sell ──
            best_mandi  = max(today_prices, key=today_prices.get)
            worst_mandi = min(today_prices, key=today_prices.get)
            best_price  = today_prices[best_mandi]
            worst_price = today_prices[worst_mandi]
            profit_diff = best_price - worst_price

            col_a, col_b = st.columns(2)
            with col_a:
                st.success(f"✅ **Best Mandi to Sell:** {best_mandi} @ ₹{best_price:,}/quintal")
            with col_b:
                if profit_diff > 0:
                    st.info(f"💡 Selling in {best_mandi} instead of {worst_mandi} gives **₹{profit_diff:,} extra per quintal**")

            # ── MSP Advisory ──
            msp = MSP_2024.get(selected_crop)
            if msp:
                st.markdown("---")
                st.subheader("🏛️ MSP Advisory")
                if best_price >= msp:
                    st.success(f"✅ Current market price (₹{best_price:,}) is **ABOVE** MSP (₹{msp:,}). Good time to sell!")
                else:
                    st.warning(f"⚠️ Current market price (₹{best_price:,}) is **BELOW** MSP (₹{msp:,}). Consider selling through government procurement.")

            st.markdown("---")

            # ── Price Trend Chart ──
            st.subheader("📈 Price Trend — Last 7 Days")
            trend_rows = []
            for mandi in selected_mandis:
                for j, date in enumerate(dates):
                    trend_rows.append({
                        "Date":  date,
                        "Mandi": mandi,
                        "Price (₹/Quintal)": MANDI_DATA[selected_crop][mandi][j]
                    })
            trend_df = pd.DataFrame(trend_rows)
            fig = px.line(
                trend_df, x="Date", y="Price (₹/Quintal)",
                color="Mandi", markers=True,
                title=f"{selected_crop} Price Trend Across Mandis"
            )
            fig.update_layout(hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)

            # ── Price Comparison Bar Chart ──
            st.subheader("📊 Today's Price Comparison")
            bar_df = pd.DataFrame({
                "Mandi": list(today_prices.keys()),
                "Price (₹/Quintal)": list(today_prices.values())
            })
            fig2 = px.bar(
                bar_df, x="Mandi", y="Price (₹/Quintal)",
                color="Price (₹/Quintal)",
                color_continuous_scale="Greens",
                title=f"{selected_crop} — Today's Price Comparison"
            )
            if msp:
                fig2.add_hline(
                    y=msp, line_dash="dash", line_color="red",
                    annotation_text=f"MSP ₹{msp:,}", annotation_position="top right"
                )
            st.plotly_chart(fig2, use_container_width=True)

            # ── Sell Timing Advisory ──
            st.markdown("---")
            st.subheader("⏰ Sell Timing Advisory")
            week_avg  = sum(MANDI_DATA[selected_crop][best_mandi]) / 7
            today_val = MANDI_DATA[selected_crop][best_mandi][-1]

            if today_val >= max(MANDI_DATA[selected_crop][best_mandi]):
                st.success("🚀 **Prices are at 7-day HIGH!** This is the BEST time to sell now!")
            elif today_val >= week_avg:
                st.info("📈 **Prices are above weekly average.** Good time to sell.")
            else:
                st.warning("📉 **Prices are below weekly average.** Consider waiting 2-3 days.")

            # ── Profit Calculator ──
            st.markdown("---")
            st.subheader("💰 Profit Calculator")
            calc_col1, calc_col2 = st.columns(2)
            with calc_col1:
                qty = st.number_input("Your Quantity (Quintals)", min_value=1, value=10, step=1)
            with calc_col2:
                transport = st.number_input("Transport Cost (₹)", min_value=0, value=500, step=100)

            if qty:
                gross   = qty * best_price
                net     = gross - transport
                st.markdown(f"""
                | Detail | Amount |
                |---|---|
                | Quantity | {qty} Quintals |
                | Best Price ({best_mandi}) | ₹{best_price:,}/quintal |
                | Gross Revenue | ₹{gross:,} |
                | Transport Cost | ₹{transport:,} |
                | **Net Revenue** | **₹{net:,}** |
                """)

# ================== 🌊 Irrigation Scheduler  ==================
elif menu == "🌊 Irrigation Scheduler":
    from datetime import datetime, timedelta

    st.header("🌊 Irrigation Scheduler")
    st.caption("Get a smart 7-day irrigation plan based on your crop, soil, and weather conditions")

    # ------------------ Crop Water Requirements (mm/day) ------------------
    CROP_WATER = {
        "Wheat":      {"germination": 4, "vegetative": 5, "flowering": 7, "maturity": 4},
        "Rice":       {"germination": 8, "vegetative": 10,"flowering": 12,"maturity": 8},
        "Mustard":    {"germination": 3, "vegetative": 4, "flowering": 6, "maturity": 3},
        "Sugarcane":  {"germination": 5, "vegetative": 8, "flowering": 10,"maturity": 6},
        "Potato":     {"germination": 4, "vegetative": 6, "flowering": 8, "maturity": 5},
        "Maize":      {"germination": 4, "vegetative": 6, "flowering": 8, "maturity": 5},
        "Onion":      {"germination": 3, "vegetative": 5, "flowering": 6, "maturity": 4},
        "Tomato":     {"germination": 4, "vegetative": 6, "flowering": 8, "maturity": 5},
        "Chickpea":   {"germination": 3, "vegetative": 4, "flowering": 5, "maturity": 3},
        "Soybean":    {"germination": 4, "vegetative": 5, "flowering": 7, "maturity": 4},
    }

    SOIL_RETENTION = {
        "Alluvial":  0.85,
        "Black":     0.90,
        "Red":       0.70,
        "Sandy":     0.55,
        "Clay":      0.95,
        "Laterite":  0.65,
    }

    WEATHER_FORECAST = {
        "Sunny (No Rain)":    [0, 0, 0, 0, 0, 0, 0],
        "Partly Cloudy":      [0, 0, 5, 0, 0, 3, 0],
        "Rain Expected":      [0, 10, 15, 5, 0, 0, 8],
        "Heavy Rain":         [15, 20, 20, 10, 5, 0, 0],
    }

    # ------------------ UI ------------------
    col1, col2 = st.columns(2)
    with col1:
        crop        = st.selectbox("🌾 Crop", list(CROP_WATER.keys()))
        soil        = st.selectbox("🪨 Soil Type", list(SOIL_RETENTION.keys()))
        growth      = st.selectbox("🌱 Growth Stage", ["germination", "vegetative", "flowering", "maturity"])
        area        = st.number_input("📐 Field Area (acres)", min_value=1, max_value=500, value=5, step=1)

    with col2:
        weather     = st.selectbox("⛅ Weather Forecast (Next 7 Days)", list(WEATHER_FORECAST.keys()))
        method      = st.selectbox("💧 Irrigation Method", ["Flood", "Drip", "Sprinkler", "Furrow"])
        water_cost  = st.number_input("💰 Water Cost (₹ per 1000 litres)", min_value=0, value=10, step=1)
        start_date  = st.date_input("📅 Schedule Start Date", value=datetime.today())

    METHOD_EFFICIENCY = {"Flood": 0.60, "Drip": 0.90, "Sprinkler": 0.80, "Furrow": 0.65}

    if st.button("🌊 Generate Irrigation Schedule", use_container_width=True):
        st.markdown("---")

        base_water      = CROP_WATER[crop][growth]
        soil_factor     = SOIL_RETENTION[soil]
        efficiency      = METHOD_EFFICIENCY[method]
        rain_forecast   = WEATHER_FORECAST[weather]
        area_hectares   = area * 0.4047

        # ── Generate 7-day schedule ──
        schedule = []
        total_water_litres = 0

        for i in range(7):
            date        = start_date + timedelta(days=i)
            rain        = rain_forecast[i]
            net_needed  = max(0, base_water - rain)
            adjusted    = (net_needed * soil_factor) / efficiency
            litres      = adjusted * area_hectares * 10000 / 10
            total_water_litres += litres

            if adjusted < 1:
                action   = "⏭️ Skip"
                color    = "🟢"
                duration = 0
            elif adjusted < 3:
                action   = "💧 Light"
                color    = "🟡"
                duration = round(litres / 600)
            elif adjusted < 6:
                action   = "💦 Moderate"
                color    = "🟠"
                duration = round(litres / 600)
            else:
                action   = "🌊 Heavy"
                color    = "🔴"
                duration = round(litres / 600)

            schedule.append({
                "Day":              f"Day {i+1}",
                "Date":             date.strftime("%a, %d %b"),
                "Rainfall (mm)":    rain,
                "Water Needed (mm)":round(adjusted, 1),
                "Litres Required":  round(litres),
                "Action":           f"{color} {action}",
                "Duration (min)":   duration if duration > 0 else "—",
            })

        # ── Summary Cards ──
        st.subheader("📊 7-Day Summary")
        irrigation_days = sum(1 for s in schedule if "Skip" not in s["Action"])
        total_cost      = (total_water_litres / 1000) * water_cost
        water_saved_pct = round((1 - efficiency) * 100) if method != "Flood" else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("💧 Total Water", f"{round(total_water_litres/1000):,} KL")
        c2.metric("📅 Irrigation Days", f"{irrigation_days} / 7 days")
        c3.metric("💰 Est. Water Cost", f"₹{round(total_cost):,}")
        c4.metric("🌱 Crop Stage", growth.capitalize())

        st.markdown("---")

        # ── Daily Schedule Table ──
        st.subheader("📅 Day-by-Day Irrigation Plan")
        df = pd.DataFrame(schedule)
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("---")

        # ── Water Usage Chart ──
        st.subheader("📈 Daily Water Requirement Chart")
        chart_df = pd.DataFrame({
            "Date":              [s["Date"] for s in schedule],
            "Water Needed (mm)": [s["Water Needed (mm)"] for s in schedule],
            "Rainfall (mm)":     [s["Rainfall (mm)"] for s in schedule],
        })
        fig = px.bar(
            chart_df, x="Date",
            y=["Water Needed (mm)", "Rainfall (mm)"],
            barmode="group",
            title=f"{crop} — Daily Water Need vs Rainfall",
            color_discrete_map={"Water Needed (mm)": "#1f77b4", "Rainfall (mm)": "#2ca02c"}
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # ── Smart Advisories ──
        st.subheader("💡 Smart Irrigation Tips")

        if method == "Flood":
            st.warning("⚠️ Flood irrigation wastes 40% water. Consider switching to **Drip** to save ₹" + str(round(total_cost * 0.4)) + " this week!")
        elif method == "Drip":
            st.success("✅ Drip irrigation is the most efficient method. You are saving up to 35% water vs flood irrigation!")

        if soil == "Sandy":
            st.warning("⚠️ Sandy soil drains fast. Irrigate in **shorter, more frequent sessions** to avoid water loss.")
        elif soil == "Clay":
            st.info("💧 Clay soil retains water well. Avoid over-irrigation — check soil moisture before each session.")

        if weather == "Rain Expected" or weather == "Heavy Rain":
            st.success("🌧️ Rain is forecast. Skip irrigation on rainy days to save water and money!")

        if growth == "flowering":
            st.warning("🌸 Flowering stage is critical — never let the crop dry out during this period!")
        elif growth == "maturity":
            st.info("🌾 Crop is near maturity — reduce irrigation gradually to improve grain quality.")

        # ── Method Comparison ──
        st.markdown("---")
        st.subheader("🔄 Irrigation Method Comparison")
        methods     = ["Flood", "Furrow", "Sprinkler", "Drip"]
        efficiencies = [60, 65, 80, 90]
        comp_df = pd.DataFrame({"Method": methods, "Efficiency (%)": efficiencies})
        fig2 = px.bar(
            comp_df, x="Method", y="Efficiency (%)",
            color="Efficiency (%)", color_continuous_scale="Blues",
            title="Water Use Efficiency by Irrigation Method"
        )
        fig2.add_hline(
            y=METHOD_EFFICIENCY[method] * 100,
            line_dash="dash", line_color="red",
            annotation_text=f"Your method: {method}",
            annotation_position="top right"
        )
        st.plotly_chart(fig2, use_container_width=True)

# ================== 📄 Soil Report Card (NEW FEATURE) ==================
elif menu == "📄 Soil Report Card":
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    import io
    from datetime import datetime

    st.header("📄 Soil Health Report Card")
    st.caption("Generate a professional soil health report — useful for bank loans, government schemes & farming decisions")

    st.subheader("👨‍🌾 Farmer Details")
    col1, col2 = st.columns(2)
    with col1:
        farmer_name  = st.text_input("Farmer Name",    placeholder="e.g. Ramesh Kumar")
        village      = st.text_input("Village / Town", placeholder="e.g. Sikandra, Agra")
        district     = st.text_input("District",       placeholder="e.g. Agra")
    with col2:
        state        = st.text_input("State",          placeholder="e.g. Uttar Pradesh", value="Uttar Pradesh")
        farm_area    = st.text_input("Farm Area",      placeholder="e.g. 5 acres")
        survey_no    = st.text_input("Survey / Khasra No.", placeholder="e.g. 123/4")

    st.markdown("---")
    st.subheader("🧪 Soil Test Results")
    col3, col4 = st.columns(2)
    with col3:
        nitrogen   = st.number_input("Nitrogen — N (kg/ha)",   min_value=0, max_value=600, value=240, step=1)
        phosphorus = st.number_input("Phosphorus — P (kg/ha)", min_value=0, max_value=200, value=18,  step=1)
        potassium  = st.number_input("Potassium — K (kg/ha)",  min_value=0, max_value=400, value=180, step=1)
        ph         = st.number_input("Soil pH",                min_value=0.0, max_value=14.0, value=6.8, step=0.1, format="%.1f")
    with col4:
        organic    = st.number_input("Organic Carbon (%)",     min_value=0.0, max_value=5.0,  value=0.65, step=0.01, format="%.2f")
        ec         = st.number_input("Electrical Conductivity (dS/m)", min_value=0.0, max_value=10.0, value=0.42, step=0.01, format="%.2f")
        soil_type  = st.selectbox("Soil Type", ["Alluvial", "Black", "Red", "Sandy", "Clay", "Laterite"])
        crop_grown = st.text_input("Current / Planned Crop", placeholder="e.g. Wheat")

    st.markdown("---")

    # ── Helper: status labels ──
    def n_status(v):
        if v < 280: return "Low", "#e74c3c"
        if v < 560: return "Medium", "#f39c12"
        return "High", "#27ae60"

    def p_status(v):
        if v < 10:  return "Low", "#e74c3c"
        if v < 25:  return "Medium", "#f39c12"
        return "High", "#27ae60"

    def k_status(v):
        if v < 110: return "Low", "#e74c3c"
        if v < 280: return "Medium", "#f39c12"
        return "High", "#27ae60"

    def ph_status(v):
        if v < 5.5: return "Acidic", "#e74c3c"
        if v > 7.5: return "Alkaline", "#f39c12"
        return "Optimal", "#27ae60"

    def oc_status(v):
        if v < 0.5: return "Low", "#e74c3c"
        if v < 0.75:return "Medium", "#f39c12"
        return "High", "#27ae60"

    # ── Live Preview ──
    ns, _ = n_status(nitrogen)
    ps, _ = p_status(phosphorus)
    ks, _ = k_status(potassium)
    phs,_ = ph_status(ph)
    ocs,_ = oc_status(organic)

    st.subheader("📊 Live Soil Health Preview")
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Nitrogen",        f"{nitrogen} kg/ha", ns)
    p2.metric("Phosphorus",      f"{phosphorus} kg/ha", ps)
    p3.metric("Potassium",       f"{potassium} kg/ha", ks)
    p4.metric("pH",              f"{ph}", phs)
    p5.metric("Organic Carbon",  f"{organic}%", ocs)

    st.markdown("---")

    if st.button("📄 Generate PDF Report Card", use_container_width=True):
        if not farmer_name:
            st.warning("⚠️ Please enter Farmer Name to generate the report.")
        else:
            # ────────────────────────────────────────────────────────────
            # BUILD PDF with ReportLab
            # ────────────────────────────────────────────────────────────
            buffer = io.BytesIO()
            doc    = SimpleDocTemplate(buffer, pagesize=A4,
                                       topMargin=1.5*cm, bottomMargin=1.5*cm,
                                       leftMargin=2*cm,  rightMargin=2*cm)

            styles = getSampleStyleSheet()
            GREEN  = colors.HexColor("#27ae60")
            DGREEN = colors.HexColor("#1e8449")
            LGRAY  = colors.HexColor("#f2f3f4")
            DGRAY  = colors.HexColor("#2c3e50")

            title_style = ParagraphStyle("title", fontSize=20, textColor=DGREEN,
                                         alignment=TA_CENTER, fontName="Helvetica-Bold", spaceAfter=4)
            sub_style   = ParagraphStyle("sub",   fontSize=11, textColor=DGRAY,
                                         alignment=TA_CENTER, fontName="Helvetica", spaceAfter=2)
            head_style  = ParagraphStyle("head",  fontSize=13, textColor=DGREEN,
                                         fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=6)
            body_style  = ParagraphStyle("body",  fontSize=10, textColor=DGRAY,
                                         fontName="Helvetica", spaceAfter=4)

            story = []

            # ── Header ──
            story.append(Paragraph("SOIL HEALTH REPORT CARD", title_style))
            story.append(Paragraph("Agriculture Crop Assistant System", sub_style))
            story.append(Paragraph(f"Generated on: {datetime.today().strftime('%d %B %Y')}", sub_style))
            story.append(HRFlowable(width="100%", thickness=2, color=GREEN, spaceAfter=10))

            # ── Farmer Info Table ──
            story.append(Paragraph("Farmer & Field Information", head_style))
            farmer_data = [
                ["Farmer Name",   farmer_name or "—",   "District",     district or "—"],
                ["Village/Town",  village or "—",        "State",        state or "—"],
                ["Farm Area",     farm_area or "—",      "Survey No.",   survey_no or "—"],
                ["Soil Type",     soil_type,             "Crop Grown",   crop_grown or "—"],
            ]
            farmer_table = Table(farmer_data, colWidths=[3.5*cm, 5.5*cm, 3.5*cm, 5.5*cm])
            farmer_table.setStyle(TableStyle([
                ("BACKGROUND",  (0,0), (0,-1), LGRAY),
                ("BACKGROUND",  (2,0), (2,-1), LGRAY),
                ("FONTNAME",    (0,0), (0,-1), "Helvetica-Bold"),
                ("FONTNAME",    (2,0), (2,-1), "Helvetica-Bold"),
                ("FONTSIZE",    (0,0), (-1,-1), 9),
                ("GRID",        (0,0), (-1,-1), 0.5, colors.HexColor("#bdc3c7")),
                ("ROWBACKGROUND",(0,0),(-1,-1), [colors.white, LGRAY]),
                ("PADDING",     (0,0), (-1,-1), 6),
            ]))
            story.append(farmer_table)
            story.append(Spacer(1, 12))

            # ── Soil Test Results Table ──
            story.append(HRFlowable(width="100%", thickness=1, color=GREEN, spaceAfter=6))
            story.append(Paragraph("Soil Test Results", head_style))

            def status_cell(label, value, unit, stext):
                return [label, f"{value} {unit}", stext]

            ns, nc = n_status(nitrogen)
            ps, pc = p_status(phosphorus)
            ks, kc = k_status(potassium)
            phs,phc= ph_status(ph)
            ocs,occ= oc_status(organic)

            soil_results = [
                ["Parameter", "Value", "Status", "Ideal Range"],
                ["Nitrogen (N)",         f"{nitrogen} kg/ha",  ns,   "280 - 560 kg/ha"],
                ["Phosphorus (P)",       f"{phosphorus} kg/ha",ps,   "10 - 25 kg/ha"],
                ["Potassium (K)",        f"{potassium} kg/ha", ks,   "110 - 280 kg/ha"],
                ["Soil pH",             f"{ph}",               phs,  "6.5 - 7.5"],
                ["Organic Carbon",      f"{organic}%",         ocs,  "0.5 - 0.75%"],
                ["Electrical Cond.",    f"{ec} dS/m",         "Normal" if ec < 1 else "High", "< 1.0 dS/m"],
            ]

            status_colors = {
                "Low": colors.HexColor("#fadbd8"),
                "Medium": colors.HexColor("#fef9e7"),
                "High": colors.HexColor("#d5f5e3"),
                "Optimal": colors.HexColor("#d5f5e3"),
                "Acidic": colors.HexColor("#fadbd8"),
                "Alkaline": colors.HexColor("#fef9e7"),
                "Normal": colors.HexColor("#d5f5e3"),
            }

            soil_table = Table(soil_results, colWidths=[5*cm, 4*cm, 3.5*cm, 5.5*cm])
            ts = TableStyle([
                ("BACKGROUND",  (0,0), (-1,0), DGREEN),
                ("TEXTCOLOR",   (0,0), (-1,0), colors.white),
                ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
                ("FONTSIZE",    (0,0), (-1,-1), 9),
                ("GRID",        (0,0), (-1,-1), 0.5, colors.HexColor("#bdc3c7")),
                ("ALIGN",       (1,0), (2,-1), "CENTER"),
                ("PADDING",     (0,0), (-1,-1), 7),
            ])
            for i, row in enumerate(soil_results[1:], start=1):
                status = row[2]
                bg = status_colors.get(status, colors.white)
                ts.add("BACKGROUND", (2, i), (2, i), bg)
            soil_table.setStyle(ts)
            story.append(soil_table)
            story.append(Spacer(1, 12))

            # ── Recommendations ──
            story.append(HRFlowable(width="100%", thickness=1, color=GREEN, spaceAfter=6))
            story.append(Paragraph("Fertilizer Recommendations", head_style))

            recs = []
            if ns == "Low":
                recs.append("NITROGEN is LOW — Apply 120 kg/ha Urea (split: 50% basal + 50% top dress at tillering)")
            elif ns == "Medium":
                recs.append("NITROGEN is MEDIUM — Apply 60 kg/ha Urea as top dressing")
            else:
                recs.append("NITROGEN is HIGH — No additional nitrogen required this season")

            if ps == "Low":
                recs.append("PHOSPHORUS is LOW — Apply 50 kg/ha DAP (Di-Ammonium Phosphate) at sowing")
            elif ps == "Medium":
                recs.append("PHOSPHORUS is MEDIUM — Apply 25 kg/ha SSP (Single Super Phosphate)")
            else:
                recs.append("PHOSPHORUS is HIGH — No phosphorus application needed")

            if ks == "Low":
                recs.append("POTASSIUM is LOW — Apply 50 kg/ha MOP (Muriate of Potash) at sowing")
            elif ks == "Medium":
                recs.append("POTASSIUM is MEDIUM — Apply 25 kg/ha MOP before sowing")
            else:
                recs.append("POTASSIUM is HIGH — No potassium application needed")

            if phs == "Acidic":
                recs.append("SOIL IS ACIDIC — Apply 2-3 tonnes/ha of Lime to raise pH to optimal range")
            elif phs == "Alkaline":
                recs.append("SOIL IS ALKALINE — Apply Gypsum or organic matter to lower pH")
            else:
                recs.append("SOIL pH IS OPTIMAL — Maintain current pH with balanced fertilization")

            if ocs == "Low":
                recs.append("ORGANIC CARBON IS LOW — Apply 5 tonnes/ha FYM (Farm Yard Manure) or compost")

            rec_data = [[f"{i+1}. {r}"] for i, r in enumerate(recs)]
            rec_table = Table(rec_data, colWidths=[18*cm])
            rec_table.setStyle(TableStyle([
                ("BACKGROUND",  (0,0), (-1,-1), colors.HexColor("#eafaf1")),
                ("FONTSIZE",    (0,0), (-1,-1), 9),
                ("FONTNAME",    (0,0), (-1,-1), "Helvetica"),
                ("GRID",        (0,0), (-1,-1), 0.3, colors.HexColor("#a9dfbf")),
                ("PADDING",     (0,0), (-1,-1), 7),
            ]))
            story.append(rec_table)
            story.append(Spacer(1, 12))

            # ── Government Schemes ──
            story.append(HRFlowable(width="100%", thickness=1, color=GREEN, spaceAfter=6))
            story.append(Paragraph("Applicable Government Schemes", head_style))
            schemes = [
                ["Scheme Name", "Benefit", "Where to Apply"],
                ["PM-KISAN",           "₹6,000/year direct benefit",    "Local Gram Panchayat / pmkisan.gov.in"],
                ["Soil Health Card",   "Free soil testing & advisory",  "Nearest Krishi Vigyan Kendra (KVK)"],
                ["Kisan Credit Card",  "Low-interest crop loan",        "Any nationalized bank"],
                ["PM Fasal Bima",      "Crop loss insurance",           "Bank / Insurance company"],
            ]
            sch_table = Table(schemes, colWidths=[5*cm, 6*cm, 7*cm])
            sch_table.setStyle(TableStyle([
                ("BACKGROUND",  (0,0), (-1,0), DGREEN),
                ("TEXTCOLOR",   (0,0), (-1,0), colors.white),
                ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
                ("FONTSIZE",    (0,0), (-1,-1), 9),
                ("GRID",        (0,0), (-1,-1), 0.5, colors.HexColor("#bdc3c7")),
                ("ROWBACKGROUND",(1,0),(-1,-1), [colors.white, LGRAY]),
                ("PADDING",     (0,0), (-1,-1), 6),
            ]))
            story.append(sch_table)
            story.append(Spacer(1, 16))

            # ── Footer ──
            story.append(HRFlowable(width="100%", thickness=1.5, color=GREEN, spaceAfter=6))
            story.append(Paragraph("This report is generated by Agriculture Crop Assistant System for informational purposes.", body_style))
            story.append(Paragraph("For official soil testing, please contact your nearest Krishi Vigyan Kendra (KVK).", body_style))

            # ── Build PDF ──
            doc.build(story)
            buffer.seek(0)

            st.success("✅ PDF Report Card Generated Successfully!")
            st.download_button(
                label="📥 Download Soil Report Card (PDF)",
                data=buffer,
                file_name=f"Soil_Report_{farmer_name.replace(' ','_')}_{datetime.today().strftime('%d%m%Y')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

            st.info(
                "How to use this report: "
                "Show it to your bank for Kisan Credit Card loan. "
                "Submit to government office for PM-KISAN verification. "
                "Use recommendations to plan this season's fertilizers."
            )

# python -m streamlit run crop.py

