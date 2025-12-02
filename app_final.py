import streamlit as st
import pandas as pd
import joblib
import json
import os
import numpy as np

# 1. Page Configuration (Spotify Theme)
st.set_page_config(
    page_title="Churnify - Spotify Analytics",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS for Spotify Look & Feel
spotify_css = """
<style>
    /* Main Background */
    .stApp {
        background-color: #121212;
        color: #FFFFFF;
    }

    /* Inputs */
    .stSelectbox > div > div {
        background-color: #282828 !important;
        color: white !important;
        border: 1px solid #1DB954;
    }
    .stNumberInput > div > div > input {
        background-color: #282828;
        color: white;
    }

    /* Sliders - Spotify Green */
    .stSlider > div > div > div > div {
        background-color: #1DB954 !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: #1DB954;
        color: black;
        border-radius: 20px;
        font-weight: bold;
        border: none;
        padding: 10px 24px;
        width: 100%;
        transition: transform 0.2s;
    }
    .stButton > button:hover {
        transform: scale(1.05);
        background-color: #1ed760;
        color: black;
    }

    /* Headers */
    h1, h2, h3 {
        font-family: 'Circular', sans-serif; 
        font-weight: 700;
    }

    /* Custom Card */
    .user-card {
        background-color: #181818;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        margin-bottom: 20px;
    }
</style>
"""
st.markdown(spotify_css, unsafe_allow_html=True)


# 3. Load Assets
@st.cache_data
def load_assets():
    try:
        with open('feature_columns.json', 'r') as f:
            features = json.load(f)
    except FileNotFoundError:
        return None, {}

    models = {}
    model_files = {
        "Random Forest": "Random_Forest.pkl",
        "Logistic Regression": "Logistic_Regression.pkl",
        "Gradient Boosting": "Gradient_Boosting.pkl"
    }

    for name, filename in model_files.items():
        if os.path.exists(filename):
            models[name] = joblib.load(filename)

    return features, models


features_list, loaded_models = load_assets()

# 4. Sidebar (Settings)
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/2/26/Spotify_logo_with_text.svg", width=150)
    st.markdown("### Control Panel")

    if loaded_models:
        st.success(f"✅ {len(loaded_models)} Models Loaded")
    else:
        st.error("No models found. Please export them first.")
        st.stop()

    st.markdown("---")
    st.info("💡 **Did you know?** \nUsers who listen to more offline music are 20% less likely to churn.")

# 5. Main Layout
col1, col2 = st.columns([1, 1.5])

# --- LEFT COLUMN: USER INPUTS ---
with col1:
    st.title("🎧 User Profile")
    st.markdown("Adjust listening habits to predict retention.")

    with st.container():
        st.markdown('<div class="user-card">', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            age = st.slider("User Age", 10, 80, 24)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            country = st.selectbox("Country", ["US", "UK", "DE", "FR", "IN", "AU", "CA"])

        with c2:
            subscription = st.selectbox("Current Plan", ["Free", "Premium", "Family", "Student"])
            device = st.selectbox("Primary Device", ["Mobile", "Desktop", "Web"])
            offline_listening = st.toggle("Uses Offline Mode?", value=True)

        st.markdown('</div>', unsafe_allow_html=True)

    st.subheader("🎵 Listening Behavior")

    # Custom Metrics Styling
    with st.container():
        st.markdown('<div class="user-card">', unsafe_allow_html=True)

        listening_time = st.slider("Daily Listening (Minutes)", 0, 500, 120)
        songs_played = st.slider("Songs Played per Day", 0, 100, 30)

        c3, c4 = st.columns(2)
        with c3:
            ads_listened = st.number_input("Ads Listened (Weekly)", 0, 100, 0)
        with c4:
            skip_rate = st.slider("Skip Rate", 0.0, 1.0, 0.2, 0.01)

        st.markdown('</div>', unsafe_allow_html=True)

    predict_btn = st.button("Analyze User Churn Risk")

# --- RIGHT COLUMN: PREDICTION RESULTS (Multi-Model View) ---
with col2:
    st.markdown("<br><br>", unsafe_allow_html=True)  # Spacing

    if predict_btn:
        # Data Prep
        input_data = pd.DataFrame({
            'age': [age],
            'gender': [gender],
            'country': [country],
            'subscription_type': [subscription],
            'listening_time': [listening_time],
            'songs_played_per_day': [songs_played],
            'skip_rate': [skip_rate],
            'device_type': [device],
            'ads_listened_per_week': [ads_listened],
            'offline_listening': [1 if offline_listening else 0]
        })

        # Encoding
        input_encoded = pd.get_dummies(input_data, columns=['gender', 'country', 'subscription_type', 'device_type'],
                                       drop_first=True)
        input_encoded = input_encoded.reindex(columns=features_list, fill_value=0)

        st.subheader("🤖 Model Consensus")

        # Create a grid of columns for the models
        model_cols = st.columns(len(loaded_models))

        for idx, (model_name, model) in enumerate(loaded_models.items()):
            with model_cols[idx]:
                # Prediction
                prediction = model.predict(input_encoded)[0]
                probability = model.predict_proba(input_encoded)[0][1]

                # Logic
                if prediction == 1:
                    res_color = "#E91E63"
                    res_text = "Churn"
                    res_icon = "⚠️"
                else:
                    res_color = "#1DB954"
                    res_text = "Loyal"
                    res_icon = "✅"

                # Card UI
                st.markdown(f"""
                <div style="background-color: #181818; padding: 20px; border-radius: 10px; border-top: 5px solid {res_color}; text-align: center; margin-bottom: 10px;">
                    <h4 style="margin:0;">{model_name}</h4>
                    <h1 style="font-size: 40px; margin: 10px 0;">{res_icon}</h1>
                    <h3 style="color: {res_color}; margin:0;">{res_text}</h3>
                    <p style="color: #b3b3b3; font-size: 14px;">Risk: {probability * 100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)

        # Final Recommendation (Aggregated)
        st.markdown("### 💡 Strategy Recommendation")

        # Simple voting logic for recommendation
        votes = [model.predict(input_encoded)[0] for model in loaded_models.values()]
        churn_votes = sum(votes)

        if churn_votes > len(votes) / 2:
            st.warning(
                "⚠️ **High Risk User:** Most models predict this user will leave. \n\n**Action:** Offer a 'Come Back' discount of 3 months for $0.99 immediately.")
        else:
            st.success(
                "✅ **Safe User:** Most models predict this user is loyal. \n\n**Action:** No intervention needed. Consider adding to 'Super Fan' list.")

    else:
        # Default State
        st.markdown("""
        <div style="background-color: #181818; padding: 40px; border-radius: 15px; text-align: center; opacity: 0.5;">
            <h1 style="font-size: 60px; margin: 0;">🎹</h1>
            <h2>Ready to Predict</h2>
            <p>Click 'Analyze' to run all AI models simultaneously.</p>
        </div>
        """, unsafe_allow_html=True)