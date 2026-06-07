import sys
import requests
from pathlib import Path
from PIL import Image

import streamlit as st

# ─────────────────────────────────────
# PATH FIX
# ─────────────────────────────────────
sys.path.append(str(Path(__file__).parent.parent))

from config import APP_CONFIG, SUPPORTED_CROPS

API_URL = APP_CONFIG["api_base_url"]

# ─────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────
st.set_page_config(
    page_title="CropGuard AI",
    page_icon="🌿",
    layout="wide"
)

# ─────────────────────────────────────
# LANGUAGE MAPPING (NO EMOJIS IN KEYS)
# ─────────────────────────────────────
LANGUAGE_OPTIONS = {
    "English": "en",
    "Urdu": "ur",
    "Hindi": "hi",
    "Arabic": "ar",
    "Spanish": "es",
    "French": "fr",
    "Chinese": "zh-cn",
    "Swahili": "sw",
}

# Display names with flags for dropdown
LANGUAGE_DISPLAY = {
    "🇺🇸 English": "en",
    "🇵🇰 Urdu": "ur",
    "🇮🇳 Hindi": "hi",
    "🇸🇦 Arabic": "ar",
    "🇪🇸 Spanish": "es",
    "🇫🇷 French": "fr",
    "🇨🇳 Chinese": "zh-cn",
    "🇰🇪 Swahili": "sw",
}

# ─────────────────────────────────────
# MODERN UI STYLE (ADVANCED)
# ─────────────────────────────────────
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: radial-gradient(circle at top, #0f172a, #052e16);
    color: white;
}

/* HEADER */
.header {
    text-align: center;
    padding: 25px;
    border-radius: 20px;
    background: rgba(255,255,255,0.05);
    box-shadow: 0 0 25px rgba(34,197,94,0.2);
    margin-bottom: 20px;
}

.title {
    font-size: 42px;
    font-weight: 800;
    color: #22c55e;
}

.subtitle {
    font-size: 16px;
    color: #cbd5e1;
}

/* CARDS */
.card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 18px;
    border: 1px solid rgba(34,197,94,0.2);
    backdrop-filter: blur(10px);
}

/* BUTTON */
.stButton > button {
    background: linear-gradient(90deg,#22c55e,#16a34a);
    color: white;
    border-radius: 12px;
    padding: 10px 20px;
    font-weight: 700;
    border: none;
    width: 100%;
    transition: transform 0.2s ease;
}

.stButton > button:hover {
    transform: scale(1.02);
}

/* RESULT TEXT */
.big {
    font-size: 22px;
    font-weight: 700;
    color: #34d399;
}

.small {
    color: #94a3b8;
}

hr {
    border: 1px solid rgba(255,255,255,0.1);
}

/* Progress bar */
.stProgress > div > div {
    background: linear-gradient(90deg, #22c55e, #16a34a);
}

/* Select box (language dropdown) */
.stSelectbox label {
    color: white !important;
    font-weight: 600 !important;
}

.stSelectbox div div {
    background-color: rgba(255,255,255,0.1) !important;
    color: white !important;
    border-radius: 10px !important;
}

/* Success alert */
.stAlert {
    background-color: rgba(34,197,94,0.1);
    border-color: #22c55e;
}

/* Sidebar */
.css-1d391kg {
    background: rgba(0,0,0,0.3);
    backdrop-filter: blur(10px);
}

/* Expander */
.streamlit-expanderHeader {
    background-color: rgba(255,255,255,0.05);
    border-radius: 10px;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────
# HEADER
# ─────────────────────────────────────
st.markdown("""
<div class="header">
    <div class="title">🌿 CropGuard AI</div>
    <div class="subtitle">AI Crop Disease Detection & Treatment Advisor</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────
# LANGUAGE SELECTOR ROW
# ─────────────────────────────────────
col_lang1, col_lang2, col_lang3 = st.columns([1, 2, 1])
with col_lang2:
    selected_language_display = st.selectbox(
        "🌐 Select Language / زبان منتخب کریں / भाषा चुनें",
        options=list(LANGUAGE_DISPLAY.keys()),
        index=0,
        help="Choose your preferred language for diagnosis and treatment recommendations"
    )
    selected_language_code = LANGUAGE_DISPLAY[selected_language_display]
    
    # Show selected language badge
    st.caption(f"✅ Active language: {selected_language_display}")

st.markdown("---")

# ─────────────────────────────────────
# API CHECK
# ─────────────────────────────────────
def check_api():
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.json() if response.status_code == 200 else None
    except:
        return None


# ─────────────────────────────────────
# LAYOUT
# ─────────────────────────────────────
left, right = st.columns([1, 1.2])

# ================= LEFT =================
with left:
    st.markdown("### 📤 Upload Crop Image")
    st.caption("Upload a clear photo of the affected leaf")

    file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png", "webp"],
        help="JPG, PNG, or WebP format, max 10MB"
    )

    if file is not None:
        img = Image.open(file)
        st.image(img, use_container_width=True, caption="📷 Uploaded Image")

        if st.button("🔍 Analyze Disease", type="primary"):
            with st.spinner("🧠 AI is analyzing the image... Please wait."):
                try:
                    # Reset file pointer
                    file.seek(0)
                    
                    # Send request with selected language
                    response = requests.post(
                        f"{API_URL}/predict?language={selected_language_code}",
                        files={"file": ("image.jpg", file, "image/jpeg")},
                        timeout=60
                    )

                    if response.status_code == 200:
                        st.session_state["result"] = response.json()
                        st.session_state["selected_language"] = selected_language_display
                        st.success(f"✅ Analysis complete! (Language: {selected_language_display})")
                    else:
                        st.error(f"❌ Error: {response.text}")

                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to API. Please start the backend:")
                    st.code("uvicorn api.main:app --reload --port 8000", language="bash")
                except requests.exceptions.Timeout:
                    st.error("❌ Request timed out. Please try again.")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

# ================= RIGHT =================
with right:
    st.markdown("### 📊 Analysis Result")

    if "result" in st.session_state and st.session_state["result"] is not None:
        r = st.session_state["result"]

        # Display severity color
        severity_color = r.get("severity_color", "#22c55e")
        
        # Show which language was used
        if "selected_language" in st.session_state:
            st.caption(f"🌐 Displaying in: {st.session_state['selected_language']}")
        
        st.markdown(f"""
        <div class="card">
            <div class="big">🌾 {r['display_name']}</div>
            <hr>
            <p><b>Crop:</b> {r['crop']}</p>
            <p><b>Confidence:</b> {r['confidence_pct']}</p>
            <p><b>Severity:</b> <span style="color:{severity_color}; font-weight:bold;">{r['severity']}</span></p>
        </div>
        """, unsafe_allow_html=True)

        # Confidence progress bar
        confidence_value = float(r["confidence"]) if isinstance(r["confidence"], (int, float)) else 0.0
        st.progress(confidence_value, text=f"Confidence: {r['confidence_pct']}")

        if not r["is_healthy"]:
            st.markdown("---")
            st.markdown("### 💊 Treatment Recommendations")

            # Symptoms
            if r.get("symptoms") and len(r["symptoms"]) > 0 and r["symptoms"][0] != "":
                with st.expander("🔍 Symptoms Detected", expanded=True):
                    for symptom in r["symptoms"]:
                        if symptom and symptom.strip():
                            st.markdown(f"• {symptom}")

            # Causes
            if r.get("causes") and len(r["causes"]) > 0 and r["causes"][0] != "":
                with st.expander("⚠️ Causes", expanded=False):
                    for cause in r["causes"]:
                        if cause and cause.strip():
                            st.markdown(f"• {cause}")

            # Organic Treatment
            if r.get("organic_treatment") and len(r["organic_treatment"]) > 0:
                with st.expander("🌿 Organic Treatment", expanded=True):
                    for t in r["organic_treatment"]:
                        if t and t.strip():
                            st.markdown(f"✅ {t}")

            # Chemical Treatment
            if r.get("chemical_treatment") and len(r["chemical_treatment"]) > 0:
                with st.expander("⚗️ Chemical Treatment", expanded=False):
                    for t in r["chemical_treatment"]:
                        if t and t.strip():
                            st.markdown(f"🧪 {t}")

            # Prevention
            if r.get("prevention") and len(r["prevention"]) > 0:
                with st.expander("🛡️ Prevention Tips", expanded=True):
                    for p in r["prevention"]:
                        if p and p.strip():
                            st.markdown(f"🛑 {p}")

            # Yield Loss
            if r.get("estimated_yield_loss") and r["estimated_yield_loss"]:
                st.warning(f"⚠️ **Estimated Yield Loss:** {r['estimated_yield_loss']}")

        else:
            st.success("🌱 **Great news! Your plant appears healthy.**")
            st.balloons()
            
            # Show prevention tips for healthy plants
            if r.get("prevention") and len(r["prevention"]) > 0:
                st.markdown("### 🛡️ Keep it healthy:")
                for p in r["prevention"]:
                    if p and p.strip():
                        st.markdown(f"✅ {p}")

        # Top predictions (other possibilities)
        if r.get("top_predictions") and len(r["top_predictions"]) > 1:
            with st.expander("📊 Other possibilities"):
                for pred in r["top_predictions"][1:]:
                    class_name = pred['class_name'].replace('_', ' ').replace('___', ' - ')
                    st.markdown(f"• {class_name}: {pred['confidence_pct']}")

    else:
        st.info("📸 **Ready for analysis**\n\n1. Select your language from the dropdown above\n2. Upload a crop leaf image\n3. Click 'Analyze Disease'")

# ─────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌱 About CropGuard AI")
    st.markdown("""
    CropGuard AI uses deep learning (EfficientNet-B3) to detect crop diseases from leaf images.
    
    **Features:**
    - 🔬 15+ crop diseases detected
    - 💊 Organic & chemical treatments
    - 🛡️ Prevention strategies
    - 📊 Severity assessment
    - 🌍 8+ languages supported
    """)
    
    st.markdown("---")
    st.markdown("## 🌾 Supported Crops")
    
    # Display crops in columns
    cols = st.columns(2)
    for idx, crop in enumerate(SUPPORTED_CROPS):
        cols[idx % 2].markdown(f"🌿 {crop}")
    
    st.markdown("---")
    st.markdown("## 🌍 Supported Languages")
    
    for lang, code in LANGUAGE_OPTIONS.items():
        st.markdown(f"{lang} → `{code}`")
    
    st.markdown("---")
    st.markdown("## ⚙️ API Status")
    
    status = check_api()
    
    if status:
        st.success("✅ API Running")
        st.info(f"Model loaded: {status.get('model_loaded', 'N/A')}")
        st.info(f"Device: {status.get('device', 'N/A')}")
    else:
        st.error("❌ API Not Running")
        st.code("uvicorn api.main:app --reload --port 8000", language="bash")
    
    st.markdown("---")
    st.markdown("### 📞 Need Help?")
    st.markdown("Contact your local agricultural extension office for personalized advice.")