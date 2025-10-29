import streamlit as st
from PIL import Image
import base64
from Models import classifier  # Reuse your existing classifier function


# # Predefined Data Dictionary
data = {
    'Brain Tumor': {
        "class_names": ['Normal', 'Brain Tumor'],
        "weights_name": "brain_tumor.pt",
    },
    'Pneumonia': {
        "class_names": [ 'Normal', 'Pneumonia'],
        "weights_name": "chest.pt",
    },
    'Face Emotions': {
        "class_names": ['Anger', 'Fear', 'Happiness', 'Neutrality', 'Sadness'],
        "weights_name": "face_emotions.pt",
    },
    'Flowers': {
        "class_names": ["Daisy", "Dandelion"],
        "weights_name": "flowers.pt",
    },
    'Nature': {
        "class_names": ['Buildings', 'Forest', 'Glacier', 'Mountain', 'Sea', 'Street'],
        "weights_name": "nature.pt",
    },
    'Rock Paper Scissor': {
        "class_names": ['Paper', 'Rock', 'Scissors'],
        "weights_name": "rock_paper_scissor.pt",
    }
}

# --- Page Configuration ---
st.set_page_config(page_title="Image Classification", layout="wide")

def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode()
    return encoded

bg_image_path = "img.jpg"  # Adjust path as needed
bg_image_encoded = get_base64_image(bg_image_path)

st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{bg_image_encoded}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }}
    </style>
    """,
    unsafe_allow_html=True
)


st.markdown("""
    <style>
    .title {
        text-align: center;
        font-size: 50px;
        color: #f0f0f0;
        font-weight: bold;
        margin-top: -60px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Title ---
st.markdown('<div class="title">Image Classification using multiple YOLO model</div>', unsafe_allow_html=True)

# --- Model Selection ---
model_name = st.selectbox("🔍 Choose a Model", list(data.keys()))
model_data = data[model_name]

# --- Upload Image ---
uploaded_file = st.file_uploader("📤 Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    prediction = None

    col1, col2, col3 = st.columns([1.2, 1, 1.2], gap="large")

    with col1:
        st.image(img, use_container_width=True, caption="📥 Uploaded Image")

    with col2:
        st.markdown("""<br><br>""", unsafe_allow_html=True)
        st.markdown("""
            <style>
            /* Style the button */
            div.stButton > button {
                margin-left: 30%;
            }

            /* Style the spinner */
            div.stSpinner {
                margin-left: 30%;
            }
            </style>
        """, unsafe_allow_html=True)

        if st.button("🚀 Run Classification"):
            with st.spinner("Classifying..."):
                label, score = classifier(img, model_data["weights_name"], model_data["class_names"])
                prediction = (label, score)

    with col3:
        if prediction:
            label, score = prediction
            st.markdown(f"""
                <br><br>
                <h3>📷 Prediction: <code>{label}</code></h3>
                <h4>🔢 Confidence: <code>{score:.2f}</code></h4>
                <h5>🧠 Model Used: <code>{model_data['weights_name']}</code></h5>
            """, unsafe_allow_html=True)
