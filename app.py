
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from model import CNN

# Page configuration
st.set_page_config(
    page_title="NeuroVision AI",
    page_icon="🧠",
    layout="wide"
)

# Custom dashboard styling
st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #F8FAFC;
}

p, label {
    color: #CBD5E1;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 24px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("🧠 NeuroVision AI")
    st.caption("CNN IMAGE CLASSIFICATION")
    st.divider()

    st.subheader("Model Information")
    st.write("**Architecture:** CNN")
    st.write("**Framework:** PyTorch")
    st.write("**Dataset:** CIFAR-10")
    st.write("**Test Accuracy:** 73.67%")

    st.divider()
    st.caption("Built as a Deep Learning Project")

# Main dashboard
st.title("Image Classification Dashboard")
st.write("Upload an image and let your trained CNN model recognize it.")

st.divider()

# Image Upload Section
st.subheader("📤 Upload Your Image")
st.write("Choose an image to analyze using the CNN model.")

uploaded_file = st.file_uploader(
    "Upload JPG or PNG image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    with col2:
        st.markdown("### Image Details")
        st.write("**Status:** Image uploaded successfully")
        st.write(f"**Image Size:** {image.size[0]} × {image.size[1]} pixels")
        st.write("**Format:** RGB")

# CIFAR-10 Classes
classes = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# Load trained model
@st.cache_resource
def load_model():
    model = CNN()
    model.load_state_dict(
        torch.load("cnn_model.pth", map_location="cpu")
    )
    model.eval()
    return model

model = load_model()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

# Prediction
if uploaded_file is not None:

    st.divider()
    st.subheader("🔍 AI Prediction")

    if st.button("🚀 Analyze Image", use_container_width=True):

        input_image = transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(input_image)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        predicted_class = classes[predicted.item()]
        confidence_score = confidence.item() * 100

        st.success("Analysis completed!")

        st.markdown(f"### 🎯 Prediction: {predicted_class}")
        st.metric("Model Confidence", f"{confidence_score:.2f}%")

        st.markdown("### 📊 Class Probability Analysis")

        probability_data = {
            "Class": classes,
            "Probability (%)": (
                probabilities[0].numpy() * 100
            )
        }

        st.bar_chart(
            probability_data,
            x="Class",
            y="Probability (%)",
            horizontal=True
        )
