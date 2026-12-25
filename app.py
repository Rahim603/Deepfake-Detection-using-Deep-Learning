from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms


# ==================================================
# 1. APPLICATION SETTINGS
# ==================================================

st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="🔍",
    layout="wide"
)

torch.set_num_threads(4)

DEVICE = torch.device("cpu")
BASE_DIR = Path(__file__).resolve().parent

REAL_FAKE_PATH = BASE_DIR / "deepfake_resnet18_clean_trained.pth"
GENDER_PATH = BASE_DIR / "gender_resnet50_trained.pth"
AGE_PATH = BASE_DIR / "Age_EfficientNetB0.pth"

REAL_FAKE_LABELS = {0: "FAKE", 1: "REAL"}
GENDER_LABELS = {0: "Male", 1: "Female"}

AGE_LABELS = {
    0: "18–25",
    1: "26–35",
    2: "36–50",
    3: "50+"
}


# ==================================================
# 2. CHECKPOINT HELPER
# ==================================================

def extract_state_dict(checkpoint):

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    for key in ["model_state_dict", "state_dict", "model"]:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]

    if all(torch.is_tensor(value) for value in checkpoint.values()):
        return checkpoint

    raise ValueError("Could not identify model weights.")


def load_checkpoint(path, model):

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    state_dict = extract_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    return model


# ==================================================
# 3. LOAD TRAINED MODELS
# ==================================================

@st.cache_resource
def load_models():

    paths = {
        "Real/Fake ResNet18": REAL_FAKE_PATH,
        "Gender ResNet50": GENDER_PATH,
        "Age EfficientNet-B0": AGE_PATH
    }

    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"{name} checkpoint not found: {path}"
            )

    # Clean Real / Fake ResNet18
    real_fake_model = models.resnet18(weights=None)
    real_fake_model.fc = nn.Linear(
        real_fake_model.fc.in_features, 2
    )
    real_fake_model = load_checkpoint(
        REAL_FAKE_PATH, real_fake_model
    )

    # Existing Gender ResNet50
    gender_model = models.resnet50(weights=None)
    gender_model.fc = nn.Linear(2048, 2)
    gender_model = load_checkpoint(
        GENDER_PATH, gender_model
    )

    # Existing Age EfficientNet-B0
    age_model = models.efficientnet_b0(weights=None)
    age_model.classifier[1] = nn.Linear(
        age_model.classifier[1].in_features, 4
    )
    age_model = load_checkpoint(
        AGE_PATH, age_model
    )

    return real_fake_model, gender_model, age_model


# ==================================================
# 4. IMAGE PREPROCESSING
# ==================================================

# Exact preprocessing used for clean ResNet18 training
real_fake_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Existing Gender preprocessing
gender_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Existing Age preprocessing
age_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# ==================================================
# 5. PREDICTION FUNCTIONS
# ==================================================

def predict(model, image, transform, label_map):

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

        predicted_index = int(
            torch.argmax(probabilities).item()
        )

        confidence = float(
            probabilities[predicted_index].item() * 100
        )

    return label_map[predicted_index], confidence


def predict_real_fake(model, image):

    tensor = real_fake_transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())

    return {
        "prediction": REAL_FAKE_LABELS[predicted_index],
        "confidence": float(probabilities[predicted_index] * 100),
        "fake_probability": float(probabilities[0] * 100),
        "real_probability": float(probabilities[1] * 100)
    }


# ==================================================
# 6. STREAMLIT INTERFACE
# ==================================================

st.title("🔍 Deepfake Detection System")

st.write(
    "An image-based deep learning application "
    "for Real/Fake, Gender and Age Category prediction."
)

st.divider()

st.subheader("Upload Image")

uploaded_image = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


# ==================================================
# 7. IMAGE ANALYSIS
# ==================================================

if uploaded_image is not None:

    try:

        image = Image.open(uploaded_image)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.subheader("Uploaded Image")
        st.image(image, caption="Input Image", width=320)

        st.divider()

        with st.spinner("Loading trained models..."):
            real_fake_model, gender_model, age_model = load_models()

        st.subheader("Model Verification")

        st.success("Clean ResNet18 checkpoint loaded successfully.")

        st.caption(f"Real/Fake model: {REAL_FAKE_PATH.name}")
        st.caption(f"Gender model: {GENDER_PATH.name}")
        st.caption(f"Age model: {AGE_PATH.name}")

        with st.spinner("Analysing image..."):

            rf = predict_real_fake(real_fake_model, image)

            gender_result, gender_conf = predict(
                gender_model,
                image,
                gender_transform,
                GENDER_LABELS
            )

            age_result, age_conf = predict(
                age_model,
                image,
                age_transform,
                AGE_LABELS
            )

        # Results
        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### Real / Fake")
            st.metric("Prediction", rf["prediction"])
            st.caption(f"Confidence: {rf['confidence']:.2f}%")

        with col2:
            st.markdown("### Gender")
            st.metric("Prediction", gender_result)
            st.caption(f"Confidence: {gender_conf:.2f}%")

        with col3:
            st.markdown("### Age Category")
            st.metric("Prediction", age_result)
            st.caption(f"Confidence: {age_conf:.2f}%")

        # Real/Fake probability details
        st.divider()
        st.subheader("Real / Fake Probability Details")

        st.write(
            f"FAKE probability: {rf['fake_probability']:.2f}%"
        )
        st.progress(rf["fake_probability"] / 100)

        st.write(
            f"REAL probability: {rf['real_probability']:.2f}%"
        )
        st.progress(rf["real_probability"] / 100)

        st.info(
            "Softmax confidence is not a guarantee of correctness. "
            "Predictions should be verified using labelled test data."
        )

        st.caption(
            "Gender and age predictions should be interpreted cautiously."
        )

    except (UnidentifiedImageError, OSError):
        st.error("Invalid or corrupted image.")

    except Exception as error:
        st.error(f"Analysis failed: {error}")

else:
    st.info("Upload an image to begin analysis.")