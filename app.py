
import os
import joblib
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import numpy as np

from PIL import Image
from torchvision import transforms

# ---------------- CONFIGURATION ----------------

PROJECT = os.path.dirname(os.path.abspath(__file__))

CLASSIFIER_PATH = os.path.join(
    PROJECT, "models/resnet18_catdog_candidate.pth"
)

DETECTOR_PATH = os.path.join(
    PROJECT, "models/final_adversarial_detector.joblib"
)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(
    page_title="Adversarial Image Detection",
    page_icon="🛡️",
    layout="centered"
)

# ---------------- DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: #0e1117;
    color: #f0f2f6;
}
.main-title {
    font-size: 36px;
    font-weight: 750;
    text-align: center;
    margin-bottom: 5px;
}
.subtitle {
    color: #a5adbb;
    text-align: center;
    margin-bottom: 30px;
}
.result {
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    margin-top: 20px;
}
.normal {
    background: #123526;
    border: 1px solid #25865b;
}
.adversarial {
    background: #421e25;
    border: 1px solid #c34d5c;
}
.small-note {
    color: #a5adbb;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- CLASSIFIER ----------------

class CIFARResNet18(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = models.resnet18(weights=None)
        self.network.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.network.maxpool = nn.Identity()
        self.network.fc = nn.Linear(512, 10)

    def forward_features(self, x):
        net = self.network

        x = net.conv1(x)
        x = net.bn1(x)
        x = net.relu(x)

        f1 = net.layer1(x)
        f2 = net.layer2(f1)
        f3 = net.layer3(f2)
        f4 = net.layer4(f3)

        pooled = net.avgpool(f4)
        pooled = torch.flatten(pooled, 1)
        logits = net.fc(pooled)

        return f1, f2, f3, f4, logits


@st.cache_resource
def load_models():
    classifier = CIFARResNet18()

    state = torch.load(
        CLASSIFIER_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    classifier.network.load_state_dict(state)
    classifier.to(DEVICE)
    classifier.eval()

    detector_bundle = joblib.load(DETECTOR_PATH)

    detector = detector_bundle["model"]
    threshold = float(detector_bundle["threshold"])

    if detector_bundle["feature_dimensions"] != 991:
        raise ValueError("Unexpected feature dimension in detector.")

    if detector.n_features_in_ != 991:
        raise ValueError("Detector does not accept 991 features.")

    return classifier, detector, threshold


# ---------------- IMAGE PREPROCESSING ----------------

# Original Phase 5 preprocessing: RGB values in [0, 1], no normalization

def prepare_image(image):
    image = image.convert("RGB")
    image = image.resize((32, 32), Image.Resampling.BILINEAR)

    raw_tensor = transforms.ToTensor()(image)

    return (
        raw_tensor.unsqueeze(0).to(DEVICE),
        raw_tensor.unsqueeze(0).to(DEVICE)
    )


# ---------------- FEATURE EXTRACTION ----------------

@torch.no_grad()
def extract_features(classifier, raw_tensor, normalized_tensor):

    f1, f2, f3, f4, logits = classifier.forward_features(
        normalized_tensor
    )

    # Multi-level pooled CNN features
    features = []

    for fmap in [f1, f2, f3, f4]:
        pooled = F.adaptive_avg_pool2d(fmap, 1)
        features.append(pooled.flatten(1))

    probabilities = torch.softmax(logits, dim=1)

    entropy = -torch.sum(
        probabilities * torch.log(probabilities + 1e-12),
        dim=1,
        keepdim=True
    )

    sorted_probs = torch.sort(
        probabilities, descending=True, dim=1
    ).values

    max_probability = sorted_probs[:, :1]
    margin = sorted_probs[:, :1] - sorted_probs[:, 1:2]

    # Image statistics from unnormalized RGB tensor
    channel_mean = raw_tensor.mean(dim=(2, 3))
    channel_std = raw_tensor.std(dim=(2, 3), unbiased=False)

    pixel_min = raw_tensor.amin(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
    pixel_max = raw_tensor.amax(dim=(1, 2, 3), keepdim=False).unsqueeze(1)

    features.extend([
        logits,
        probabilities,
        entropy,
        max_probability,
        margin,
        channel_mean,
        channel_std,
        pixel_min,
        pixel_max
    ])

    combined = torch.cat(features, dim=1)

    if combined.shape[1] != 991:
        raise ValueError(
            f"Feature mismatch: expected 991, got {combined.shape[1]}"
        )

    return combined.cpu().numpy(), probabilities


# ---------------- WEBSITE ----------------

st.markdown(
    '<div class="main-title">🛡️ Adversarial Image Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine learning based image security analysis</div>',
    unsafe_allow_html=True
)

st.info(
    "This prototype is designed for CIFAR-10-compatible images. "
    "Uploaded images are resized to 32 × 32 pixels."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "bmp"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded image",
        width="stretch"
    )

    if st.button("Analyze Image", type="primary", width="stretch"):

        try:
            with st.spinner("Analyzing image..."):

                classifier, detector, threshold = load_models()

                raw_tensor, normalized_tensor = prepare_image(image)

                feature_vector, probabilities = extract_features(
                    classifier,
                    raw_tensor,
                    normalized_tensor
                )

                decision_score = float(
                    detector.decision_function(feature_vector)[0]
                )

                prediction = int(decision_score >= threshold)

                class_index = int(probabilities.argmax(dim=1).item())
                class_name = CLASS_NAMES[class_index]
                class_confidence = float(
                    probabilities[0, class_index].item()
                ) * 100

            st.divider()
            st.subheader("Analysis Results")

            if prediction == 1:
                st.markdown("""
                <div class="result adversarial">
                    <h2>⚠️ Adversarial Image</h2>
                    <p>The detector flagged this image as potentially adversarial.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result normal">
                    <h2>✅ Normal Image</h2>
                    <p>The detector classified this image as clean.</p>
                </div>
                """, unsafe_allow_html=True)

            st.write("")
            col1, col2 = st.columns(2)

            with col1:
                st.metric("Predicted CIFAR-10 class", class_name)

            with col2:
                st.metric(
                    "Classifier confidence",
                    f"{class_confidence:.2f}%"
                )

            st.write("**Detector decision score**")
            st.write(f"{decision_score:.4f}")

            st.caption(
                f"Decision threshold: {threshold:.4f}. "
                "A score at or above the threshold is flagged as adversarial."
            )

            st.caption(
                "The decision score is the Logistic Regression margin, "
                "not a calibrated probability."
            )

        except Exception as error:
            st.error(f"Analysis failed: {error}")

st.divider()

st.markdown(
    '<p class="small-note">Research prototype | CIFAR-10 | '
    'ResNet-18 + Logistic Regression</p>',
    unsafe_allow_html=True
)
