import json
from pathlib import Path
from google import genai
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt


# -----------------------------
# Configuration
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "resnet50_weights.pth"
CLASS_PATH = BASE_DIR / "class_names.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Plant Disease Detection")
st.write(
    "Upload a clear close-up photo of a plant leaf to predict its disease "
    "and visualize model focus with Grad-CAM."
)


def format_class_name(raw_name: str) -> str:
    """Convert 'Apple___Apple_scab' into 'Apple — Apple Scab'."""
    parts = raw_name.split("___")
    if len(parts) == 2:
        plant = parts[0].replace("_", " ").strip()
        condition = parts[1].replace("_", " ").strip().title()
        return f"{plant} — {condition}"
    return raw_name.replace("_", " ").strip()


# -----------------------------
# Load class names & model
# -----------------------------
@st.cache_data
def load_class_names():
    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = models.resnet50(weights=None)
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(p=0.5),
        torch.nn.Linear(model.fc.in_features, 38)
    )

    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()
    return model


# -----------------------------
# Image preprocessing & Grad-CAM
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def create_gradcam(model, input_tensor, class_index):
    activations = []
    gradients = []
    target_layer = model.layer4[-1]

    def forward_hook(module, inputs, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        score = logits[0, class_index]
        score.backward()

        activation = activations[0].detach()
        gradient = gradients[0].detach()

        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1)
        cam = F.relu(cam)[0].cpu().numpy()
        cam -= cam.min()

        if cam.max() > 0:
            cam /= cam.max()

        return cam

    finally:
        forward_handle.remove()
        backward_handle.remove()


# -----------------------------
# Startup validation
# -----------------------------
if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.error(
        "Model files not found. Ensure resnet50_weights.pth "
        "and class_names.json are beside app.py."
    )
    st.stop()

try:
    class_names = load_class_names()
    model = load_model()

    if len(class_names) != 38:
        st.error(f"Expected 38 classes, found {len(class_names)}.")
        st.stop()

except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()


# -----------------------------
# Upload & Predict
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload a leaf image (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    # Reset old explanation if a new file is uploaded
    if st.session_state.get("uploaded_name") != uploaded_file.name:
        st.session_state["uploaded_name"] = uploaded_file.name
        st.session_state.pop("prediction", None)
        st.session_state.pop("explanation", None)

    if st.button("Predict Disease", type="primary"):
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)

        try:
            with st.spinner("Analyzing leaf image..."):
                input_tensor.requires_grad_(True)
                logits = model(input_tensor)
                probabilities = torch.softmax(logits, dim=1)
                confidence, predicted_index = probabilities.max(dim=1)

                predicted_index = predicted_index.item()
                confidence = confidence.item()
                heatmap = create_gradcam(model, input_tensor, predicted_index)

                st.session_state["prediction"] = format_class_name(
                    class_names[predicted_index]
                )
                st.session_state["confidence"] = confidence
                st.session_state["heatmap"] = heatmap
                st.session_state["image"] = image
                st.session_state.pop("explanation", None)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    # Show uploaded image before prediction runs
    if "prediction" not in st.session_state:
        st.image(image, caption="Uploaded Leaf Image", width=350)


# -----------------------------
# Results & Side-by-Side Visuals
# -----------------------------
if "prediction" in st.session_state:
    st.divider()
    st.subheader("Prediction Result")

    res_col1, res_col2 = st.columns([2, 1])
    with res_col1:
        st.metric("Predicted Class", st.session_state["prediction"])
    with res_col2:
        st.metric(
            "Model Confidence",
            f"{st.session_state['confidence'] * 100:.2f}%"
        )

    if st.session_state["confidence"] < 0.65:
        st.warning(
            "Low confidence score. For better accuracy, upload a well-lit, "
            "close-up photo of a single leaf against a plain background."
        )

    img_col1, img_col2 = st.columns(2)

    with img_col1:
        st.image(
            st.session_state["image"],
            caption="Uploaded Leaf Image",
            use_container_width=True
        )

    with img_col2:
        original = np.array(st.session_state["image"])
        heatmap = st.session_state["heatmap"]

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(original)
        ax.imshow(
            heatmap,
            cmap="jet",
            alpha=0.4,
            extent=[0, original.shape[1], original.shape[0], 0],
            interpolation="bilinear"
        )
        ax.axis("off")
        fig.tight_layout(pad=0)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Grad-CAM Visualization (Red/Yellow = High Model Focus)")

    # -----------------------------
    # Gemini AI Explanation
    # -----------------------------
    st.divider()
    st.subheader("🌱 AI Disease Explanation & Care Guide")

    if st.button("Generate Disease Explanation"):
        if "GEMINI_API_KEY" not in st.secrets:
            st.error(
                "Missing GEMINI_API_KEY in Streamlit Secrets. "
                "Add it in Streamlit Cloud → App Settings → Secrets."
            )
        else:
            try:
                client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
                disease_name = st.session_state["prediction"]
                confidence = st.session_state["confidence"]

                prompt = f"""
                You are an agricultural plant disease assistant.

                A ResNet-50 model predicted: {disease_name}
                Model confidence: {confidence * 100:.2f}%

                Explain this prediction in clear, simple English using bullet points:
                1. **What the disease is**
                2. **Common symptoms**
                3. **Possible causes**
                4. **General management and prevention steps**

                End with a short note reminding the user that this is an AI prediction
                and should be confirmed by an agricultural expert.
                """

                with st.spinner("Generating explanation..."):
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt
                    )
                    st.session_state["explanation"] = response.text

            except Exception as e:
                st.error(
                    "Could not generate the explanation. "
                    "Verify your GEMINI_API_KEY in Streamlit Secrets."
                )
                st.caption(str(e))

    if "explanation" in st.session_state:
        st.markdown(st.session_state["explanation"])
