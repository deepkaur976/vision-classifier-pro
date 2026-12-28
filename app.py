"""
Vision Classifier Pro - Streamlit frontend
Run:  streamlit run app.py
"""
import json, os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from matplotlib import cm as mpl_cm

st.set_page_config(page_title="Vision Classifier Pro", page_icon="🔍", layout="wide")

CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]
MODEL_PATH = "models/cifar_cnn.keras"

# ---------- model loading ----------
@st.cache_resource(show_spinner="Loading Custom CNN...")
def load_custom():
    return tf.keras.models.load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

@st.cache_resource(show_spinner="Loading MobileNetV2 (downloads ~14 MB the first time)...")
def load_mobilenet():
    return tf.keras.applications.MobileNetV2(weights="imagenet")

# ---------- helpers ----------
def preprocess(img: Image.Image, model_name: str):
    img = img.convert("RGB")
    if model_name.startswith("Custom"):
        small = img.resize((32, 32))
        return np.expand_dims(np.array(small, dtype="float32") / 255.0, 0)
    big = img.resize((224, 224))
    arr = np.expand_dims(np.array(big, dtype="float32"), 0)
    return tf.keras.applications.mobilenet_v2.preprocess_input(arr)

def predict_topk(model, x, model_name, k=5):
    probs = model.predict(x, verbose=0)[0]
    if model_name.startswith("Custom"):
        idx = np.argsort(probs)[::-1][:k]
        return [(CIFAR_CLASSES[i], float(probs[i])) for i in idx], int(idx[0])
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(probs[None], top=k)[0]
    return [(name.replace("_", " "), float(p)) for _, name, p in decoded], int(np.argmax(probs))

def gradcam(model, x, layer_name, class_idx):
    grad_model = tf.keras.Model(model.inputs,
                                [model.get_layer(layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x)
        loss = preds[:, class_idx]
    grads = tape.gradient(loss, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = tf.maximum(cam, 0)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()

def overlay(img: Image.Image, cam, alpha=0.45):
    img = img.convert("RGB").resize((256, 256))
    heat = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BICUBIC)
    heat = np.uint8(mpl_cm.jet(np.array(heat) / 255.0)[..., :3] * 255)
    blended = (1 - alpha) * np.array(img) + alpha * heat
    return Image.fromarray(np.uint8(blended))

# ---------- sidebar ----------
st.sidebar.title("🔍 Vision Classifier Pro")
model_name = st.sidebar.radio(
    "Choose model",
    ["Custom CNN (CIFAR-10, 10 classes)", "MobileNetV2 (ImageNet, 1000 classes)"],
)
show_cam = st.sidebar.checkbox("Show Grad-CAM explanation", value=True)
st.sidebar.markdown("---")
st.sidebar.caption("Custom CNN: trained from scratch by us.\n\n"
                   "MobileNetV2: pre-trained with transfer learning.")

st.title("Image Classification with Explainable AI")
tab1, tab2, tab3 = st.tabs(["🖼️ Classify", "📊 Model Performance", "ℹ️ About"])

# ---------- TAB 1: classify ----------
with tab1:
    src = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"]) \
        if src == "Upload" else st.camera_input("Take a photo")

    if file:
        img = Image.open(file)
        if model_name.startswith("Custom"):
            model = load_custom()
            if model is None:
                st.error("Custom model not found. Run `python train.py` first.")
                st.stop()
            last_layer = "last_conv"
            st.info("This model knows only: " + ", ".join(CIFAR_CLASSES))
        else:
            model = load_mobilenet()
            last_layer = "out_relu"

        x = preprocess(img, model_name)
        with st.spinner("Classifying..."):
            top, best_idx = predict_topk(model, x, model_name)

        c1, c2, c3 = st.columns([1, 1, 1.2])
        with c1:
            st.subheader("Input")
            st.image(img, use_container_width=True)
        with c2:
            st.subheader("Prediction")
            st.metric("Top class", top[0][0].title(), f"{top[0][1]*100:.1f}% confidence")
            if top[0][1] < 0.5:
                st.warning("Low confidence - the model is unsure about this image.")
            df = pd.DataFrame(top, columns=["Class", "Probability"]).set_index("Class")
            st.bar_chart(df)
        with c3:
            if show_cam:
                st.subheader("Grad-CAM: where the model looked")
                try:
                    cam = gradcam(model, x, last_layer, best_idx)
                    st.image(overlay(img, cam), use_container_width=True)
                    st.caption("Red/yellow areas influenced the decision the most.")
                except Exception as e:
                    st.warning(f"Grad-CAM unavailable: {e}")
    else:
        st.info("Upload an image or take a photo to begin.")

# ---------- TAB 2: metrics ----------
with tab2:
    st.subheader("Custom CNN - training results")
    if os.path.exists("assets/report.json"):
        rep = json.load(open("assets/report.json"))
        hist = json.load(open("assets/history.json"))
        st.metric("Test accuracy", f"{rep['test_accuracy']*100:.2f}%")
        a, b = st.columns(2)
        with a:
            st.markdown("**Accuracy per epoch**")
            st.line_chart(pd.DataFrame({"train": hist["accuracy"], "validation": hist["val_accuracy"]}))
        with b:
            st.markdown("**Loss per epoch**")
            st.line_chart(pd.DataFrame({"train": hist["loss"], "validation": hist["val_loss"]}))
        st.markdown("**Per-class precision / recall / F1**")
        rows = {k: v for k, v in rep.items() if k in CIFAR_CLASSES}
        st.dataframe(pd.DataFrame(rows).T[["precision", "recall", "f1-score"]].round(3),
                     use_container_width=True)
        if os.path.exists("assets/confusion_matrix.png"):
            st.image("assets/confusion_matrix.png", caption="Confusion matrix", width=650)
    else:
        st.warning("No results yet. Run `python train.py` first.")

# ---------- TAB 3: about ----------
with tab3:
    st.markdown("""
### Project summary
A complete image-classification system with two approaches:

1. **Custom CNN** trained from scratch on CIFAR-10 (60,000 images, 10 classes) using
   Conv layers, Batch Normalization, Dropout and data augmentation.
2. **Transfer learning** with MobileNetV2 pre-trained on ImageNet (1000 classes).

**Explainable AI:** Grad-CAM heatmaps show which image regions drove each prediction.

**Tech stack:** Python, TensorFlow/Keras, NumPy, Pandas, scikit-learn, Matplotlib, Streamlit.

**Limitations:** CIFAR-10 images are tiny (32x32), so the custom model is weaker on
high-resolution or out-of-class photos. MobileNetV2 handles real-world photos better.

**Future work:** fine-tuning on a custom dataset, model deployment on the cloud,
mobile app, more classes.
""")
