# Vision Classifier Pro
### Image Classification with Explainable AI (Grad-CAM)

🚀 **Live Demo:** [Click here to try Vision Classifier Pro](https://vision-classifier-pro.streamlit.app)
Vision Classifier Pro is a Streamlit-based image classification application that combines a custom Convolutional Neural Network (CNN), MobileNetV2 transfer learning, and Grad-CAM visual explanations.

The app accepts an uploaded image or a camera capture, predicts likely classes, displays the **top 5 predictions with confidence scores**, and uses Grad-CAM to highlight image regions that influenced the prediction.

## Features

- **Image input:** Upload an image or capture one using your camera.
- **Two classification models:**
  - Custom CNN trained on the CIFAR-10 dataset (10 classes).
  - MobileNetV2 pretrained on ImageNet (1,000 classes).
- **Top-5 predictions:** View the five most likely classes and their confidence scores.
- **Explainable AI:** Grad-CAM heatmap overlay highlights the image regions that contributed to the selected prediction.
- **Model information:** View available training/performance information in the app.

## How Grad-CAM helps

A prediction score tells us what the model predicted, but not which parts of the image influenced that prediction. Grad-CAM creates a heatmap from the model's feature activations and gradients. The heatmap is overlaid on the input image to provide a visual explanation of the regions that influenced the model's output.

**Note:** Grad-CAM is an explanatory visualization, not proof that the model used only those regions or that its prediction is correct.

## Project structure

```text
vision-classifier-pro/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── assets/
│   ├── confusion_matrix.png
│   ├── history.json
│   └── report.json
└── models/
    └── cifar_cnn.keras
```

## Tech stack

- Python
- TensorFlow / Keras
- Streamlit
- NumPy and Pandas
- Pillow
- Matplotlib
- Scikit-learn

## Installation and setup

**Requirements:** Python 3.9–3.12 (Python 3.11 is recommended for the listed TensorFlow setup).

1. Clone the repository:

   ```bash
   git clone https://github.com/deepkaur976/vision-classifier-pro.git
   cd vision-classifier-pro
   ```

2. Create and activate a virtual environment:

   **Windows**
   ```bash
   python -m venv venv
   venv\\Scripts\\activate
   ```

   ** macOS / Linux**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Run the application

If the trained CNN model is already present at `models/cifar_cnn.keras`, start the app:

```bash
streamlit run app.py
```

Streamlit will provide a local URL (usually http://localhost:8501) to open the application in your browser.

## Train the custom CNN

To train the CIFAR-10 CNN and regenerate its saved model and performance files, run:

```bash
python train.py
```

Training downloads the CIFAR-10 dataset through TensorFlow and saves the model and performance outputs used by the project.

## Performance visual

The confusion matrix generated during training is available here:

![Confusion Matrix](assets/confusion_matrix.png)

## Important notes and limitations

- CIFAR-10 images are small (32 × 32 pixels) and represent 10 predefined classes. Results on detailed real-world photographs may therefore be limited for the custom CNN.
- MobileNetV2 uses ImageNet classes and is intended for a broader range of everyday objects.
- Predictions and confidence scores are model outputs and should not be treated as guarantees.
- The first run may take longer while dependencies are installed and any required pretrained weights are prepared.

## Author

**Deep Kaur**

B.Tech Computer Science and Engineering


## Application Output

![Vision Classifier Pro Output](assets/vision-classifier-output.png.webp)
