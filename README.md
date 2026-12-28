# Vision Classifier Pro
Image classification (Custom CNN + Transfer Learning) with Grad-CAM explainability and a Streamlit web app.

## Setup
1. Install Python 3.11 (3.9-3.12 work with TensorFlow)
2. `python -m venv venv`
3. Activate: Windows `venv\Scripts\activate` | Mac/Linux `source venv/bin/activate`
4. `pip install -r requirements.txt`
5. `python train.py`        (one time, trains + saves model)
6. `streamlit run app.py`   (opens http://localhost:8501)
