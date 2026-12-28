"""
train.py - trains a custom CNN on CIFAR-10 and saves everything the app needs.
Run once:  python train.py
CIFAR-10 downloads automatically (about 170 MB). Takes ~10-25 min on a normal laptop CPU.
"""
import json, os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("models", exist_ok=True)
os.makedirs("assets", exist_ok=True)

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# 1. Data
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
y_train, y_test = y_train.flatten(), y_test.flatten()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
print("Train:", x_train.shape, "Test:", x_test.shape)

# 2. Model (VGG-style CNN with BatchNorm, Dropout and built-in data augmentation)
def build_model():
    inp = layers.Input((32, 32, 3))
    x = layers.RandomFlip("horizontal")(inp)
    x = layers.RandomTranslation(0.1, 0.1)(x)
    x = layers.RandomRotation(0.05)(x)
    blocks = [(32, 0.2), (64, 0.3), (128, 0.4)]
    for i, (f, drop) in enumerate(blocks):
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        name = "last_conv" if i == len(blocks) - 1 else None   # used for Grad-CAM
        x = layers.Conv2D(f, 3, padding="same", activation="relu", name=name)(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(drop)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(10, activation="softmax")(x)
    return models.Model(inp, out, name="cifar_cnn")

model = build_model()
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# 3. Train
cb = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy"),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, verbose=1),
]
hist = model.fit(x_train, y_train, validation_split=0.1,
                 epochs=30, batch_size=64, callbacks=cb)

# 4. Evaluate
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {acc*100:.2f}%")
y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)

# 5. Save model + artifacts for the app
model.save("models/cifar_cnn.keras")
with open("assets/history.json", "w") as f:
    json.dump({k: [float(v) for v in vals] for k, vals in hist.history.items()}, f)
report = classification_report(y_test, y_pred, target_names=CLASSES, output_dict=True)
report["test_accuracy"] = float(acc)
with open("assets/report.json", "w") as f:
    json.dump(report, f, indent=2)

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(CLASSES, rotation=45, ha="right"); ax.set_yticklabels(CLASSES)
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion Matrix - CIFAR-10")
fig.colorbar(im); fig.tight_layout()
fig.savefig("assets/confusion_matrix.png", dpi=150)
print("Saved model and assets. Now run:  streamlit run app.py")
