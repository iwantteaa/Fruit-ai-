import os, json, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

DATASET_DIR = "./dataset"
OUTPUT_DIR  = "./model_output"
IMG_SIZE    = (64, 64)      # small = fast
BATCH_SIZE  = 64            # bigger batch = faster
EPOCHS      = 10            # done in ~5 mins
LR          = 1e-3
SEED        = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("\n=== Loading data ===")
aug  = ImageDataGenerator(rescale=1/255, rotation_range=20, horizontal_flip=True,
                          zoom_range=0.2, validation_split=0.15)
raw  = ImageDataGenerator(rescale=1/255, validation_split=0.15)
taug = ImageDataGenerator(rescale=1/255)

train_gen = aug.flow_from_directory(f"{DATASET_DIR}/train", target_size=IMG_SIZE,
            batch_size=BATCH_SIZE, class_mode="categorical", subset="training", seed=SEED)
val_gen   = raw.flow_from_directory(f"{DATASET_DIR}/train", target_size=IMG_SIZE,
            batch_size=BATCH_SIZE, class_mode="categorical", subset="validation", seed=SEED)
test_gen  = taug.flow_from_directory(f"{DATASET_DIR}/test", target_size=IMG_SIZE,
            batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False)

class_indices = train_gen.class_indices
idx_to_class  = {v: k for k, v in class_indices.items()}
json.dump(class_indices, open(f"{OUTPUT_DIR}/class_indices.json","w"), indent=2)
print(f"Classes: {list(class_indices.keys())}  |  Train: {train_gen.samples}  Val: {val_gen.samples}  Test: {test_gen.samples}")

print("\n=== Building model ===")
def cblock(x, f):
    x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    return x

inp = tf.keras.Input(shape=(*IMG_SIZE, 3))
x = cblock(inp, 32)
x = cblock(x,   64)
x = cblock(x,  128)
x = cblock(x,  256)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)
out = layers.Dense(len(class_indices), activation="softmax")(x)

model = models.Model(inp, out)
model.compile(optimizer=optimizers.Adam(LR), loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

labels  = train_gen.classes
weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)

print("\n=== Training ===")
cbs = [
    callbacks.ModelCheckpoint(f"{OUTPUT_DIR}/best_model.h5", monitor="val_accuracy",
                              save_best_only=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.4, patience=3, verbose=1)
]
history = model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen,
                    class_weight=dict(enumerate(weights)), callbacks=cbs, verbose=1)
model.save(f"{OUTPUT_DIR}/final_model.h5")

print("\n=== Evaluating ===")
test_gen.reset()
probs  = model.predict(test_gen, verbose=1)
y_pred = np.argmax(probs, axis=1)
y_true = test_gen.classes
names  = [idx_to_class[i] for i in sorted(idx_to_class)]
acc    = accuracy_score(y_true, y_pred)
print(f"\nTest Accuracy: {acc*100:.2f}%")
print(classification_report(y_true, y_pred, target_names=names))

# Save metrics
report  = classification_report(y_true, y_pred, target_names=names, output_dict=True)
metrics = {"test_accuracy": round(float(acc),4),
           "per_class": {c: {"precision": round(report[c]["precision"],4),
                             "recall":    round(report[c]["recall"],4),
                             "f1":        round(report[c]["f1-score"],4)}
                         for c in names if c in report}}
json.dump(metrics, open(f"{OUTPUT_DIR}/metrics.json","w"), indent=2)

# Plot
cm = confusion_matrix(y_true, y_pred)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor("#0f1117")
for ax in axes: ax.set_facecolor("#161b22")

axes[0].plot(history.history["accuracy"],     color="#3fb950", lw=2, label="Train")
axes[0].plot(history.history["val_accuracy"], color="#58a6ff", lw=2, linestyle="--", label="Val")
axes[0].set_title("Accuracy", color="#e6edf3"); axes[0].tick_params(colors="#8b949e")
axes[0].legend(facecolor="#1c2128", labelcolor="#e6edf3")

axes[1].plot(history.history["loss"],     color="#f85149", lw=2, label="Train")
axes[1].plot(history.history["val_loss"], color="#ffa657", lw=2, linestyle="--", label="Val")
axes[1].set_title("Loss", color="#e6edf3"); axes[1].tick_params(colors="#8b949e")
axes[1].legend(facecolor="#1c2128", labelcolor="#e6edf3")

sns.heatmap(cm, annot=True, fmt="d", cmap="YlGn", xticklabels=names, yticklabels=names,
            ax=axes[2], linewidths=0.5)
axes[2].set_title("Confusion Matrix", color="#e6edf3")
axes[2].tick_params(colors="#8b949e")

plt.suptitle(f"FruitSense AI — Test Accuracy {acc*100:.1f}%", color="#e6edf3", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/training_report.png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()

print(f"""
╔══════════════════════════════════════════╗
║  DONE!  Accuracy: {acc*100:.2f}%               ║
║  model_output/best_model.h5  ← use this ║
║  model_output/class_indices.json         ║
║  model_output/training_report.png        ║
╚══════════════════════════════════════════╝""")
