import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# ✅ Step 1: Dataset path
dataset_path = "dataset"  # change if your folder name is different

if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"❌ Dataset folder not found: {dataset_path}")

# ✅ Step 2: Data Augmentation and Splitting
datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=20,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="training"
)

val_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)

# ✅ Step 3: Define model (MobileNetV2 feature extractor)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False  # freeze feature extractor

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(train_gen.num_classes, activation='softmax')
])

# ✅ Step 4: Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ✅ Step 5: Train model
print("\n🚀 Starting training...")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)

# ✅ Step 6: Save trained model
model.save("skin_disease_clean.keras")
print("\n✅ Model training completed and saved as 'skin_disease_clean.keras'")

# ✅ Step 7: Optional — Evaluate
val_loss, val_acc = model.evaluate(val_gen)
print(f"📊 Validation Accuracy: {val_acc * 100:.2f}%")
