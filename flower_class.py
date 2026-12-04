import numpy as np
import tensorflow as tf

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

tf.keras.utils.set_random_seed(42)

iris = load_iris()

X = iris.data.astype(np.float32)
y = iris.target.astype(np.int32)

print("Input shape:", X.shape)
print("Target shape:", y.shape)
print("Species:", iris.target_names)
print("First example:", X[0])
print("First label:", y[0])

X_train_val, X_test, y_train_val, y_test = train_test_split(
X,
y,
test_size=0.20,
random_state=42,
stratify=y,
)

X_train, X_val, y_train, y_val = train_test_split(
X_train_val,
y_train_val,
test_size=0.20,
random_state=42,
stratify=y_train_val,
)

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)
model = tf.keras.Sequential([
tf.keras.layers.Input(shape=(4,)),

tf.keras.layers.Dense(16, activation="relu"),
tf.keras.layers.Dense(8, activation="relu"),

tf.keras.layers.Dense(3, activation="softmax"),
])

model.summary()

model.compile(
optimizer="adam",
loss="sparse_categorical_crossentropy",
metrics=["accuracy"],
)

history = model.fit(
X_train,
y_train,
validation_data=(X_val, y_val),
epochs=60,
batch_size=16,
verbose=0,
)

print("Training complete!")

test_loss, test_accuracy = model.evaluate(
X_test,
y_test,
verbose=0,
)

print(f"Test accuracy: {test_accuracy:.2%}")

new_flower = np.array(
[[5.1, 3.5, 1.4, 0.2]],
dtype=np.float32,
)

new_flower_scaled = scaler.transform(new_flower).astype(np.float32)

probabilities = model.predict(
new_flower_scaled,
verbose=0,
)[0]

predicted_class = int(np.argmax(probabilities))

print("Predicted species:", iris.target_names[predicted_class])

for name, probability in zip(iris.target_names, probabilities):
    print(f"{name}: {probability:.2%}")