import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import tkinter as tk
from tkinter import ttk

# Step 1: Load and prepare MNIST dataset
print("Loading dataset...")
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_train = X_train / 255.0
X_test = X_test / 255.0
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# Step 2: Build CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Step 3: Train the model
print("Training model... please wait")
model.fit(X_train, y_train, epochs=5, batch_size=64,
          validation_split=0.1, verbose=1)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n✅ Model ready! Test Accuracy: {test_acc * 100:.2f}%")
print("🖊️  Opening drawing canvas... Draw a digit!")

# Step 4: Real-time drawing canvas
class DigitCanvas:
    def __init__(self, root):
        self.root = root
        self.root.title("✍️ Handwritten Digit Recognizer — Draw a digit!")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(False, False)

        # Title
        title = tk.Label(root, text="✍️ Digit Recognizer",
                        font=("Helvetica", 20, "bold"),
                        bg="#1e1e2e", fg="#cdd6f4")
        title.pack(pady=10)

        subtitle = tk.Label(root, text="Draw a digit (0-9) in the box below",
                           font=("Helvetica", 12),
                           bg="#1e1e2e", fg="#a6adc8")
        subtitle.pack()

        # Canvas for drawing
        self.canvas_size = 280
        self.canvas = tk.Canvas(root, width=self.canvas_size,
                               height=self.canvas_size,
                               bg="black", cursor="crosshair",
                               highlightthickness=2,
                               highlightbackground="#89b4fa")
        self.canvas.pack(pady=15)

        # PIL image for processing
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.draw = ImageDraw.Draw(self.image)

        # Prediction label
        self.pred_label = tk.Label(root, text="Prediction: —",
                                  font=("Helvetica", 28, "bold"),
                                  bg="#1e1e2e", fg="#a6e3a1")
        self.pred_label.pack(pady=5)

        # Confidence label
        self.conf_label = tk.Label(root, text="Confidence: —",
                                  font=("Helvetica", 14),
                                  bg="#1e1e2e", fg="#89b4fa")
        self.conf_label.pack()

        # Confidence bars
        self.bar_frame = tk.Frame(root, bg="#1e1e2e")
        self.bar_frame.pack(pady=10)
        self.bars = []
        self.bar_labels = []
        for i in range(10):
            frame = tk.Frame(self.bar_frame, bg="#1e1e2e")
            frame.grid(row=0, column=i, padx=3)
            bar = tk.Canvas(frame, width=30, height=100,
                           bg="#313244", highlightthickness=0)
            bar.pack()
            lbl = tk.Label(frame, text=str(i),
                          font=("Helvetica", 10, "bold"),
                          bg="#1e1e2e", fg="#cdd6f4")
            lbl.pack()
            self.bars.append(bar)
            self.bar_labels.append(lbl)

        # Buttons
        btn_frame = tk.Frame(root, bg="#1e1e2e")
        btn_frame.pack(pady=15)

        predict_btn = tk.Button(btn_frame, text="🔍 Predict",
                               font=("Helvetica", 13, "bold"),
                               bg="#89b4fa", fg="#1e1e2e",
                               padx=20, pady=8,
                               relief="flat", cursor="hand2",
                               command=self.predict)
        predict_btn.grid(row=0, column=0, padx=10)

        clear_btn = tk.Button(btn_frame, text="🗑️ Clear",
                             font=("Helvetica", 13, "bold"),
                             bg="#f38ba8", fg="#1e1e2e",
                             padx=20, pady=8,
                             relief="flat", cursor="hand2",
                             command=self.clear)
        clear_btn.grid(row=0, column=1, padx=10)

        # Bind mouse events
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.last_x = None
        self.last_y = None

    def paint(self, event):
        brush = 18
        x, y = event.x, event.y
        if self.last_x and self.last_y:
            self.canvas.create_line(self.last_x, self.last_y, x, y,
                                   width=brush*2, fill="white",
                                   capstyle=tk.ROUND, smooth=True)
            self.draw.line([self.last_x, self.last_y, x, y],
                          fill=255, width=brush*2)
        self.last_x = x
        self.last_y = y

    def on_release(self, event):
        self.last_x = None
        self.last_y = None
        self.predict()

    def predict(self):
        # Resize to 28x28 and preprocess
        img = self.image.resize((28, 28), Image.LANCZOS)
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)

        # Predict
        predictions = model.predict(img_array, verbose=0)[0]
        digit = np.argmax(predictions)
        confidence = predictions[digit] * 100

        # Update labels
        self.pred_label.config(text=f"Prediction: {digit}")
        self.conf_label.config(text=f"Confidence: {confidence:.1f}%")

        # Update bars
        for i, bar in enumerate(self.bars):
            bar.delete("all")
            height = int(predictions[i] * 100)
            color = "#a6e3a1" if i == digit else "#89b4fa"
            bar.create_rectangle(0, 100-height, 30, 100,
                                fill=color, outline="")

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.pred_label.config(text="Prediction: —")
        self.conf_label.config(text="Confidence: —")
        for bar in self.bars:
            bar.delete("all")

# Step 5: Launch the app
root = tk.Tk()
app = DigitCanvas(root)
root.mainloop()