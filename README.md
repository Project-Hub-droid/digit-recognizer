# ✍️ Handwritten Digit Recognizer (Real-Time)

A Deep Learning model that recognizes handwritten digits (0-9) in **real-time** using a live drawing canvas powered by Convolutional Neural Networks (CNN).

## 🎯 Accuracy: 98.75%

## 🖊️ How It Looks
- Draw any digit (0-9) with your mouse
- Model predicts instantly as you draw
- Shows confidence percentage
- Displays probability bars for all 10 digits
- Clear button to reset and try again

## 🛠️ Built With
- Python
- TensorFlow & Keras (CNN model)
- Tkinter (real-time drawing canvas)
- Pillow (image processing)
- Matplotlib & NumPy

## 📊 Dataset
MNIST Dataset — 70,000 handwritten digit images (60,000 train + 10,000 test)

## 🔍 How It Works
1. Load and normalize MNIST dataset (70,000 images)
2. Build CNN with Conv2D, MaxPooling and Dropout layers
3. Train for 5 epochs using Adam optimizer (98.75% accuracy)
4. Launch interactive drawing canvas using Tkinter
5. Draw a digit → preprocessed to 28x28 → model predicts in real-time
6. Confidence bars update live for all 10 digit classes

## 🚀 How To Run
pip install tensorflow-macos tensorflow-metal pillow matplotlib
python digit_recognizer.py

## 📈 Results
| Metric | Score |
|--------|-------|
| Test Accuracy | 98.75% |
| Epochs | 5 |
| Training Samples | 60,000 |
| Test Samples | 10,000 |
| Prediction Speed | Real-time |

## 👤 Author
**Ashutosh Jaiswal**
B.Tech CSE (AI/ML) | Prayagraj, India
GitHub: github.com/Project-Hub-droid
