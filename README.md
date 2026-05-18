# ✍️ Handwritten Digit Recognizer

A Deep Learning model that recognizes handwritten digits (0-9) using Convolutional Neural Networks (CNN).

## 🎯 Accuracy: 98.75%

## 🛠️ Built With
- Python
- TensorFlow & Keras
- CNN (Convolutional Neural Network)
- Matplotlib

## 📊 Dataset
MNIST Dataset — 70,000 handwritten digit images (60,000 train + 10,000 test)

## 🔍 How It Works
1. Load and normalize MNIST dataset
2. Build CNN with Conv2D, MaxPooling, Dropout layers
3. Train for 5 epochs using Adam optimizer
4. Evaluate on 10,000 unseen test images
5. Visualize accuracy, loss and sample predictions

## 🚀 How To Run
pip install tensorflow-macos tensorflow-metal matplotlib
python digit_recognizer.py

## 📈 Results
| Metric | Score |
|--------|-------|
| Test Accuracy | 98.75% |
| Epochs | 5 |
| Training Samples | 60,000 |
| Test Samples | 10,000 |

## 👤 Author
**Ashutosh Jaiswal**
B.Tech CSE (AI/ML) | Prayagraj, India
