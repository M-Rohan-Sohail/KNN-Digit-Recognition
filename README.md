# KNN Digit Recognition

This project demonstrates a **K-Nearest Neighbors (KNN)** model trained on the **MNIST dataset** to recognize handwritten digits (0–9). The project is implemented in Python using **scikit-learn** and **OpenCV**.

## 📊 Model Performance

- **Training Accuracy:** 96.15%
- **Test Accuracy:** 94.3%
- **Confusion Matrix (Test):**

[[2023 1 6 2 0 7 16 2 1 0]
[ 0 2342 11 2 3 0 2 2 1 1]
[ 24 26 1991 31 7 7 17 15 10 5]
[ 4 5 27 2050 2 23 2 28 19 16]
[ 0 23 19 3 1800 2 6 11 3 69]
[ 11 3 2 54 12 1784 25 2 11 11]
[ 17 6 7 0 11 13 2031 0 3 0]
[ 3 34 10 5 29 1 0 2089 1 76]
[ 17 31 17 39 11 66 10 16 1767 18]
[ 10 7 13 21 42 4 0 62 5 1926]]


- **Classification Report:**

Precision, Recall, F1-Score ~ 0.91–0.97 for most digits
Overall Accuracy: 94%


## ⚙️ How It Works

1. **Load MNIST dataset** using `sklearn.datasets`.
2. **Train a KNN classifier** (`KNeighborsClassifier`) on 8×8 or 28×28 flattened images.
3. **Preprocess input images**:
   - Convert to grayscale
   - Threshold / invert
   - Crop largest contour (single digit)
   - Resize while maintaining aspect ratio
   - Center in a 28×28 box
   - Flatten and normalize
4. **Predict digit** using the trained KNN model.

## ❌ Limitations

- This model works **very well on MNIST-like handwritten digits**.
- **Real-world digits** (printed, bold, rotated, or different fonts) often produce incorrect predictions.
- **Reason:** KNN compares **pixel values directly**. Any deviation in font, stroke, size, or position drastically changes the distance metric, leading to misclassification.
- For real-world digit recognition, **Convolutional Neural Networks (CNNs)** are recommended.

## 📂 Usage

```python
from predict import predict_real_digit
predicted = predict_real_digit("path_to_image.jpg", knn_model)
print("Predicted Digit:", predicted)
