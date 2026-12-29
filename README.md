# Handwritten Digit Recognition (MNIST)

I built this project to explore handwritten digit recognition using the MNIST dataset. I trained and compared four machine learning and deep learning models: KNN, SVM, Logistic Regression and CNN. I also experimented with different model settings and compared their accuracy using confusion matrices.

## Results

| Model | Configuration | Test accuracy | Time (s) |
|---|---|---:|---:|
| CNN | 64 filters, Adam, 5 epochs | 99.16% | 33.4 |
| CNN | 32 filters, Adam, 5 epochs | 99.10% | 35.9 |
| SVM | RBF kernel, C = 2 | 97.08% | 58.6 |
| KNN | k = 3, uniform, Euclidean | 95.27% | 11.9 |
| KNN | k = 7, uniform, Euclidean | 95.18% | 7.7 |
| SVM | Linear kernel, C = 2 | 92.03% | 24.4 |
| Logistic Regression | C = 0.1, max_iter = 300 | 91.58% | 12.8 |
| Logistic Regression | C = 1.0, max_iter = 300 | 91.45% | 25.6 |

The best measured configuration in this run was the CNN with 64 filters in its first convolutional layer, achieving **99.16% test accuracy**.

## Dataset and preprocessing

The notebook loads MNIST through `tensorflow.keras.datasets`. MNIST contains 60,000 training images and 10,000 test images. Each image is a 28 × 28 grayscale image representing a digit from 0 to 9. Pixel values are normalized to [0, 1]. Classical models use flattened 784-element vectors, while the CNN uses image-shaped inputs.

## Models evaluated

- **KNN:** k = 3 and k = 7, uniform weights, Euclidean distance.
- **SVM:** linear and RBF kernels, C = 2.
- **Logistic Regression:** C = 1.0 and C = 0.1, max_iter = 300.
- **CNN:** 32 or 64 filters in the first convolutional layer; Adam optimizer; 5 epochs.

## Important experimental limitation

KNN, SVM, and Logistic Regression were trained on the first 15,000 training examples, while the CNN was trained on all 60,000 training examples. The reported comparison therefore reflects the notebook's actual run, but it is **not a perfectly controlled comparison** because the training-set sizes differ. Execution times also depend on the runtime hardware and environment.

## Run the notebook

1. Clone or download this repository.
2. Install the dependencies in `requirements.txt`.
3. Open `notebooks/handwritten_digit_recognition.ipynb` in Jupyter or Google Colab.
4. Run cells from top to bottom. The MNIST dataset is downloaded by Keras when needed.

```bash
git clone https://github.com/jayatkohli/handwritten-digit-recognition.git
cd handwritten-digit-recognition
pip install -r requirements.txt
```

## Repository structure

```text
handwritten-digit-recognition/
├── notebooks/
│   └── handwritten_digit_recognition.ipynb
├── results/
│   ├── accuracy_comparison.png
│   ├── model_results.csv
│   └── confusion_matrices/
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Technologies

Python, TensorFlow/Keras, scikit-learn, NumPy, pandas, Matplotlib, and Seaborn.
