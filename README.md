# Pistachio Classification with Artificial Neural Networks

A binary classification project comparing three ANN architectures on the Pistachio Dataset.

## Overview

This project classifies pistachio types (**Kirmizi_Pistachio** vs **Siit_Pistachio**) using three different Artificial Neural Network architectures built with TensorFlow/Keras.

## Dataset

- **Source:** [Pistachio Dataset](https://www.muratkoklu.com/datasets/)
- **Samples:** 2,148 pistachio images with 28 morphological features
- **Task:** Binary classification

## Models Compared

| Model | Architecture | Test Accuracy |
|-------|-------------|---------------|
| Shallow ANN | 1 hidden layer (64 neurons) | ~93.5% |
| Medium ANN | 3 hidden layers (128-64-32) | ~92.1% |
| Deep ANN | 5 hidden layers + Dropout | ~91.8% |

**Best Model:** Shallow ANN — simpler networks generalized better on this dataset.

## Results

![Training Results](training_results.png)

## Tech Stack

- Python 3.x
- TensorFlow / Keras
- Scikit-learn
- Pandas, NumPy
- Matplotlib

## How to Run

```bash
# Install dependencies
pip install tensorflow scikit-learn pandas numpy matplotlib openpyxl

# Place Pistachio_Dataset.xlsx in the project folder

# Run
python main.py
```

## Key Findings

- Shallow networks outperformed deeper ones — a classic example of overfitting in deep architectures on small datasets
- StandardScaler normalization significantly improved convergence
- Early stopping prevented overfitting effectively

## Author

Mustafa — Computer Engineering Student, Selçuk University
