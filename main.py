# ============================================================
# Pistachio Dataset - ANN Classification
# Binary Classification: Kirmizi_Pistachio vs Siit_Pistachio
# Author: Mustafa
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. LOAD AND PREPARE DATA
# ============================================================

def load_data(filepath):
    """Load and preprocess the Pistachio dataset."""
    df = pd.read_excel(filepath)
    
    # Separate features and target
    X = df.drop(columns=['Class'])
    y = df['Class'].map({'Kirmizi_Pistachio': 0, 'Siit_Pistachio': 1})
    
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution:\n{df['Class'].value_counts()}")
    
    return X.values, y.values

def preprocess(X, y, test_size=0.2, random_state=42):
    """Split and scale the data."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test

# ============================================================
# 2. MODEL DEFINITIONS
# ============================================================

def build_shallow_ann(input_dim):
    """Shallow ANN - 1 hidden layer (best performer)."""
    model = Sequential([
        Dense(64, activation='relu', input_shape=(input_dim,)),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_medium_ann(input_dim):
    """Medium ANN - 3 hidden layers."""
    model = Sequential([
        Dense(128, activation='relu', input_shape=(input_dim,)),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_deep_ann(input_dim):
    """Deep ANN - 5 hidden layers with Dropout."""
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# ============================================================
# 3. TRAINING AND EVALUATION
# ============================================================

def train_and_evaluate(model, model_name, X_train, X_test, y_train, y_test, epochs=100):
    """Train model and return history and results."""
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0
    )
    
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    y_pred = (model.predict(X_test, verbose=0) > 0.5).astype(int)
    
    print(f"\n{'='*40}")
    print(f"Model: {model_name}")
    print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Kirmizi', 'Siit']))
    
    return history, accuracy, y_pred

def plot_results(histories, model_names, accuracies):
    """Plot training history and accuracy comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    colors = ['#2196F3', '#4CAF50', '#FF5722']
    
    for i, (history, name, color) in enumerate(zip(histories, model_names, colors)):
        axes[i].plot(history.history['accuracy'], label='Train', color=color)
        axes[i].plot(history.history['val_accuracy'], label='Validation', color=color, linestyle='--')
        axes[i].set_title(f'{name}\nTest Acc: {accuracies[i]*100:.2f}%')
        axes[i].set_xlabel('Epoch')
        axes[i].set_ylabel('Accuracy')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\nPlot saved as 'training_results.png'")

# ============================================================
# 4. MAIN
# ============================================================

def main():
    print("Pistachio Dataset - ANN Classification")
    print("=" * 50)
    
    # Load data (update path if needed)
    filepath = 'Pistachio_Dataset.xlsx'
    X, y = load_data(filepath)
    X_train, X_test, y_train, y_test = preprocess(X, y)
    
    input_dim = X_train.shape[1]
    print(f"\nInput features: {input_dim}")
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Define models
    models = [
        (build_shallow_ann(input_dim), "Shallow ANN (1 Layer)"),
        (build_medium_ann(input_dim), "Medium ANN (3 Layers)"),
        (build_deep_ann(input_dim), "Deep ANN (5 Layers + Dropout)"),
    ]
    
    histories, accuracies, names = [], [], []
    
    for model, name in models:
        history, acc, _ = train_and_evaluate(
            model, name, X_train, X_test, y_train, y_test
        )
        histories.append(history)
        accuracies.append(acc)
        names.append(name)
    
    # Summary
    print("\n" + "="*50)
    print("FINAL RESULTS SUMMARY")
    print("="*50)
    for name, acc in zip(names, accuracies):
        print(f"{name}: {acc*100:.2f}%")
    
    best_idx = np.argmax(accuracies)
    print(f"\nBest Model: {names[best_idx]} ({accuracies[best_idx]*100:.2f}%)")
    
    plot_results(histories, names, accuracies)

if __name__ == "__main__":
    main()
