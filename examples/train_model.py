"""
Simple training script to demonstrate the StellarAI framework.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add the src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from neural_networks.network import NeuralNetwork
from neural_networks.layers import DenseLayer
from neural_networks.activations import ReLU, Sigmoid
from utils.data_utils import normalize_data, train_test_split
from utils.metrics import accuracy_score


def create_sample_dataset(n_samples=1000):
    """Create a simple binary classification dataset."""
    np.random.seed(42)
    
    # Create two clusters
    cluster1 = np.random.multivariate_normal([2, 2], [[1, 0.5], [0.5, 1]], n_samples // 2)
    cluster2 = np.random.multivariate_normal([-2, -2], [[1, -0.5], [-0.5, 1]], n_samples // 2)
    
    X = np.vstack([cluster1, cluster2])
    y = np.hstack([np.ones(n_samples // 2), np.zeros(n_samples // 2)])
    
    return X, y.reshape(-1, 1)


def main():
    """Main training function."""
    print("StellarAI - Training Example")
    print("=" * 30)
    
    # Create dataset
    print("Creating dataset...")
    X, y = create_sample_dataset(1000)
    
    # Normalize data
    print("Preprocessing data...")
    X_normalized = normalize_data(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_normalized, y, test_size=0.2)
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    
    # Create and configure network
    print("\nBuilding neural network...")
    network = NeuralNetwork()
    
    # Add layers
    network.add_layer(DenseLayer(2, 8))
    network.add_layer(ReLU())
    network.add_layer(DenseLayer(8, 4))
    network.add_layer(ReLU())
    network.add_layer(DenseLayer(4, 1))
    network.add_layer(Sigmoid())
    
    # Compile network
    network.compile(optimizer='adam', loss='binary_crossentropy', learning_rate=0.01)
    
    # Train network
    print("Training network...")
    history = network.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        verbose=True
    )
    
    # Evaluate
    print("\nEvaluating model...")
    predictions = network.predict(X_test)
    predictions_binary = (predictions > 0.5).astype(int)
    
    test_accuracy = accuracy_score(y_test, predictions_binary)
    print(f"Test Accuracy: {test_accuracy:.3f}")
    
    # Plot results
    print("Generating plots...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot 1: Dataset
    axes[0].scatter(X[y.flatten() == 1, 0], X[y.flatten() == 1, 1], c='blue', alpha=0.6, label='Class 1')
    axes[0].scatter(X[y.flatten() == 0, 0], X[y.flatten() == 0, 1], c='red', alpha=0.6, label='Class 0')
    axes[0].set_title('Original Dataset')
    axes[0].set_xlabel('Feature 1')
    axes[0].set_ylabel('Feature 2')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Training History
    if 'loss' in history:
        axes[1].plot(history['loss'], label='Training Loss')
        if 'val_loss' in history:
            axes[1].plot(history['val_loss'], label='Validation Loss')
        axes[1].set_title('Training History')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Predictions vs True
    axes[2].scatter(range(len(y_test)), y_test, alpha=0.6, label='True', marker='o')
    axes[2].scatter(range(len(predictions)), predictions, alpha=0.6, label='Predicted', marker='x')
    axes[2].set_title('Predictions vs True Values')
    axes[2].set_xlabel('Sample Index')
    axes[2].set_ylabel('Value')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
    print("Results saved to: training_results.png")
    
    plt.show()
    
    print("\nTraining completed successfully! 🎉")


if __name__ == "__main__":
    main()
