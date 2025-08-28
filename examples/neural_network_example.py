"""
Simple example of building and training a neural network from scratch.
This example demonstrates the basic workflow of the StellarAI framework.
"""

import numpy as np
import matplotlib.pyplot as plt
from src.neural_networks.network import NeuralNetwork
from src.neural_networks.layers import DenseLayer
from src.neural_networks.activations import ReLU, Sigmoid


def generate_spiral_data(n_samples=1000, n_classes=2, noise=0.1):
    """Generate spiral dataset for classification."""
    X = np.zeros((n_samples, 2))
    y = np.zeros(n_samples, dtype='uint8')
    
    samples_per_class = n_samples // n_classes
    
    for class_number in range(n_classes):
        ix = range(samples_per_class * class_number, samples_per_class * (class_number + 1))
        r = np.linspace(0.0, 1, samples_per_class)
        t = np.linspace(class_number * 4, (class_number + 1) * 4, samples_per_class) + np.random.randn(samples_per_class) * noise
        X[ix] = np.c_[r * np.sin(t * 2.5), r * np.cos(t * 2.5)]
        y[ix] = class_number
    
    return X, y


def main():
    """Main example function."""
    print("StellarAI - Neural Network Example")
    print("=" * 40)
    
    # Generate sample data
    print("Generating spiral dataset...")
    X, y = generate_spiral_data(n_samples=1000, n_classes=2, noise=0.1)
    y = y.reshape(-1, 1)  # Reshape for compatibility
    
    # Visualize data
    plt.figure(figsize=(10, 6))
    plt.scatter(X[y.flatten() == 0, 0], X[y.flatten() == 0, 1], c='red', alpha=0.6, label='Class 0')
    plt.scatter(X[y.flatten() == 1, 0], X[y.flatten() == 1, 1], c='blue', alpha=0.6, label='Class 1')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Spiral Dataset')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('spiral_data.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Split data
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create neural network
    print("\nBuilding neural network...")
    network = NeuralNetwork()
    
    # Add layers
    network.add_layer(DenseLayer(2, 16))   # Input layer
    network.add_layer(ReLU())
    network.add_layer(DenseLayer(16, 16))  # Hidden layer
    network.add_layer(ReLU())
    network.add_layer(DenseLayer(16, 1))   # Output layer
    network.add_layer(Sigmoid())
    
    print("Network architecture:")
    print("Input -> Dense(2, 16) -> ReLU -> Dense(16, 16) -> ReLU -> Dense(16, 1) -> Sigmoid")
    
    # Compile and train
    print("\nTraining network...")
    network.compile(optimizer='adam', loss='binary_crossentropy', learning_rate=0.001)
    
    # Train the network
    history = network.fit(
        X_train, y_train,
        epochs=200,
        batch_size=32,
        validation_split=0.2,
        verbose=True
    )
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['loss'], label='Training Loss')
    if 'val_loss' in history:
        plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Training History - Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['accuracy'], label='Training Accuracy')
    if 'val_accuracy' in history:
        plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training History - Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    y_pred = network.predict(X_test)
    y_pred_binary = (y_pred > 0.5).astype(int)
    
    test_accuracy = np.mean(y_pred_binary == y_test)
    print(f"Test Accuracy: {test_accuracy:.3f}")
    
    # Visualize decision boundary
    print("Generating decision boundary visualization...")
    h = 0.02  # Step size in mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Make predictions on mesh
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    Z = network.predict(mesh_points)
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.contourf(xx, yy, Z, levels=50, alpha=0.6, cmap='RdYlBu')
    plt.scatter(X_test[y_test.flatten() == 0, 0], X_test[y_test.flatten() == 0, 1], 
               c='red', edgecolors='black', label='Class 0')
    plt.scatter(X_test[y_test.flatten() == 1, 0], X_test[y_test.flatten() == 1, 1], 
               c='blue', edgecolors='black', label='Class 1')
    plt.title('Decision Boundary - True Labels')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.contourf(xx, yy, Z, levels=50, alpha=0.6, cmap='RdYlBu')
    plt.scatter(X_test[y_pred_binary.flatten() == 0, 0], X_test[y_pred_binary.flatten() == 0, 1], 
               c='red', edgecolors='black', label='Predicted Class 0')
    plt.scatter(X_test[y_pred_binary.flatten() == 1, 0], X_test[y_pred_binary.flatten() == 1, 1], 
               c='blue', edgecolors='black', label='Predicted Class 1')
    plt.title('Decision Boundary - Predictions')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('decision_boundary.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nExample completed successfully!")
    print("Generated files: spiral_data.png, training_history.png, decision_boundary.png")


if __name__ == "__main__":
    main()
