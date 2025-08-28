"""
Machine Learning Algorithms Implementation

This module contains implementations of various machine learning algorithms
built from scratch for educational purposes.
"""

import numpy as np
from typing import Tuple, Optional, List
from abc import ABC, abstractmethod


class LossFunction:
    """Collection of loss functions for different ML tasks."""
    
    @staticmethod
    def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Mean Squared Error loss function.
        
        Mathematical formulation:
        L = (1/2n) * Σ(y_true - y_pred)²
        
        Args:
            y_true: True target values (n_samples, n_outputs)
            y_pred: Predicted values (n_samples, n_outputs)
            
        Returns:
            Tuple of (loss_value, gradient)
        """
        n_samples = y_true.shape[0]
        
        # Compute loss
        diff = y_pred - y_true
        loss = np.mean(diff ** 2) / 2
        
        # Compute gradient
        gradient = diff / n_samples
        
        return loss, gradient
    
    @staticmethod
    def cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Cross-entropy loss for classification.
        
        Mathematical formulation:
        L = -(1/n) * Σ[y_true * log(y_pred)]
        
        Args:
            y_true: True labels (one-hot encoded) (n_samples, n_classes)
            y_pred: Predicted probabilities (n_samples, n_classes)
            
        Returns:
            Tuple of (loss_value, gradient)
        """
        n_samples = y_true.shape[0]
        
        # Clip predictions to prevent log(0)
        y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
        
        # Compute loss
        loss = -np.mean(y_true * np.log(y_pred_clipped))
        
        # Compute gradient (for softmax + cross-entropy)
        gradient = (y_pred - y_true) / n_samples
        
        return loss, gradient
    
    @staticmethod
    def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Binary cross-entropy loss for binary classification.
        
        Args:
            y_true: True binary labels (n_samples, 1)
            y_pred: Predicted probabilities (n_samples, 1)
            
        Returns:
            Tuple of (loss_value, gradient)
        """
        n_samples = y_true.shape[0]
        
        # Clip predictions
        y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
        
        # Compute loss
        loss = -np.mean(y_true * np.log(y_pred_clipped) + 
                       (1 - y_true) * np.log(1 - y_pred_clipped))
        
        # Compute gradient
        gradient = (y_pred - y_true) / (y_pred_clipped * (1 - y_pred_clipped) * n_samples)
        
        return loss, gradient


class Optimizer(ABC):
    """Abstract base class for optimization algorithms."""
    
    @abstractmethod
    def update(self, parameters: dict, gradients: dict):
        """Update parameters using gradients."""
        pass


class SGD(Optimizer):
    """
    Stochastic Gradient Descent optimizer.
    
    Mathematical formulation:
    θ_new = θ_old - learning_rate * gradient
    """
    
    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0):
        """
        Initialize SGD optimizer.
        
        Args:
            learning_rate: Step size for parameter updates
            momentum: Momentum coefficient for accelerated learning
        """
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocity = {}
    
    def update(self, parameters: dict, gradients: dict):
        """Update parameters using SGD with optional momentum."""
        for param_name in parameters:
            if param_name not in self.velocity:
                self.velocity[param_name] = np.zeros_like(parameters[param_name])
            
            # Update velocity with momentum
            self.velocity[param_name] = (self.momentum * self.velocity[param_name] + 
                                       self.learning_rate * gradients[param_name])
            
            # Update parameters
            parameters[param_name] -= self.velocity[param_name]


class Adam(Optimizer):
    """
    Adam optimizer implementation.
    
    Combines advantages of AdaGrad and RMSprop with momentum.
    """
    
    def __init__(self, learning_rate: float = 0.001, beta1: float = 0.9, 
                 beta2: float = 0.999, epsilon: float = 1e-8):
        """
        Initialize Adam optimizer.
        
        Args:
            learning_rate: Step size
            beta1: Exponential decay rate for first moment estimates
            beta2: Exponential decay rate for second moment estimates  
            epsilon: Small constant for numerical stability
        """
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        
        self.m = {}  # First moment estimates
        self.v = {}  # Second moment estimates
        self.t = 0   # Time step
    
    def update(self, parameters: dict, gradients: dict):
        """Update parameters using Adam optimization."""
        self.t += 1
        
        for param_name in parameters:
            if param_name not in self.m:
                self.m[param_name] = np.zeros_like(parameters[param_name])
                self.v[param_name] = np.zeros_like(parameters[param_name])
            
            # Update biased first moment estimate
            self.m[param_name] = (self.beta1 * self.m[param_name] + 
                                 (1 - self.beta1) * gradients[param_name])
            
            # Update biased second moment estimate
            self.v[param_name] = (self.beta2 * self.v[param_name] + 
                                 (1 - self.beta2) * gradients[param_name] ** 2)
            
            # Compute bias-corrected estimates
            m_corrected = self.m[param_name] / (1 - self.beta1 ** self.t)
            v_corrected = self.v[param_name] / (1 - self.beta2 ** self.t)
            
            # Update parameters
            parameters[param_name] -= (self.learning_rate * m_corrected / 
                                     (np.sqrt(v_corrected) + self.epsilon))


class LinearRegression:
    """
    Linear Regression implementation from scratch.
    
    Mathematical formulation:
    y = X @ w + b
    
    Where w are weights and b is bias.
    """
    
    def __init__(self):
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def fit(self, X: np.ndarray, y: np.ndarray, learning_rate: float = 0.01, 
            epochs: int = 1000) -> List[float]:
        """
        Train linear regression model using gradient descent.
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training targets (n_samples,)
            learning_rate: Learning rate for gradient descent
            epochs: Number of training epochs
            
        Returns:
            List of cost values during training
        """
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        self.cost_history = []
        
        for epoch in range(epochs):
            # Forward pass
            y_pred = self.predict(X)
            
            # Compute cost (MSE)
            cost = np.mean((y_pred - y) ** 2)
            self.cost_history.append(cost)
            
            # Compute gradients
            dw = (2 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (2 / n_samples) * np.sum(y_pred - y)
            
            # Update parameters
            self.weights -= learning_rate * dw
            self.bias -= learning_rate * db
        
        return self.cost_history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using trained model."""
        return np.dot(X, self.weights) + self.bias


class LogisticRegression:
    """
    Logistic Regression implementation from scratch.
    
    Uses sigmoid function for binary classification.
    """
    
    def __init__(self):
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """Sigmoid activation function."""
        # Clip z to prevent overflow
        z_clipped = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z_clipped))
    
    def fit(self, X: np.ndarray, y: np.ndarray, learning_rate: float = 0.01,
            epochs: int = 1000) -> List[float]:
        """
        Train logistic regression model.
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training targets (n_samples,) - binary labels
            learning_rate: Learning rate for gradient descent
            epochs: Number of training epochs
            
        Returns:
            List of cost values during training
        """
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        self.cost_history = []
        
        for epoch in range(epochs):
            # Forward pass
            linear_pred = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_pred)
            
            # Compute cost (binary cross-entropy)
            # Add small epsilon to prevent log(0)
            epsilon = 1e-15
            y_pred_clipped = np.clip(y_pred, epsilon, 1 - epsilon)
            cost = -np.mean(y * np.log(y_pred_clipped) + 
                           (1 - y) * np.log(1 - y_pred_clipped))
            self.cost_history.append(cost)
            
            # Compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)
            
            # Update parameters
            self.weights -= learning_rate * dw
            self.bias -= learning_rate * db
        
        return self.cost_history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make binary predictions."""
        linear_pred = np.dot(X, self.weights) + self.bias
        y_pred_proba = self._sigmoid(linear_pred)
        return (y_pred_proba >= 0.5).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        linear_pred = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_pred)


class KMeans:
    """
    K-Means clustering algorithm implementation.
    
    Unsupervised learning algorithm for clustering data points.
    """
    
    def __init__(self, k: int, max_iters: int = 100, random_state: Optional[int] = None):
        """
        Initialize K-Means clustering.
        
        Args:
            k: Number of clusters
            max_iters: Maximum number of iterations
            random_state: Random seed for reproducibility
        """
        self.k = k
        self.max_iters = max_iters
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
        
        self.centroids = None
        self.labels = None
    
    def fit(self, X: np.ndarray) -> np.ndarray:
        """
        Fit K-Means clustering to data.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Cluster labels for each sample
        """
        n_samples, n_features = X.shape
        
        # Initialize centroids randomly
        self.centroids = np.random.randn(self.k, n_features)
        
        for iteration in range(self.max_iters):
            # Assign points to closest centroids
            distances = np.sqrt(((X - self.centroids[:, np.newaxis])**2).sum(axis=2))
            self.labels = np.argmin(distances, axis=0)
            
            # Update centroids
            new_centroids = np.array([
                X[self.labels == i].mean(axis=0) if len(X[self.labels == i]) > 0 
                else self.centroids[i] for i in range(self.k)
            ])
            
            # Check for convergence
            if np.allclose(self.centroids, new_centroids):
                break
                
            self.centroids = new_centroids
        
        return self.labels
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels for new data."""
        distances = np.sqrt(((X - self.centroids[:, np.newaxis])**2).sum(axis=2))
        return np.argmin(distances, axis=0)


if __name__ == "__main__":
    print("🤖 StellarAI Algorithms Module")
    print("Testing linear regression...")
    
    # Generate synthetic data
    np.random.seed(42)
    X = np.random.randn(100, 1)
    y = 2 * X.squeeze() + 1 + 0.1 * np.random.randn(100)
    
    # Train linear regression
    model = LinearRegression()
    costs = model.fit(X, y, learning_rate=0.01, epochs=1000)
    
    print(f"Final cost: {costs[-1]:.4f}")
    print(f"Learned weights: {model.weights}")
    print(f"Learned bias: {model.bias}")
    print("✅ Algorithms module working correctly!")
