"""
Data Processing and Utilities Module

This module provides utilities for data loading, preprocessing, and manipulation
specifically designed for machine learning workflows.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional
import json
import pickle


class DataLoader:
    """Utility class for loading and preprocessing data."""
    
    @staticmethod
    def load_iris_dataset() -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Generate a synthetic Iris-like dataset for testing.
        
        Returns:
            Tuple of (features, labels, class_names)
        """
        np.random.seed(42)
        
        # Generate synthetic Iris-like data
        n_samples_per_class = 50
        n_features = 4
        n_classes = 3
        
        X = []
        y = []
        
        # Class 0: Setosa-like (smaller values)
        X.append(np.random.normal([5.0, 3.5, 1.5, 0.3], [0.5, 0.3, 0.2, 0.1], 
                                 (n_samples_per_class, n_features)))
        y.extend([0] * n_samples_per_class)
        
        # Class 1: Versicolor-like (medium values)
        X.append(np.random.normal([6.0, 2.8, 4.5, 1.4], [0.6, 0.3, 0.4, 0.2], 
                                 (n_samples_per_class, n_features)))
        y.extend([1] * n_samples_per_class)
        
        # Class 2: Virginica-like (larger values)
        X.append(np.random.normal([6.5, 3.0, 5.5, 2.0], [0.7, 0.3, 0.5, 0.3], 
                                 (n_samples_per_class, n_features)))
        y.extend([2] * n_samples_per_class)
        
        X = np.vstack(X)
        y = np.array(y)
        
        # Shuffle the data
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        
        class_names = ['Setosa', 'Versicolor', 'Virginica']
        
        return X, y, class_names
    
    @staticmethod
    def load_regression_dataset() -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a synthetic regression dataset.
        
        Returns:
            Tuple of (features, targets)
        """
        np.random.seed(42)
        n_samples = 200
        n_features = 5
        
        # Generate random features
        X = np.random.randn(n_samples, n_features)
        
        # Create target with some noise
        true_weights = np.array([1.5, -2.0, 0.5, 3.0, -1.0])
        y = np.dot(X, true_weights) + 0.1 * np.random.randn(n_samples)
        
        return X, y
    
    @staticmethod
    def train_test_split(X: np.ndarray, y: np.ndarray, 
                        test_size: float = 0.2, 
                        random_state: Optional[int] = None) -> Tuple[np.ndarray, ...]:
        """
        Split data into training and testing sets.
        
        Args:
            X: Features array
            y: Labels array  
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        n_samples = len(X)
        n_test = int(n_samples * test_size)
        
        # Shuffle indices
        indices = np.random.permutation(n_samples)
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
        
        return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


class DataPreprocessor:
    """Data preprocessing utilities."""
    
    @staticmethod
    def normalize(X: np.ndarray, method: str = 'z-score') -> Tuple[np.ndarray, dict]:
        """
        Normalize data using different methods.
        
        Args:
            X: Input data (n_samples, n_features)
            method: Normalization method ('z-score', 'min-max', 'robust')
            
        Returns:
            Tuple of (normalized_data, normalization_params)
        """
        if method == 'z-score':
            mean = np.mean(X, axis=0)
            std = np.std(X, axis=0)
            # Avoid division by zero
            std = np.where(std == 0, 1, std)
            X_normalized = (X - mean) / std
            params = {'method': 'z-score', 'mean': mean, 'std': std}
            
        elif method == 'min-max':
            min_vals = np.min(X, axis=0)
            max_vals = np.max(X, axis=0)
            # Avoid division by zero
            range_vals = max_vals - min_vals
            range_vals = np.where(range_vals == 0, 1, range_vals)
            X_normalized = (X - min_vals) / range_vals
            params = {'method': 'min-max', 'min': min_vals, 'max': max_vals}
            
        elif method == 'robust':
            median = np.median(X, axis=0)
            mad = np.median(np.abs(X - median), axis=0)  # Median Absolute Deviation
            mad = np.where(mad == 0, 1, mad)
            X_normalized = (X - median) / mad
            params = {'method': 'robust', 'median': median, 'mad': mad}
            
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        return X_normalized, params
    
    @staticmethod
    def apply_normalization(X: np.ndarray, params: dict) -> np.ndarray:
        """Apply previously computed normalization parameters to new data."""
        method = params['method']
        
        if method == 'z-score':
            return (X - params['mean']) / params['std']
        elif method == 'min-max':
            return (X - params['min']) / (params['max'] - params['min'])
        elif method == 'robust':
            return (X - params['median']) / params['mad']
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    @staticmethod
    def one_hot_encode(y: np.ndarray) -> np.ndarray:
        """
        Convert integer labels to one-hot encoded vectors.
        
        Args:
            y: Integer labels (n_samples,)
            
        Returns:
            One-hot encoded labels (n_samples, n_classes)
        """
        n_classes = len(np.unique(y))
        n_samples = len(y)
        
        one_hot = np.zeros((n_samples, n_classes))
        one_hot[np.arange(n_samples), y] = 1
        
        return one_hot


class MetricsCalculator:
    """Calculate various machine learning metrics."""
    
    @staticmethod
    def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate classification accuracy."""
        return np.mean(y_true == y_pred)
    
    @staticmethod
    def precision(y_true: np.ndarray, y_pred: np.ndarray, average: str = 'macro') -> float:
        """Calculate precision score."""
        classes = np.unique(y_true)
        precisions = []
        
        for cls in classes:
            tp = np.sum((y_true == cls) & (y_pred == cls))
            fp = np.sum((y_true != cls) & (y_pred == cls))
            
            if tp + fp == 0:
                precision = 0.0
            else:
                precision = tp / (tp + fp)
            
            precisions.append(precision)
        
        if average == 'macro':
            return np.mean(precisions)
        elif average == 'weighted':
            weights = [np.sum(y_true == cls) for cls in classes]
            return np.average(precisions, weights=weights)
        else:
            return precisions
    
    @staticmethod
    def recall(y_true: np.ndarray, y_pred: np.ndarray, average: str = 'macro') -> float:
        """Calculate recall score."""
        classes = np.unique(y_true)
        recalls = []
        
        for cls in classes:
            tp = np.sum((y_true == cls) & (y_pred == cls))
            fn = np.sum((y_true == cls) & (y_pred != cls))
            
            if tp + fn == 0:
                recall = 0.0
            else:
                recall = tp / (tp + fn)
            
            recalls.append(recall)
        
        if average == 'macro':
            return np.mean(recalls)
        elif average == 'weighted':
            weights = [np.sum(y_true == cls) for cls in classes]
            return np.average(recalls, weights=weights)
        else:
            return recalls
    
    @staticmethod
    def f1_score(y_true: np.ndarray, y_pred: np.ndarray, average: str = 'macro') -> float:
        """Calculate F1 score."""
        precision = MetricsCalculator.precision(y_true, y_pred, average)
        recall = MetricsCalculator.recall(y_true, y_pred, average)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate mean squared error for regression."""
        return np.mean((y_true - y_pred) ** 2)
    
    @staticmethod
    def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate R² coefficient of determination."""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        
        if ss_tot == 0:
            return 0.0
        
        return 1 - (ss_res / ss_tot)


class Visualizer:
    """Data visualization utilities."""
    
    @staticmethod
    def plot_training_history(losses: List[float], title: str = "Training Loss"):
        """Plot training loss history."""
        plt.figure(figsize=(10, 6))
        plt.plot(losses)
        plt.title(title)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)
        plt.show()
    
    @staticmethod
    def plot_decision_boundary_2d(X: np.ndarray, y: np.ndarray, model, 
                                 title: str = "Decision Boundary"):
        """
        Plot 2D decision boundary for classification problems.
        
        Args:
            X: 2D feature data (n_samples, 2)
            y: Labels (n_samples,)
            model: Trained model with predict method
            title: Plot title
        """
        if X.shape[1] != 2:
            print("Warning: Decision boundary plot only works with 2D data")
            return
        
        plt.figure(figsize=(10, 8))
        
        # Create a mesh
        h = 0.02  # Step size
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                           np.arange(y_min, y_max, h))
        
        # Make predictions on mesh
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
        if hasattr(model, 'predict'):
            Z = model.predict(mesh_points)
        else:
            print("Model must have a 'predict' method")
            return
        
        Z = Z.reshape(xx.shape)
        
        # Plot decision boundary
        plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdYlBu)
        
        # Plot data points
        scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdYlBu, edgecolors='black')
        plt.colorbar(scatter)
        plt.title(title)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                            class_names: Optional[List[str]] = None):
        """Plot confusion matrix."""
        classes = np.unique(y_true)
        n_classes = len(classes)
        
        # Compute confusion matrix
        cm = np.zeros((n_classes, n_classes), dtype=int)
        for i, true_class in enumerate(classes):
            for j, pred_class in enumerate(classes):
                cm[i, j] = np.sum((y_true == true_class) & (y_pred == pred_class))
        
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        
        # Add labels
        if class_names is None:
            class_names = [f'Class {i}' for i in classes]
        
        tick_marks = np.arange(n_classes)
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)
        
        # Add text annotations
        thresh = cm.max() / 2.
        for i in range(n_classes):
            for j in range(n_classes):
                plt.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.show()


def save_model(model, filepath: str):
    """Save model to disk using pickle."""
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {filepath}")


def load_model(filepath: str):
    """Load model from disk."""
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded from {filepath}")
    return model


if __name__ == "__main__":
    print("🔧 StellarAI Utils Module")
    print("Testing data loading and preprocessing...")
    
    # Test data loading
    X, y, class_names = DataLoader.load_iris_dataset()
    print(f"Loaded dataset: {X.shape} features, {len(np.unique(y))} classes")
    
    # Test normalization
    X_norm, params = DataPreprocessor.normalize(X, method='z-score')
    print(f"Normalized data shape: {X_norm.shape}")
    
    # Test train-test split
    X_train, X_test, y_train, y_test = DataLoader.train_test_split(X, y, test_size=0.2)
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    
    print("✅ Utils module working correctly!")
