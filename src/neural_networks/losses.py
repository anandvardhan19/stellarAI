"""
Loss functions for neural networks.
"""

import numpy as np


class Loss:
    """Base class for loss functions."""
    
    def forward(self, predictions, targets):
        """Compute loss."""
        raise NotImplementedError
    
    def backward(self, predictions, targets):
        """Compute gradient of loss."""
        raise NotImplementedError


class MSE(Loss):
    """Mean Squared Error loss function."""
    
    def forward(self, predictions, targets):
        """
        Compute MSE loss: L = (1/n) * sum((y_pred - y_true)²)
        
        Parameters:
        -----------
        predictions : np.ndarray
            Predicted values
        targets : np.ndarray
            True target values
            
        Returns:
        --------
        float
            MSE loss value
        """
        return np.mean((predictions - targets) ** 2)
    
    def backward(self, predictions, targets):
        """
        Compute gradient of MSE loss: dL/dy_pred = 2(y_pred - y_true)/n
        
        Parameters:
        -----------
        predictions : np.ndarray
            Predicted values
        targets : np.ndarray
            True target values
            
        Returns:
        --------
        np.ndarray
            Gradient with respect to predictions
        """
        n = predictions.shape[0]
        return 2 * (predictions - targets) / n


class BinaryCrossentropy(Loss):
    """Binary cross-entropy loss function."""
    
    def forward(self, predictions, targets):
        """
        Compute binary cross-entropy loss.
        L = -(1/n) * sum(y_true * log(y_pred) + (1-y_true) * log(1-y_pred))
        
        Parameters:
        -----------
        predictions : np.ndarray
            Predicted probabilities (0 to 1)
        targets : np.ndarray
            True binary labels (0 or 1)
            
        Returns:
        --------
        float
            Binary cross-entropy loss value
        """
        # Clip predictions to prevent log(0)
        eps = 1e-15
        predictions = np.clip(predictions, eps, 1 - eps)
        
        loss = -(targets * np.log(predictions) + 
                 (1 - targets) * np.log(1 - predictions))
        return np.mean(loss)
    
    def backward(self, predictions, targets):
        """
        Compute gradient of binary cross-entropy loss.
        
        Parameters:
        -----------
        predictions : np.ndarray
            Predicted probabilities
        targets : np.ndarray
            True binary labels
            
        Returns:
        --------
        np.ndarray
            Gradient with respect to predictions
        """
        eps = 1e-15
        predictions = np.clip(predictions, eps, 1 - eps)
        
        n = predictions.shape[0]
        gradient = -(targets / predictions - 
                    (1 - targets) / (1 - predictions)) / n
        return gradient


class CategoricalCrossentropy(Loss):
    """Categorical cross-entropy loss function."""
    
    def forward(self, predictions, targets):
        """
        Compute categorical cross-entropy loss.
        
        Parameters:
        -----------
        predictions : np.ndarray
            Predicted probabilities (softmax output)
        targets : np.ndarray
            True labels (one-hot encoded or indices)
            
        Returns:
        --------
        float
            Categorical cross-entropy loss value
        """
        eps = 1e-15
        predictions = np.clip(predictions, eps, 1 - eps)
        
        if targets.ndim == 1:  # If targets are indices
            targets_one_hot = np.eye(predictions.shape[1])[targets]
        else:
            targets_one_hot = targets
            
        loss = -np.sum(targets_one_hot * np.log(predictions), axis=1)
        return np.mean(loss)
    
    def backward(self, predictions, targets):
        """
        Compute gradient of categorical cross-entropy loss.
        
        Parameters:
        -----------
        predictions : np.ndarray
            Predicted probabilities
        targets : np.ndarray
            True labels
            
        Returns:
        --------
        np.ndarray
            Gradient with respect to predictions
        """
        if targets.ndim == 1:  # If targets are indices
            targets_one_hot = np.eye(predictions.shape[1])[targets]
        else:
            targets_one_hot = targets
            
        n = predictions.shape[0]
        return (predictions - targets_one_hot) / n
