"""
Activation functions for neural networks.
"""

import numpy as np


class Activation:
    """Base class for activation functions."""
    
    def forward(self, x):
        """Forward pass through activation."""
        raise NotImplementedError
    
    def backward(self, x):
        """Backward pass through activation."""
        raise NotImplementedError


class ReLU(Activation):
    """Rectified Linear Unit activation function."""
    
    def forward(self, x):
        """
        ReLU forward pass: f(x) = max(0, x)
        
        Parameters:
        -----------
        x : np.ndarray
            Input array
            
        Returns:
        --------
        np.ndarray
            Output after ReLU activation
        """
        return np.maximum(0, x)
    
    def backward(self, x):
        """
        ReLU backward pass: f'(x) = 1 if x > 0, else 0
        
        Parameters:
        -----------
        x : np.ndarray
            Input array (original input to forward pass)
            
        Returns:
        --------
        np.ndarray
            Gradient
        """
        return (x > 0).astype(float)


class Sigmoid(Activation):
    """Sigmoid activation function."""
    
    def forward(self, x):
        """
        Sigmoid forward pass: f(x) = 1 / (1 + exp(-x))
        
        Parameters:
        -----------
        x : np.ndarray
            Input array
            
        Returns:
        --------
        np.ndarray
            Output after sigmoid activation
        """
        # Clip x to prevent overflow
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))
    
    def backward(self, x):
        """
        Sigmoid backward pass: f'(x) = f(x) * (1 - f(x))
        
        Parameters:
        -----------
        x : np.ndarray
            Input array (original input to forward pass)
            
        Returns:
        --------
        np.ndarray
            Gradient
        """
        sig = self.forward(x)
        return sig * (1 - sig)


class Tanh(Activation):
    """Hyperbolic tangent activation function."""
    
    def forward(self, x):
        """
        Tanh forward pass: f(x) = tanh(x)
        
        Parameters:
        -----------
        x : np.ndarray
            Input array
            
        Returns:
        --------
        np.ndarray
            Output after tanh activation
        """
        return np.tanh(x)
    
    def backward(self, x):
        """
        Tanh backward pass: f'(x) = 1 - tanh²(x)
        
        Parameters:
        -----------
        x : np.ndarray
            Input array (original input to forward pass)
            
        Returns:
        --------
        np.ndarray
            Gradient
        """
        return 1 - np.tanh(x) ** 2


class Softmax(Activation):
    """Softmax activation function."""
    
    def forward(self, x):
        """
        Softmax forward pass: f(x)_i = exp(x_i) / sum(exp(x_j))
        
        Parameters:
        -----------
        x : np.ndarray
            Input array
            
        Returns:
        --------
        np.ndarray
            Output after softmax activation
        """
        # Subtract max for numerical stability
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    def backward(self, x):
        """
        Softmax backward pass.
        
        Note: This is typically computed together with cross-entropy loss
        for numerical stability.
        
        Parameters:
        -----------
        x : np.ndarray
            Input array (original input to forward pass)
            
        Returns:
        --------
        np.ndarray
            Gradient
        """
        s = self.forward(x)
        return s * (1 - s)  # Simplified version
