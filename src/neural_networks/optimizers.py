"""
Optimizers for neural network training.
"""

import numpy as np


class Optimizer:
    """Base class for optimizers."""
    
    def update(self, layer, learning_rate=0.01):
        """Update layer parameters."""
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer."""
    
    def __init__(self, learning_rate=0.01):
        """
        Initialize SGD optimizer.
        
        Parameters:
        -----------
        learning_rate : float
            Learning rate for parameter updates
        """
        self.learning_rate = learning_rate
    
    def update(self, layer, learning_rate=None):
        """
        Update layer parameters using SGD.
        
        Parameters:
        -----------
        layer : Layer
            Neural network layer to update
        learning_rate : float, optional
            Override default learning rate
        """
        lr = learning_rate if learning_rate is not None else self.learning_rate
        
        # Update weights
        if hasattr(layer, 'grad_weights') and layer.grad_weights is not None:
            layer.weights -= lr * layer.grad_weights
        
        # Update bias
        if (hasattr(layer, 'grad_bias') and 
            layer.grad_bias is not None and 
            layer.use_bias):
            layer.bias -= lr * layer.grad_bias


class Adam(Optimizer):
    """Adam optimizer."""
    
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, 
                 epsilon=1e-8):
        """
        Initialize Adam optimizer.
        
        Parameters:
        -----------
        learning_rate : float
            Learning rate
        beta1 : float
            Exponential decay rate for first moment estimates
        beta2 : float
            Exponential decay rate for second moment estimates
        epsilon : float
            Small constant for numerical stability
        """
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        
        # Initialize moment estimates
        self.m_weights = {}
        self.v_weights = {}
        self.m_bias = {}
        self.v_bias = {}
        self.t = 0  # Time step
    
    def update(self, layer, learning_rate=None):
        """
        Update layer parameters using Adam.
        
        Parameters:
        -----------
        layer : Layer
            Neural network layer to update
        learning_rate : float, optional
            Override default learning rate
        """
        lr = learning_rate if learning_rate is not None else self.learning_rate
        self.t += 1
        
        layer_id = id(layer)
        
        # Initialize moment estimates if not exists
        if layer_id not in self.m_weights:
            self.m_weights[layer_id] = np.zeros_like(layer.weights)
            self.v_weights[layer_id] = np.zeros_like(layer.weights)
            
            if layer.use_bias:
                self.m_bias[layer_id] = np.zeros_like(layer.bias)
                self.v_bias[layer_id] = np.zeros_like(layer.bias)
        
        # Update weights
        if hasattr(layer, 'grad_weights') and layer.grad_weights is not None:
            # Update biased first moment estimate
            self.m_weights[layer_id] = (self.beta1 * self.m_weights[layer_id] + 
                                       (1 - self.beta1) * layer.grad_weights)
            
            # Update biased second raw moment estimate
            self.v_weights[layer_id] = (self.beta2 * self.v_weights[layer_id] + 
                                       (1 - self.beta2) * layer.grad_weights**2)
            
            # Compute bias-corrected first and second moment estimates
            m_hat = self.m_weights[layer_id] / (1 - self.beta1**self.t)
            v_hat = self.v_weights[layer_id] / (1 - self.beta2**self.t)
            
            # Update weights
            layer.weights -= lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
        
        # Update bias
        if (hasattr(layer, 'grad_bias') and 
            layer.grad_bias is not None and 
            layer.use_bias):
            
            # Update biased first moment estimate
            self.m_bias[layer_id] = (self.beta1 * self.m_bias[layer_id] + 
                                    (1 - self.beta1) * layer.grad_bias)
            
            # Update biased second raw moment estimate
            self.v_bias[layer_id] = (self.beta2 * self.v_bias[layer_id] + 
                                    (1 - self.beta2) * layer.grad_bias**2)
            
            # Compute bias-corrected moment estimates
            m_hat = self.m_bias[layer_id] / (1 - self.beta1**self.t)
            v_hat = self.v_bias[layer_id] / (1 - self.beta2**self.t)
            
            # Update bias
            layer.bias -= lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
