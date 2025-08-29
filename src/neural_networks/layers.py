"""
Neural network layers implementation.
"""

import numpy as np
from typing import Optional


class Layer:
    """Base class for neural network layers."""
    
    def forward(self, inputs):
        """Forward pass through the layer."""
        raise NotImplementedError
    
    def backward(self, grad_output):
        """Backward pass through the layer."""
        raise NotImplementedError


class DenseLayer(Layer):
    """Fully connected (dense) layer."""
    
    def __init__(self, input_size: int, output_size: int, use_bias: bool = True):
        """
        Initialize dense layer.
        
        Parameters:
        -----------
        input_size : int
            Number of input features
        output_size : int
            Number of output features
        use_bias : bool
            Whether to use bias terms
        """
        self.input_size = input_size
        self.output_size = output_size
        self.use_bias = use_bias
        
        # Initialize weights with Xavier initialization
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        
        if use_bias:
            self.bias = np.zeros((1, output_size))
        else:
            self.bias = None
            
        # For storing gradients
        self.grad_weights = None
        self.grad_bias = None
        self.last_input = None
    
    def forward(self, inputs):
        """
        Forward pass through dense layer.
        
        Parameters:
        -----------
        inputs : np.ndarray
            Input data of shape (batch_size, input_size)
            
        Returns:
        --------
        np.ndarray
            Output of shape (batch_size, output_size)
        """
        self.last_input = inputs
        output = np.dot(inputs, self.weights)
        
        if self.use_bias:
            output += self.bias
            
        return output
    
    def backward(self, grad_output):
        """
        Backward pass through dense layer.
        
        Parameters:
        -----------
        grad_output : np.ndarray
            Gradient from the next layer
            
        Returns:
        --------
        np.ndarray
            Gradient to pass to previous layer
        """
        # Gradient with respect to weights
        self.grad_weights = np.dot(self.last_input.T, grad_output)
        
        # Gradient with respect to bias
        if self.use_bias:
            self.grad_bias = np.sum(grad_output, axis=0, keepdims=True)
        
        # Gradient with respect to input
        grad_input = np.dot(grad_output, self.weights.T)
        
        return grad_input
    
    def get_parameters(self):
        """Get layer parameters."""
        if self.use_bias:
            return {'weights': self.weights, 'bias': self.bias}
        else:
            return {'weights': self.weights}
    
    def set_parameters(self, parameters):
        """Set layer parameters."""
        self.weights = parameters['weights']
        if self.use_bias and 'bias' in parameters:
            self.bias = parameters['bias']
