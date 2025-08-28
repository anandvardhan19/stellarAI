"""
Neural Network Base Classes and Core Components

This module provides the fundamental building blocks for creating custom neural networks
from scratch, focusing on educational clarity and mathematical understanding.
"""

import numpy as np
from typing import List, Tuple, Optional, Callable
from abc import ABC, abstractmethod


class Layer(ABC):
    """
    Abstract base class for all neural network layers.
    
    This class defines the interface that all layers must implement,
    ensuring consistency across different layer types.
    """
    
    def __init__(self):
        self.parameters = {}
        self.gradients = {}
        self.is_training = True
    
    @abstractmethod
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        Forward pass through the layer.
        
        Args:
            inputs: Input data with shape (batch_size, input_features)
            
        Returns:
            Output data after applying layer transformation
        """
        pass
    
    @abstractmethod
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass through the layer.
        
        Args:
            grad_output: Gradient of loss with respect to layer output
            
        Returns:
            Gradient of loss with respect to layer input
        """
        pass
    
    def set_training_mode(self, is_training: bool):
        """Set layer to training or evaluation mode."""
        self.is_training = is_training


class DenseLayer(Layer):
    """
    Fully connected (dense) layer implementation.
    
    Mathematical formulation:
    y = W @ x + b
    
    Where:
    - W: weight matrix of shape (output_size, input_size)
    - x: input vector of shape (input_size,)
    - b: bias vector of shape (output_size,)
    - y: output vector of shape (output_size,)
    """
    
    def __init__(self, input_size: int, output_size: int, 
                 weight_init: str = 'xavier'):
        """
        Initialize dense layer.
        
        Args:
            input_size: Number of input features
            output_size: Number of output features
            weight_init: Weight initialization method ('xavier', 'he', 'random')
        """
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        
        # Initialize weights and biases
        self._initialize_parameters(weight_init)
        
        # Cache for backward pass
        self.input_cache = None
    
    def _initialize_parameters(self, method: str):
        """Initialize layer parameters using specified method."""
        if method == 'xavier':
            # Xavier initialization: sqrt(1/n_in)
            limit = np.sqrt(1.0 / self.input_size)
            self.parameters['weights'] = np.random.uniform(
                -limit, limit, (self.output_size, self.input_size)
            )
        elif method == 'he':
            # He initialization: sqrt(2/n_in)
            std = np.sqrt(2.0 / self.input_size)
            self.parameters['weights'] = np.random.normal(
                0, std, (self.output_size, self.input_size)
            )
        else:
            # Random initialization
            self.parameters['weights'] = np.random.randn(
                self.output_size, self.input_size
            ) * 0.1
        
        # Initialize biases to zero
        self.parameters['bias'] = np.zeros((self.output_size, 1))
    
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        Forward pass through dense layer.
        
        Args:
            inputs: Input data with shape (batch_size, input_size)
            
        Returns:
            Output data with shape (batch_size, output_size)
        """
        # Cache input for backward pass
        self.input_cache = inputs.copy()
        
        # Compute linear transformation: Y = W @ X + b
        output = np.dot(self.parameters['weights'], inputs.T) + self.parameters['bias']
        
        return output.T  # Return with shape (batch_size, output_size)
    
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass through dense layer.
        
        Args:
            grad_output: Gradient with respect to output (batch_size, output_size)
            
        Returns:
            Gradient with respect to input (batch_size, input_size)
        """
        batch_size = grad_output.shape[0]
        
        # Gradient with respect to weights: dW = grad_output @ input^T
        self.gradients['weights'] = np.dot(grad_output.T, self.input_cache) / batch_size
        
        # Gradient with respect to bias: db = mean(grad_output)
        self.gradients['bias'] = np.mean(grad_output, axis=0, keepdims=True).T
        
        # Gradient with respect to input: dx = W^T @ grad_output
        grad_input = np.dot(grad_output, self.parameters['weights'])
        
        return grad_input


class ActivationFunction:
    """Collection of activation functions and their derivatives."""
    
    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        """ReLU activation: f(x) = max(0, x)"""
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x: np.ndarray) -> np.ndarray:
        """Derivative of ReLU: f'(x) = 1 if x > 0, else 0"""
        return (x > 0).astype(float)
    
    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """Sigmoid activation: f(x) = 1 / (1 + e^(-x))"""
        # Clip x to prevent overflow
        x_clipped = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x_clipped))
    
    @staticmethod
    def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
        """Derivative of sigmoid: f'(x) = f(x) * (1 - f(x))"""
        s = ActivationFunction.sigmoid(x)
        return s * (1 - s)
    
    @staticmethod
    def tanh(x: np.ndarray) -> np.ndarray:
        """Tanh activation: f(x) = tanh(x)"""
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x: np.ndarray) -> np.ndarray:
        """Derivative of tanh: f'(x) = 1 - tanh^2(x)"""
        return 1 - np.tanh(x) ** 2
    
    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        """Softmax activation for multi-class classification."""
        # Subtract max for numerical stability
        x_shifted = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x_shifted)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)


class ActivationLayer(Layer):
    """Activation layer that applies a non-linear function element-wise."""
    
    def __init__(self, activation: str = 'relu'):
        """
        Initialize activation layer.
        
        Args:
            activation: Type of activation function ('relu', 'sigmoid', 'tanh', 'softmax')
        """
        super().__init__()
        self.activation = activation
        self.input_cache = None
        
        # Map activation names to functions
        self.activation_funcs = {
            'relu': (ActivationFunction.relu, ActivationFunction.relu_derivative),
            'sigmoid': (ActivationFunction.sigmoid, ActivationFunction.sigmoid_derivative),
            'tanh': (ActivationFunction.tanh, ActivationFunction.tanh_derivative),
            'softmax': (ActivationFunction.softmax, None)  # Softmax has special backward pass
        }
    
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Forward pass through activation layer."""
        self.input_cache = inputs.copy()
        activation_func = self.activation_funcs[self.activation][0]
        return activation_func(inputs)
    
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass through activation layer."""
        if self.activation == 'softmax':
            # For softmax, assume it's used with cross-entropy loss
            # The gradient is already computed in the loss function
            return grad_output
        else:
            derivative_func = self.activation_funcs[self.activation][1]
            activation_grad = derivative_func(self.input_cache)
            return grad_output * activation_grad


class NeuralNetwork:
    """
    Complete neural network implementation with training capabilities.
    
    This class manages layers, forward/backward passes, and training loop.
    """
    
    def __init__(self):
        self.layers: List[Layer] = []
        self.loss_history = []
    
    def add_layer(self, layer: Layer):
        """Add a layer to the network."""
        self.layers.append(layer)
    
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Forward pass through the entire network."""
        current_input = inputs
        for layer in self.layers:
            current_input = layer.forward(current_input)
        return current_input
    
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass through the entire network."""
        current_grad = grad_output
        for layer in reversed(self.layers):
            current_grad = layer.backward(current_grad)
        return current_grad
    
    def set_training_mode(self, is_training: bool):
        """Set all layers to training or evaluation mode."""
        for layer in self.layers:
            layer.set_training_mode(is_training)
    
    def get_parameters(self) -> List[dict]:
        """Get all trainable parameters from all layers."""
        parameters = []
        for layer in self.layers:
            if hasattr(layer, 'parameters') and layer.parameters:
                parameters.append(layer.parameters)
        return parameters
    
    def get_gradients(self) -> List[dict]:
        """Get all gradients from all layers."""
        gradients = []
        for layer in self.layers:
            if hasattr(layer, 'gradients') and layer.gradients:
                gradients.append(layer.gradients)
        return gradients


def create_simple_mlp(input_size: int, hidden_sizes: List[int], 
                     output_size: int, activation: str = 'relu') -> NeuralNetwork:
    """
    Create a simple multi-layer perceptron.
    
    Args:
        input_size: Size of input layer
        hidden_sizes: List of hidden layer sizes
        output_size: Size of output layer
        activation: Activation function to use
        
    Returns:
        Configured neural network
    """
    network = NeuralNetwork()
    
    # Input to first hidden layer
    current_size = input_size
    for hidden_size in hidden_sizes:
        network.add_layer(DenseLayer(current_size, hidden_size))
        network.add_layer(ActivationLayer(activation))
        current_size = hidden_size
    
    # Final output layer
    network.add_layer(DenseLayer(current_size, output_size))
    
    return network


if __name__ == "__main__":
    # Example usage
    print("🧠 StellarAI Neural Networks Module")
    print("Creating a simple 2-layer neural network...")
    
    # Create a simple network: 4 -> 8 -> 3
    network = create_simple_mlp(input_size=4, hidden_sizes=[8], output_size=3)
    
    # Test forward pass
    sample_input = np.random.randn(5, 4)  # Batch of 5 samples
    output = network.forward(sample_input)
    
    print(f"Input shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    print("✅ Neural network created successfully!")
