"""
Unit tests for neural network components.
"""

import unittest
import numpy as np
import sys
import os

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from neural_networks.layers import DenseLayer
from neural_networks.activations import ReLU, Sigmoid, Tanh
from neural_networks.losses import MSE, BinaryCrossentropy
from neural_networks.optimizers import SGD, Adam


class TestLayers(unittest.TestCase):
    """Test neural network layers."""
    
    def test_dense_layer_forward(self):
        """Test dense layer forward pass."""
        layer = DenseLayer(3, 2)
        input_data = np.array([[1, 2, 3], [4, 5, 6]])
        
        # Set known weights and biases for predictable output
        layer.weights = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        layer.biases = np.array([0.1, 0.2])
        
        output = layer.forward(input_data)
        
        # Check output shape
        self.assertEqual(output.shape, (2, 2))
        
        # Check that output is not None
        self.assertIsNotNone(output)
    
    def test_dense_layer_initialization(self):
        """Test dense layer initialization."""
        layer = DenseLayer(5, 3)
        
        # Check weight and bias shapes
        self.assertEqual(layer.weights.shape, (5, 3))
        self.assertEqual(layer.bias.shape, (1, 3))
        
        # Check that weights are initialized (not all zeros)
        self.assertFalse(np.all(layer.weights == 0))


class TestActivations(unittest.TestCase):
    """Test activation functions."""
    
    def test_relu_forward(self):
        """Test ReLU forward pass."""
        relu = ReLU()
        input_data = np.array([[-1, 0, 1, 2], [-2, -1, 0, 3]])
        output = relu.forward(input_data)
        
        expected = np.array([[0, 0, 1, 2], [0, 0, 0, 3]])
        np.testing.assert_array_equal(output, expected)
    
    def test_sigmoid_forward(self):
        """Test Sigmoid forward pass."""
        sigmoid = Sigmoid()
        input_data = np.array([[0, 1, -1], [2, -2, 0.5]])
        output = sigmoid.forward(input_data)
        
        # Check output shape
        self.assertEqual(output.shape, input_data.shape)
        
        # Check output range (0, 1)
        self.assertTrue(np.all(output > 0))
        self.assertTrue(np.all(output < 1))
    
    def test_tanh_forward(self):
        """Test Tanh forward pass."""
        tanh = Tanh()
        input_data = np.array([[0, 1, -1], [2, -2, 0.5]])
        output = tanh.forward(input_data)
        
        # Check output shape
        self.assertEqual(output.shape, input_data.shape)
        
        # Check output range (-1, 1)
        self.assertTrue(np.all(output > -1))
        self.assertTrue(np.all(output < 1))


class TestLossFunctions(unittest.TestCase):
    """Test loss functions."""
    
    def test_mse_loss(self):
        """Test Mean Squared Error loss."""
        mse = MSE()
        y_true = np.array([[1, 2], [3, 4]])
        y_pred = np.array([[1.1, 2.1], [2.9, 4.1]])
        
        loss = mse.forward(y_true, y_pred)
        
        # Loss should be positive
        self.assertGreater(loss, 0)
        self.assertIsInstance(loss, float)
    
    def test_binary_crossentropy_loss(self):
        """Test Binary Crossentropy loss."""
        bce = BinaryCrossentropy()
        y_true = np.array([[1], [0], [1]])
        y_pred = np.array([[0.9], [0.1], [0.8]])
        
        loss = bce.forward(y_true, y_pred)
        
        # Loss should be positive
        self.assertGreater(loss, 0)
        self.assertIsInstance(loss, float)


class TestOptimizers(unittest.TestCase):
    """Test optimizers."""
    
    def test_sgd_optimizer(self):
        """Test SGD optimizer."""
        sgd = SGD(learning_rate=0.01)
        layer = DenseLayer(2, 2)
        
        # Set up gradients
        layer.grad_weights = np.array([[0.1, 0.2], [0.3, 0.4]])
        layer.grad_bias = np.array([[0.1, 0.2]])
        
        # Store original weights
        original_weights = layer.weights.copy()
        original_bias = layer.bias.copy()
        
        # Update parameters
        sgd.update(layer)
        
        # Parameters should be updated
        self.assertFalse(np.array_equal(layer.weights, original_weights))
        self.assertFalse(np.array_equal(layer.bias, original_bias))
    
    def test_adam_optimizer(self):
        """Test Adam optimizer."""
        adam = Adam(learning_rate=0.01)
        layer = DenseLayer(2, 2)
        
        # Set up gradients
        layer.grad_weights = np.array([[0.1, 0.2], [0.3, 0.4]])
        layer.grad_bias = np.array([[0.1, 0.2]])
        
        # Store original weights
        original_weights = layer.weights.copy()
        original_bias = layer.bias.copy()
        
        # Update parameters
        adam.update(layer)
        
        # Parameters should be updated
        self.assertFalse(np.array_equal(layer.weights, original_weights))
        self.assertFalse(np.array_equal(layer.bias, original_bias))


if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2)
