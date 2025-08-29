"""
Neural Network implementation.
"""

import numpy as np
from typing import List, Union, Dict, Any
from .layers import Layer, DenseLayer
from .activations import Activation
from .losses import Loss, MSE, BinaryCrossentropy, CategoricalCrossentropy
from .optimizers import Optimizer, SGD, Adam


class NeuralNetwork:
    """Main neural network class."""
    
    def __init__(self):
        """Initialize neural network."""
        self.layers = []
        self.optimizer = None
        self.loss_function = None
        self.compiled = False
        self.training_history = {
            'loss': [],
            'val_loss': [],
            'accuracy': [],
            'val_accuracy': []
        }
    
    def add_layer(self, layer: Union[Layer, Activation]):
        """
        Add a layer to the network.
        
        Parameters:
        -----------
        layer : Layer or Activation
            Layer or activation function to add
        """
        self.layers.append(layer)
    
    def compile(self, optimizer: Union[str, Optimizer] = 'sgd', 
                loss: Union[str, Loss] = 'mse',
                learning_rate: float = 0.01):
        """
        Compile the network with optimizer and loss function.
        
        Parameters:
        -----------
        optimizer : str or Optimizer
            Optimizer to use ('sgd', 'adam', or Optimizer instance)
        loss : str or Loss
            Loss function to use ('mse', 'binary_crossentropy', etc.)
        learning_rate : float
            Learning rate for training
        """
        # Set up optimizer
        if isinstance(optimizer, str):
            if optimizer.lower() == 'sgd':
                self.optimizer = SGD(learning_rate)
            elif optimizer.lower() == 'adam':
                self.optimizer = Adam(learning_rate)
            else:
                raise ValueError(f"Unknown optimizer: {optimizer}")
        else:
            self.optimizer = optimizer
        
        # Set up loss function
        if isinstance(loss, str):
            if loss.lower() in ['mse', 'mean_squared_error']:
                self.loss_function = MSE()
            elif loss.lower() in ['binary_crossentropy', 'binary']:
                self.loss_function = BinaryCrossentropy()
            elif loss.lower() in ['categorical_crossentropy', 'categorical']:
                self.loss_function = CategoricalCrossentropy()
            else:
                raise ValueError(f"Unknown loss function: {loss}")
        else:
            self.loss_function = loss
        
        self.compiled = True
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass through the network.
        
        Parameters:
        -----------
        X : np.ndarray
            Input data
            
        Returns:
        --------
        np.ndarray
            Network output
        """
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        return output
    
    def backward(self, X: np.ndarray, y: np.ndarray, predictions: np.ndarray):
        """
        Backward pass through the network.
        
        Parameters:
        -----------
        X : np.ndarray
            Input data
        y : np.ndarray
            True targets
        predictions : np.ndarray
            Network predictions
        """
        # Compute loss gradient
        grad = self.loss_function.backward(predictions, y)
        
        # Backward pass through layers (in reverse order)
        for layer in reversed(self.layers):
            if hasattr(layer, 'backward'):
                grad = layer.backward(grad)
        
        # Update parameters
        for layer in self.layers:
            if hasattr(layer, 'weights'):  # It's a trainable layer
                self.optimizer.update(layer)
    
    def train_step(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Single training step.
        
        Parameters:
        -----------
        X : np.ndarray
            Input batch
        y : np.ndarray
            Target batch
            
        Returns:
        --------
        float
            Loss value
        """
        # Forward pass
        predictions = self.forward(X)
        
        # Compute loss
        loss = self.loss_function.forward(predictions, y)
        
        # Backward pass
        self.backward(X, y, predictions)
        
        return loss
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on input data.
        
        Parameters:
        -----------
        X : np.ndarray
            Input data
            
        Returns:
        --------
        np.ndarray
            Predictions
        """
        return self.forward(X)
    
    def fit(self, X: np.ndarray, y: np.ndarray, 
            epochs: int = 100,
            batch_size: int = 32,
            validation_split: float = 0.0,
            verbose: bool = True) -> Dict[str, List[float]]:
        """
        Train the neural network.
        
        Parameters:
        -----------
        X : np.ndarray
            Training input data
        y : np.ndarray
            Training target data
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size for training
        validation_split : float
            Fraction of data to use for validation
        verbose : bool
            Whether to print training progress
            
        Returns:
        --------
        Dict[str, List[float]]
            Training history
        """
        if not self.compiled:
            raise ValueError("Model must be compiled before training")
        
        # Split data for validation if needed
        if validation_split > 0:
            val_size = int(len(X) * validation_split)
            indices = np.random.permutation(len(X))
            
            val_indices = indices[:val_size]
            train_indices = indices[val_size:]
            
            X_val, y_val = X[val_indices], y[val_indices]
            X, y = X[train_indices], y[train_indices]
        else:
            X_val, y_val = None, None
        
        n_samples = len(X)
        n_batches = (n_samples + batch_size - 1) // batch_size
        
        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            epoch_losses = []
            
            # Mini-batch training
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, n_samples)
                
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]
                
                loss = self.train_step(X_batch, y_batch)
                epoch_losses.append(loss)
            
            # Record training metrics
            avg_loss = np.mean(epoch_losses)
            self.training_history['loss'].append(avg_loss)
            
            # Validation metrics
            if X_val is not None:
                val_predictions = self.predict(X_val)
                val_loss = self.loss_function.forward(val_predictions, y_val)
                self.training_history['val_loss'].append(val_loss)
            
            # Print progress
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                msg = f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}"
                if X_val is not None:
                    msg += f" - Val Loss: {val_loss:.4f}"
                print(msg)
        
        return self.training_history
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Evaluate the model on test data.
        
        Parameters:
        -----------
        X : np.ndarray
            Test input data
        y : np.ndarray
            Test target data
            
        Returns:
        --------
        Dict[str, float]
            Evaluation metrics
        """
        predictions = self.predict(X)
        loss = self.loss_function.forward(predictions, y)
        
        # Calculate accuracy for classification tasks
        if isinstance(self.loss_function, (BinaryCrossentropy, CategoricalCrossentropy)):
            if isinstance(self.loss_function, BinaryCrossentropy):
                pred_classes = (predictions > 0.5).astype(int)
                true_classes = y.astype(int)
            else:
                pred_classes = np.argmax(predictions, axis=1)
                true_classes = np.argmax(y, axis=1) if y.ndim > 1 else y
            
            accuracy = np.mean(pred_classes == true_classes.flatten())
            return {'loss': loss, 'accuracy': accuracy}
        else:
            return {'loss': loss}
    
    def summary(self):
        """Print a summary of the network architecture."""
        print("Neural Network Summary")
        print("=" * 50)
        print(f"Total layers: {len(self.layers)}")
        
        total_params = 0
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'weights'):
                layer_params = layer.weights.size
                if hasattr(layer, 'bias') and layer.bias is not None:
                    layer_params += layer.bias.size
                total_params += layer_params
                print(f"Layer {i + 1}: {layer.__class__.__name__} "
                      f"({layer.input_size} → {layer.output_size}) "
                      f"- {layer_params:,} params")
            else:
                print(f"Layer {i + 1}: {layer.__class__.__name__}")
        
        print(f"\nTotal parameters: {total_params:,}")
        print(f"Optimizer: {self.optimizer.__class__.__name__}")
        print(f"Loss function: {self.loss_function.__class__.__name__}")
