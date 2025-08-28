#!/usr/bin/env python3
"""
StellarAI CLI - Interactive Command-Line Interface
A simple prompt-based UI to interact with the StellarAI framework.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any
import json

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from neural_networks.network import NeuralNetwork
from neural_networks.layers import DenseLayer
from neural_networks.activations import ReLU, Sigmoid, Tanh
from utils.data_utils import normalize_data, train_test_split
from utils.metrics import accuracy_score


class StellarAICLI:
    """Interactive CLI for StellarAI framework."""
    
    def __init__(self):
        self.network = None
        self.data = {}
        self.history = {}
        self.models = {}  # Store multiple models
        
    def display_banner(self):
        """Display the StellarAI banner."""
        banner = """
╔══════════════════════════════════════════════════════════╗
║                    🚀 StellarAI CLI                     ║
║              Custom AI Development Framework             ║
║                                                          ║
║  Build neural networks and ML models from scratch!      ║
╚══════════════════════════════════════════════════════════╝
        """
        print(banner)
        print("Type 'help' for available commands or 'quit' to exit.\n")
    
    def display_help(self):
        """Display available commands."""
        help_text = """
🔧 NETWORK COMMANDS:
  create        - Create a new neural network
  add_layer     - Add a layer to the current network
  compile       - Compile the network with optimizer and loss
  summary       - Show network architecture
  
📊 DATA COMMANDS:
  generate_data - Generate sample dataset
  load_data     - Load data from file
  show_data     - Visualize current data
  split_data    - Split data into train/test sets
  
🎯 TRAINING COMMANDS:
  train         - Train the current network
  predict       - Make predictions
  evaluate      - Evaluate model performance
  
💾 MODEL COMMANDS:
  save_model    - Save current model
  load_model    - Load a saved model
  list_models   - Show available models
  
🔍 UTILITY COMMANDS:
  status        - Show current status
  clear         - Clear the screen
  help          - Show this help message
  quit          - Exit the CLI
        """
        print(help_text)
    
    def display_status(self):
        """Display current status."""
        print("\n📊 CURRENT STATUS:")
        print("=" * 50)
        
        # Network status
        if self.network:
            print(f"🧠 Network: Created ({len(self.network.layers)} layers)")
            if hasattr(self.network, 'compiled') and self.network.compiled:
                print(f"⚡ Status: Compiled")
            else:
                print(f"⏳ Status: Not compiled")
        else:
            print("🧠 Network: Not created")
        
        # Data status
        if 'X' in self.data and 'y' in self.data:
            print(f"📁 Data: Loaded ({self.data['X'].shape[0]} samples, {self.data['X'].shape[1]} features)")
        else:
            print("📁 Data: Not loaded")
        
        # Models
        print(f"💾 Saved models: {len(self.models)}")
        print()
    
    def create_network(self):
        """Create a new neural network."""
        try:
            print("\n🏗️ Creating new neural network...")
            self.network = NeuralNetwork()
            print("✅ Network created successfully!")
            print("📝 Use 'add_layer' to add layers to your network.")
        except Exception as e:
            print(f"❌ Error creating network: {e}")
    
    def add_layer(self):
        """Add a layer to the network."""
        if not self.network:
            print("❌ No network created. Use 'create' first.")
            return
        
        try:
            print("\n🔧 Available layer types:")
            print("1. Dense layer")
            print("2. ReLU activation") 
            print("3. Sigmoid activation")
            print("4. Tanh activation")
            
            choice = input("Choose layer type (1-4): ").strip()
            
            if choice == "1":
                input_size = int(input("Input size: "))
                output_size = int(input("Output size: "))
                layer = DenseLayer(input_size, output_size)
                print(f"✅ Added Dense layer ({input_size} → {output_size})")
                
            elif choice == "2":
                layer = ReLU()
                print("✅ Added ReLU activation")
                
            elif choice == "3":
                layer = Sigmoid()
                print("✅ Added Sigmoid activation")
                
            elif choice == "4":
                layer = Tanh()
                print("✅ Added Tanh activation")
                
            else:
                print("❌ Invalid choice")
                return
            
            self.network.add_layer(layer)
            
        except ValueError as e:
            print(f"❌ Invalid input: {e}")
        except Exception as e:
            print(f"❌ Error adding layer: {e}")
    
    def compile_network(self):
        """Compile the network."""
        if not self.network:
            print("❌ No network created. Use 'create' first.")
            return
        
        try:
            print("\n⚡ Compiling network...")
            print("Available optimizers: sgd, adam, rmsprop")
            print("Available losses: mse, binary_crossentropy")
            
            optimizer = input("Choose optimizer (default: adam): ").strip() or "adam"
            loss = input("Choose loss function (default: binary_crossentropy): ").strip() or "binary_crossentropy"
            learning_rate = float(input("Learning rate (default: 0.001): ").strip() or "0.001")
            
            self.network.compile(optimizer=optimizer, loss=loss, learning_rate=learning_rate)
            print("✅ Network compiled successfully!")
            
        except Exception as e:
            print(f"❌ Error compiling network: {e}")
    
    def show_summary(self):
        """Show network architecture."""
        if not self.network:
            print("❌ No network created.")
            return
        
        print("\n🏗️ NETWORK ARCHITECTURE:")
        print("=" * 40)
        for i, layer in enumerate(self.network.layers):
            layer_type = type(layer).__name__
            if hasattr(layer, 'input_size') and hasattr(layer, 'output_size'):
                print(f"Layer {i+1}: {layer_type} ({layer.input_size} → {layer.output_size})")
            else:
                print(f"Layer {i+1}: {layer_type}")
        print()
    
    def generate_data(self):
        """Generate sample data."""
        try:
            print("\n📊 Generating sample data...")
            print("Available datasets:")
            print("1. Binary classification (2D)")
            print("2. Multi-class classification (2D)")
            print("3. Regression (1D)")
            
            choice = input("Choose dataset (1-3): ").strip()
            n_samples = int(input("Number of samples (default: 1000): ").strip() or "1000")
            
            np.random.seed(42)
            
            if choice == "1":
                # Binary classification
                cluster1 = np.random.normal([2, 2], [1, 1], (n_samples//2, 2))
                cluster2 = np.random.normal([-2, -2], [1, 1], (n_samples//2, 2))
                X = np.vstack([cluster1, cluster2])
                y = np.hstack([np.ones(n_samples//2), np.zeros(n_samples//2)]).reshape(-1, 1)
                
            elif choice == "2":
                # Multi-class classification  
                cluster1 = np.random.normal([2, 2], [0.8, 0.8], (n_samples//3, 2))
                cluster2 = np.random.normal([-2, 2], [0.8, 0.8], (n_samples//3, 2))
                cluster3 = np.random.normal([0, -2], [0.8, 0.8], (n_samples//3, 2))
                X = np.vstack([cluster1, cluster2, cluster3])
                y = np.hstack([np.zeros(n_samples//3), np.ones(n_samples//3), 
                              np.full(n_samples//3, 2)]).reshape(-1, 1)
                
            elif choice == "3":
                # Regression
                X = np.random.uniform(-5, 5, (n_samples, 1))
                y = 2 * X + 1 + np.random.normal(0, 0.5, X.shape)
                
            else:
                print("❌ Invalid choice")
                return
            
            self.data['X'] = X
            self.data['y'] = y
            print(f"✅ Generated {X.shape[0]} samples with {X.shape[1]} features")
            
        except Exception as e:
            print(f"❌ Error generating data: {e}")
    
    def show_data(self):
        """Visualize the data."""
        if 'X' not in self.data or 'y' not in self.data:
            print("❌ No data loaded. Use 'generate_data' first.")
            return
        
        try:
            X, y = self.data['X'], self.data['y']
            
            if X.shape[1] == 1:
                # 1D data (regression)
                plt.figure(figsize=(10, 6))
                plt.scatter(X, y, alpha=0.6)
                plt.xlabel('Feature')
                plt.ylabel('Target')
                plt.title('Dataset Visualization')
                plt.grid(True, alpha=0.3)
                
            elif X.shape[1] == 2:
                # 2D data (classification)
                plt.figure(figsize=(10, 6))
                unique_labels = np.unique(y)
                colors = ['red', 'blue', 'green', 'orange', 'purple']
                
                for i, label in enumerate(unique_labels):
                    mask = y.flatten() == label
                    plt.scatter(X[mask, 0], X[mask, 1], 
                              c=colors[i % len(colors)], alpha=0.6, 
                              label=f'Class {int(label)}')
                
                plt.xlabel('Feature 1')
                plt.ylabel('Feature 2')
                plt.title('Dataset Visualization')
                plt.legend()
                plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            print("✅ Data visualization displayed!")
            
        except Exception as e:
            print(f"❌ Error visualizing data: {e}")
    
    def train_model(self):
        """Train the neural network."""
        if not self.network:
            print("❌ No network created.")
            return
        
        if 'X' not in self.data or 'y' not in self.data:
            print("❌ No data loaded.")
            return
        
        try:
            print("\n🎯 Training neural network...")
            
            epochs = int(input("Number of epochs (default: 100): ").strip() or "100")
            batch_size = int(input("Batch size (default: 32): ").strip() or "32")
            
            # Split data if not already done
            if 'X_train' not in self.data:
                print("📊 Splitting data...")
                X_train, X_test, y_train, y_test = train_test_split(
                    self.data['X'], self.data['y'], test_size=0.2
                )
                self.data.update({
                    'X_train': X_train, 'X_test': X_test,
                    'y_train': y_train, 'y_test': y_test
                })
            
            # Train the network
            history = self.network.fit(
                self.data['X_train'], self.data['y_train'],
                epochs=epochs, batch_size=batch_size,
                validation_split=0.2, verbose=True
            )
            
            self.history = history
            print("✅ Training completed!")
            
            # Show training results
            if 'loss' in history:
                plt.figure(figsize=(12, 4))
                
                plt.subplot(1, 2, 1)
                plt.plot(history['loss'], label='Training Loss')
                if 'val_loss' in history:
                    plt.plot(history['val_loss'], label='Validation Loss')
                plt.title('Training Loss')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                if 'accuracy' in history:
                    plt.subplot(1, 2, 2)
                    plt.plot(history['accuracy'], label='Training Accuracy')
                    if 'val_accuracy' in history:
                        plt.plot(history['val_accuracy'], label='Validation Accuracy')
                    plt.title('Training Accuracy')
                    plt.xlabel('Epoch')
                    plt.ylabel('Accuracy')
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.show()
            
        except Exception as e:
            print(f"❌ Error training model: {e}")
    
    def evaluate_model(self):
        """Evaluate the model."""
        if not self.network or 'X_test' not in self.data:
            print("❌ No trained model or test data available.")
            return
        
        try:
            print("\n📈 Evaluating model...")
            
            predictions = self.network.predict(self.data['X_test'])
            
            if self.data['y_test'].shape[1] == 1 and len(np.unique(self.data['y_test'])) == 2:
                # Binary classification
                predictions_binary = (predictions > 0.5).astype(int)
                accuracy = accuracy_score(self.data['y_test'], predictions_binary)
                print(f"✅ Test Accuracy: {accuracy:.3f}")
                
                # Show confusion matrix-like info
                correct = np.sum(predictions_binary == self.data['y_test'])
                total = len(self.data['y_test'])
                print(f"📊 Correct predictions: {correct}/{total}")
                
            else:
                # Regression or multi-class
                mse = np.mean((predictions - self.data['y_test'])**2)
                print(f"✅ Mean Squared Error: {mse:.6f}")
            
        except Exception as e:
            print(f"❌ Error evaluating model: {e}")
    
    def save_model(self):
        """Save the current model."""
        if not self.network:
            print("❌ No model to save.")
            return
        
        try:
            name = input("Model name: ").strip()
            if not name:
                print("❌ Please provide a model name.")
                return
            
            self.models[name] = {
                'network': self.network,
                'history': self.history.copy() if self.history else {}
            }
            print(f"✅ Model '{name}' saved!")
            
        except Exception as e:
            print(f"❌ Error saving model: {e}")
    
    def list_models(self):
        """List saved models."""
        if not self.models:
            print("📂 No saved models.")
            return
        
        print("\n💾 SAVED MODELS:")
        print("=" * 30)
        for name in self.models:
            print(f"📁 {name}")
        print()
    
    def run(self):
        """Run the CLI interface."""
        self.display_banner()
        
        while True:
            try:
                command = input("StellarAI> ").strip().lower()
                
                if command in ['quit', 'exit', 'q']:
                    print("\n👋 Thanks for using StellarAI! Goodbye!")
                    break
                
                elif command == 'help':
                    self.display_help()
                
                elif command == 'status':
                    self.display_status()
                
                elif command == 'clear':
                    os.system('clear' if os.name == 'posix' else 'cls')
                    self.display_banner()
                
                elif command == 'create':
                    self.create_network()
                
                elif command == 'add_layer':
                    self.add_layer()
                
                elif command == 'compile':
                    self.compile_network()
                
                elif command == 'summary':
                    self.show_summary()
                
                elif command == 'generate_data':
                    self.generate_data()
                
                elif command == 'show_data':
                    self.show_data()
                
                elif command == 'train':
                    self.train_model()
                
                elif command == 'evaluate':
                    self.evaluate_model()
                
                elif command == 'save_model':
                    self.save_model()
                
                elif command == 'list_models':
                    self.list_models()
                
                elif command == '':
                    continue
                
                else:
                    print(f"❌ Unknown command: '{command}'. Type 'help' for available commands.")
            
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except EOFError:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Unexpected error: {e}")


if __name__ == "__main__":
    cli = StellarAICLI()
    cli.run()
