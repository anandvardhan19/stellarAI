#!/usr/bin/env python3
"""
StellarAI Simple CLI - Interactive Command-Line Interface
A simple prompt-based UI to interact with basic AI functionality.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt


class SimpleAI:
    """Simple AI implementation for the CLI."""
    
    def __init__(self, input_size, hidden_size, output_size):
        """Initialize the network with random weights."""
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Initialize weights
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
        
        self.compiled = False
        self.trained = False
    
    def relu(self, x):
        """ReLU activation function."""
        return np.maximum(0, x)
    
    def sigmoid(self, x):
        """Sigmoid activation function."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def forward(self, X):
        """Forward propagation."""
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2
    
    def predict(self, X):
        """Make predictions."""
        output = self.forward(X)
        return (output > 0.5).astype(int)
    
    def compile(self, optimizer='adam', loss='binary_crossentropy', learning_rate=0.001):
        """Compile the model."""
        self.optimizer = optimizer
        self.loss = loss
        self.learning_rate = learning_rate
        self.compiled = True
    
    def simple_train(self, X, y, epochs=100):
        """Simple training simulation."""
        print(f"🎯 Simulating training for {epochs} epochs...")
        
        # Simulate training progress
        losses = []
        for epoch in range(epochs):
            # Simple gradient descent simulation
            predictions = self.forward(X)
            loss = np.mean((predictions - y) ** 2)
            losses.append(loss)
            
            # Simple weight updates (mock training)
            self.W1 -= self.learning_rate * np.random.randn(*self.W1.shape) * 0.01
            self.W2 -= self.learning_rate * np.random.randn(*self.W2.shape) * 0.01
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch}/{epochs}, Loss: {loss:.6f}")
        
        self.trained = True
        return {'loss': losses}


class StellarAICLI:
    """Interactive CLI for StellarAI framework."""
    
    def __init__(self):
        self.network = None
        self.data = {}
        self.history = {}
        self.models = {}
        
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
  summary       - Show network architecture
  compile       - Compile the network
  
📊 DATA COMMANDS:
  generate      - Generate sample dataset
  show_data     - Visualize current data
  
🎯 TRAINING COMMANDS:
  train         - Train the current network
  predict       - Make predictions
  evaluate      - Evaluate model performance
  
🔍 UTILITY COMMANDS:
  status        - Show current status
  demo          - Run a complete demo
  clear         - Clear the screen
  help          - Show this help message
  quit          - Exit the CLI
        """
        print(help_text)
    
    def display_status(self):
        """Display current status."""
        print("\n📊 CURRENT STATUS:")
        print("=" * 50)
        
        if self.network:
            print(f"🧠 Network: Created ({self.network.input_size}→{self.network.hidden_size}→{self.network.output_size})")
            print(f"⚡ Compiled: {'Yes' if self.network.compiled else 'No'}")
            print(f"🎯 Trained: {'Yes' if self.network.trained else 'No'}")
        else:
            print("🧠 Network: Not created")
        
        if 'X' in self.data and 'y' in self.data:
            print(f"📁 Data: {self.data['X'].shape[0]} samples, {self.data['X'].shape[1]} features")
        else:
            print("📁 Data: Not loaded")
        
        print(f"💾 Saved models: {len(self.models)}")
        print()
    
    def create_network(self):
        """Create a new neural network."""
        try:
            print("\n🏗️ Creating neural network...")
            input_size = int(input("Input size (default: 2): ").strip() or "2")
            hidden_size = int(input("Hidden size (default: 8): ").strip() or "8")
            output_size = int(input("Output size (default: 1): ").strip() or "1")
            
            self.network = SimpleAI(input_size, hidden_size, output_size)
            print(f"✅ Network created: {input_size}→{hidden_size}→{output_size}")
            
        except ValueError:
            print("❌ Invalid input. Please enter numbers.")
        except Exception as e:
            print(f"❌ Error creating network: {e}")
    
    def show_summary(self):
        """Show network architecture."""
        if not self.network:
            print("❌ No network created.")
            return
        
        print(f"\n🏗️ NETWORK ARCHITECTURE:")
        print("=" * 40)
        print(f"Input Layer:  {self.network.input_size} neurons")
        print(f"Hidden Layer: {self.network.hidden_size} neurons (ReLU)")
        print(f"Output Layer: {self.network.output_size} neurons (Sigmoid)")
        print(f"Total Parameters: {self.network.W1.size + self.network.b1.size + self.network.W2.size + self.network.b2.size}")
        print()
    
    def compile_network(self):
        """Compile the network."""
        if not self.network:
            print("❌ No network created.")
            return
        
        print("\n⚡ Compiling network...")
        optimizer = input("Optimizer (default: adam): ").strip() or "adam"
        loss = input("Loss function (default: binary_crossentropy): ").strip() or "binary_crossentropy"
        lr = float(input("Learning rate (default: 0.001): ").strip() or "0.001")
        
        self.network.compile(optimizer=optimizer, loss=loss, learning_rate=lr)
        print("✅ Network compiled!")
    
    def generate_data(self):
        """Generate sample data."""
        try:
            print("\n📊 Generating data...")
            n_samples = int(input("Number of samples (default: 1000): ").strip() or "1000")
            
            np.random.seed(42)
            # Binary classification data
            cluster1 = np.random.normal([2, 2], [1, 1], (n_samples//2, 2))
            cluster2 = np.random.normal([-2, -2], [1, 1], (n_samples//2, 2))
            X = np.vstack([cluster1, cluster2])
            y = np.hstack([np.ones(n_samples//2), np.zeros(n_samples//2)]).reshape(-1, 1)
            
            self.data['X'] = X
            self.data['y'] = y
            print(f"✅ Generated {X.shape[0]} samples")
            
        except ValueError:
            print("❌ Invalid input.")
        except Exception as e:
            print(f"❌ Error generating data: {e}")
    
    def show_data(self):
        """Visualize the data."""
        if 'X' not in self.data:
            print("❌ No data generated.")
            return
        
        X, y = self.data['X'], self.data['y']
        
        plt.figure(figsize=(10, 6))
        plt.scatter(X[y.flatten() == 1, 0], X[y.flatten() == 1, 1], 
                   c='blue', alpha=0.7, label='Class 1', s=50)
        plt.scatter(X[y.flatten() == 0, 0], X[y.flatten() == 0, 1], 
                   c='red', alpha=0.7, label='Class 0', s=50)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.title('Dataset Visualization')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        print("✅ Data visualization displayed!")
    
    def train_model(self):
        """Train the network."""
        if not self.network:
            print("❌ No network created.")
            return
        
        if not self.network.compiled:
            print("❌ Network not compiled. Compiling with defaults...")
            self.network.compile()
        
        if 'X' not in self.data:
            print("❌ No data generated.")
            return
        
        epochs = int(input("Epochs (default: 100): ").strip() or "100")
        
        print(f"\n🎯 Training network...")
        self.history = self.network.simple_train(self.data['X'], self.data['y'], epochs)
        
        # Plot training history
        plt.figure(figsize=(8, 5))
        plt.plot(self.history['loss'])
        plt.title('Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.show()
        
        print("✅ Training completed!")
    
    def evaluate_model(self):
        """Evaluate the model."""
        if not self.network or not self.network.trained:
            print("❌ No trained model available.")
            return
        
        if 'X' not in self.data:
            print("❌ No data available.")
            return
        
        predictions = self.network.predict(self.data['X'])
        accuracy = np.mean(predictions.flatten() == self.data['y'].flatten())
        
        print(f"\n📈 Model Evaluation:")
        print(f"✅ Accuracy: {accuracy:.3f}")
        
        # Visualize predictions
        plt.figure(figsize=(15, 5))
        
        # True labels
        plt.subplot(1, 3, 1)
        X, y = self.data['X'], self.data['y']
        plt.scatter(X[y.flatten() == 1, 0], X[y.flatten() == 1, 1], c='blue', alpha=0.7, s=50)
        plt.scatter(X[y.flatten() == 0, 0], X[y.flatten() == 0, 1], c='red', alpha=0.7, s=50)
        plt.title('True Labels')
        plt.grid(True, alpha=0.3)
        
        # Predictions
        plt.subplot(1, 3, 2)
        plt.scatter(X[predictions.flatten() == 1, 0], X[predictions.flatten() == 1, 1], c='blue', alpha=0.7, s=50)
        plt.scatter(X[predictions.flatten() == 0, 0], X[predictions.flatten() == 0, 1], c='red', alpha=0.7, s=50)
        plt.title('Predictions')
        plt.grid(True, alpha=0.3)
        
        # Probabilities
        plt.subplot(1, 3, 3)
        probs = self.network.forward(X)
        plt.scatter(X[:, 0], X[:, 1], c=probs.flatten(), cmap='RdYlBu', alpha=0.7, s=50)
        plt.colorbar(label='Probability')
        plt.title('Prediction Probabilities')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def run_demo(self):
        """Run a complete demo."""
        print("\n🎬 Running StellarAI Demo...")
        print("=" * 40)
        
        # Create network
        print("1. Creating network...")
        self.network = SimpleAI(2, 8, 1)
        
        # Generate data
        print("2. Generating data...")
        np.random.seed(42)
        cluster1 = np.random.normal([2, 2], [1, 1], (500, 2))
        cluster2 = np.random.normal([-2, -2], [1, 1], (500, 2))
        X = np.vstack([cluster1, cluster2])
        y = np.hstack([np.ones(500), np.zeros(500)]).reshape(-1, 1)
        self.data['X'], self.data['y'] = X, y
        
        # Compile and train
        print("3. Compiling and training...")
        self.network.compile()
        self.history = self.network.simple_train(X, y, 50)
        
        # Evaluate
        print("4. Evaluating...")
        predictions = self.network.predict(X)
        accuracy = np.mean(predictions.flatten() == y.flatten())
        
        print(f"\n✅ Demo completed!")
        print(f"📊 Final accuracy: {accuracy:.3f}")
        
        # Show results
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.scatter(X[y.flatten() == 1, 0], X[y.flatten() == 1, 1], c='blue', alpha=0.6, s=30)
        plt.scatter(X[y.flatten() == 0, 0], X[y.flatten() == 0, 1], c='red', alpha=0.6, s=30)
        plt.title('Original Data')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 2, 2)
        plt.plot(self.history['loss'])
        plt.title('Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 2, 3)
        plt.scatter(X[predictions.flatten() == 1, 0], X[predictions.flatten() == 1, 1], c='blue', alpha=0.6, s=30)
        plt.scatter(X[predictions.flatten() == 0, 0], X[predictions.flatten() == 0, 1], c='red', alpha=0.6, s=30)
        plt.title('Predictions')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 2, 4)
        probs = self.network.forward(X)
        plt.scatter(X[:, 0], X[:, 1], c=probs.flatten(), cmap='RdYlBu', alpha=0.6, s=30)
        plt.colorbar(label='Probability')
        plt.title('Prediction Probabilities')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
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
                
                elif command == 'summary':
                    self.show_summary()
                
                elif command == 'compile':
                    self.compile_network()
                
                elif command == 'generate':
                    self.generate_data()
                
                elif command == 'show_data':
                    self.show_data()
                
                elif command == 'train':
                    self.train_model()
                
                elif command == 'evaluate':
                    self.evaluate_model()
                
                elif command == 'demo':
                    self.run_demo()
                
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
                print(f"❌ Error: {e}")


if __name__ == "__main__":
    cli = StellarAICLI()
    cli.run()
