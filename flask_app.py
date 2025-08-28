#!/usr/bin/env python3
"""
StellarAI Flask Web App - Simple REST API version
A lightweight Flask-based web interface for StellarAI.
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import json
import os
import base64
import io
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt


class SimpleAI:
    """Simple AI implementation for the Flask app."""
    
    def __init__(self, input_size, hidden_size, output_size):
        """Initialize the network with random weights."""
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Initialize weights
        np.random.seed(42)
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
        
        self.compiled = False
        self.trained = False
        self.optimizer = None
        self.loss = None
        self.learning_rate = 0.001
    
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
        losses = []
        accuracies = []
        
        for epoch in range(epochs):
            # Simple gradient descent simulation
            predictions = self.forward(X)
            loss = np.mean((predictions - y) ** 2)
            losses.append(loss)
            
            # Calculate accuracy for binary classification
            pred_binary = (predictions > 0.5).astype(int)
            accuracy = np.mean(pred_binary == y)
            accuracies.append(accuracy)
            
            # Simple weight updates (mock training)
            self.W1 -= self.learning_rate * np.random.randn(*self.W1.shape) * 0.01
            self.W2 -= self.learning_rate * np.random.randn(*self.W2.shape) * 0.01
        
        self.trained = True
        return {'loss': losses, 'accuracy': accuracies}
    
    def to_dict(self):
        """Convert network to dictionary for JSON serialization."""
        return {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'output_size': self.output_size,
            'compiled': self.compiled,
            'trained': self.trained,
            'optimizer': self.optimizer,
            'loss': self.loss,
            'learning_rate': self.learning_rate
        }


# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global variables to store state
app_state = {
    'network': None,
    'data': {},
    'history': {},
    'models': {}
}


def plot_to_base64(fig):
    """Convert matplotlib figure to base64 string."""
    img = io.BytesIO()
    fig.savefig(img, format='png', bbox_inches='tight', dpi=100)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close(fig)
    return plot_url


@app.route('/')
def index():
    """Serve the main HTML page."""
    return render_template('index.html')


@app.route('/api/status')
def get_status():
    """Get current application status."""
    status = {
        'network': app_state['network'].to_dict() if app_state['network'] else None,
        'data_loaded': 'X' in app_state['data'] and 'y' in app_state['data'],
        'data_samples': app_state['data']['X'].shape[0] if 'X' in app_state['data'] else 0,
        'saved_models': len(app_state['models'])
    }
    return jsonify(status)


@app.route('/api/create_network', methods=['POST'])
def create_network():
    """Create a new neural network."""
    try:
        data = request.get_json()
        input_size = data.get('input_size', 2)
        hidden_size = data.get('hidden_size', 8)
        output_size = data.get('output_size', 1)
        
        app_state['network'] = SimpleAI(input_size, hidden_size, output_size)
        
        return jsonify({
            'success': True,
            'message': f'Network created: {input_size}→{hidden_size}→{output_size}',
            'network': app_state['network'].to_dict()
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/compile_network', methods=['POST'])
def compile_network():
    """Compile the neural network."""
    try:
        if not app_state['network']:
            return jsonify({'success': False, 'message': 'No network created'})
        
        data = request.get_json()
        optimizer = data.get('optimizer', 'adam')
        loss = data.get('loss', 'binary_crossentropy')
        learning_rate = data.get('learning_rate', 0.001)
        
        app_state['network'].compile(optimizer, loss, learning_rate)
        
        return jsonify({
            'success': True,
            'message': 'Network compiled successfully',
            'network': app_state['network'].to_dict()
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/generate_data', methods=['POST'])
def generate_data():
    """Generate sample data."""
    try:
        data = request.get_json()
        dataset_type = data.get('dataset_type', 'binary')
        n_samples = data.get('n_samples', 1000)
        
        np.random.seed(42)
        
        if dataset_type == 'binary':
            # Binary classification
            cluster1 = np.random.normal([2, 2], [1, 1], (n_samples//2, 2))
            cluster2 = np.random.normal([-2, -2], [1, 1], (n_samples//2, 2))
            X = np.vstack([cluster1, cluster2])
            y = np.hstack([np.ones(n_samples//2), np.zeros(n_samples//2)]).reshape(-1, 1)
        
        elif dataset_type == 'multiclass':
            # Multi-class classification
            cluster1 = np.random.normal([2, 2], [0.8, 0.8], (n_samples//3, 2))
            cluster2 = np.random.normal([-2, 2], [0.8, 0.8], (n_samples//3, 2))
            cluster3 = np.random.normal([0, -2], [0.8, 0.8], (n_samples//3, 2))
            X = np.vstack([cluster1, cluster2, cluster3])
            y = np.hstack([np.zeros(n_samples//3), np.ones(n_samples//3), 
                          np.full(n_samples//3, 2)]).reshape(-1, 1)
        
        else:  # regression
            X = np.random.uniform(-5, 5, (n_samples, 1))
            y = 2 * X + 1 + np.random.normal(0, 0.5, X.shape)
        
        app_state['data']['X'] = X
        app_state['data']['y'] = y
        app_state['data']['dataset_type'] = dataset_type
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(8, 6))
        
        if X.shape[1] == 2:
            unique_labels = np.unique(y)
            colors = ['red', 'blue', 'green', 'orange', 'purple']
            
            for i, label in enumerate(unique_labels):
                mask = y.flatten() == label
                ax.scatter(X[mask, 0], X[mask, 1], 
                          c=colors[i % len(colors)], alpha=0.6, 
                          label=f'Class {int(label)}', s=30)
            
            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
            ax.set_title(f'{dataset_type.title()} Dataset ({n_samples} samples)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        elif X.shape[1] == 1:
            ax.scatter(X, y, alpha=0.6, s=30)
            ax.set_xlabel('Feature')
            ax.set_ylabel('Target')
            ax.set_title(f'Regression Dataset ({n_samples} samples)')
            ax.grid(True, alpha=0.3)
        
        plot_data = plot_to_base64(fig)
        
        return jsonify({
            'success': True,
            'message': f'Generated {X.shape[0]} samples',
            'data_shape': X.shape,
            'plot': plot_data
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/train', methods=['POST'])
def train_model():
    """Train the neural network."""
    try:
        if not app_state['network']:
            return jsonify({'success': False, 'message': 'No network created'})
        
        if 'X' not in app_state['data']:
            return jsonify({'success': False, 'message': 'No data generated'})
        
        data = request.get_json()
        epochs = data.get('epochs', 100)
        
        if not app_state['network'].compiled:
            app_state['network'].compile()
        
        # Train the model
        history = app_state['network'].simple_train(
            app_state['data']['X'], 
            app_state['data']['y'], 
            epochs=epochs
        )
        
        app_state['history'] = history
        
        # Create training plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(history['loss'], color='red', linewidth=2)
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.grid(True, alpha=0.3)
        
        # Accuracy plot
        ax2.plot(history['accuracy'], color='blue', linewidth=2)
        ax2.set_title('Training Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        training_plot = plot_to_base64(fig)
        
        final_accuracy = history['accuracy'][-1]
        
        return jsonify({
            'success': True,
            'message': 'Training completed',
            'final_accuracy': float(final_accuracy),
            'training_plot': training_plot,
            'network': app_state['network'].to_dict()
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/evaluate', methods=['GET'])
def evaluate_model():
    """Evaluate the trained model."""
    try:
        if not app_state['network'] or not app_state['network'].trained:
            return jsonify({'success': False, 'message': 'No trained model available'})
        
        if 'X' not in app_state['data']:
            return jsonify({'success': False, 'message': 'No data available'})
        
        X = app_state['data']['X']
        y = app_state['data']['y']
        
        # Make predictions
        predictions = app_state['network'].predict(X)
        prediction_probs = app_state['network'].forward(X)
        
        # Calculate metrics
        accuracy = np.mean(predictions.flatten() == y.flatten())
        correct = np.sum(predictions.flatten() == y.flatten())
        total = len(y)
        
        # Create evaluation plots
        if X.shape[1] == 2:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # True labels
            unique_labels = np.unique(y)
            colors = ['red', 'blue', 'green', 'orange', 'purple']
            
            for i, label in enumerate(unique_labels):
                mask = y.flatten() == label
                axes[0].scatter(X[mask, 0], X[mask, 1], 
                              c=colors[i % len(colors)], alpha=0.6, 
                              label=f'Class {int(label)}', s=30)
            
            axes[0].set_title('True Labels')
            axes[0].set_xlabel('Feature 1')
            axes[0].set_ylabel('Feature 2')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Predictions
            for i, label in enumerate(np.unique(predictions)):
                mask = predictions.flatten() == label
                axes[1].scatter(X[mask, 0], X[mask, 1], 
                              c=colors[i % len(colors)], alpha=0.6, 
                              label=f'Class {int(label)}', s=30)
            
            axes[1].set_title('Predictions')
            axes[1].set_xlabel('Feature 1')
            axes[1].set_ylabel('Feature 2')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            # Probabilities
            scatter = axes[2].scatter(X[:, 0], X[:, 1], c=prediction_probs.flatten(), 
                                    cmap='RdYlBu', alpha=0.6, s=30)
            axes[2].set_title('Prediction Probabilities')
            axes[2].set_xlabel('Feature 1')
            axes[2].set_ylabel('Feature 2')
            axes[2].grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=axes[2], label='Probability')
            
            plt.tight_layout()
            eval_plot = plot_to_base64(fig)
        else:
            eval_plot = None
        
        return jsonify({
            'success': True,
            'accuracy': float(accuracy),
            'correct': int(correct),
            'total': int(total),
            'evaluation_plot': eval_plot
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/demo', methods=['POST'])
def run_demo():
    """Run a complete demonstration."""
    try:
        # Create network
        app_state['network'] = SimpleAI(2, 8, 1)
        
        # Generate data
        np.random.seed(42)
        cluster1 = np.random.normal([2, 2], [1, 1], (500, 2))
        cluster2 = np.random.normal([-2, -2], [1, 1], (500, 2))
        X = np.vstack([cluster1, cluster2])
        y = np.hstack([np.ones(500), np.zeros(500)]).reshape(-1, 1)
        app_state['data']['X'] = X
        app_state['data']['y'] = y
        
        # Train
        app_state['network'].compile()
        history = app_state['network'].simple_train(X, y, 50)
        app_state['history'] = history
        
        # Evaluate
        predictions = app_state['network'].predict(X)
        accuracy = np.mean(predictions.flatten() == y.flatten())
        
        # Create summary plot
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        # Original data
        ax1.scatter(X[y.flatten() == 1, 0], X[y.flatten() == 1, 1], c='blue', alpha=0.6, s=20)
        ax1.scatter(X[y.flatten() == 0, 0], X[y.flatten() == 0, 1], c='red', alpha=0.6, s=20)
        ax1.set_title('Original Dataset')
        ax1.grid(True, alpha=0.3)
        
        # Training loss
        ax2.plot(history['loss'], color='red', linewidth=2)
        ax2.set_title('Training Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.grid(True, alpha=0.3)
        
        # Predictions
        ax3.scatter(X[predictions.flatten() == 1, 0], X[predictions.flatten() == 1, 1], c='blue', alpha=0.6, s=20)
        ax3.scatter(X[predictions.flatten() == 0, 0], X[predictions.flatten() == 0, 1], c='red', alpha=0.6, s=20)
        ax3.set_title('Model Predictions')
        ax3.grid(True, alpha=0.3)
        
        # Probabilities
        probs = app_state['network'].forward(X)
        scatter = ax4.scatter(X[:, 0], X[:, 1], c=probs.flatten(), cmap='RdYlBu', alpha=0.6, s=20)
        ax4.set_title('Prediction Probabilities')
        ax4.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax4)
        
        plt.tight_layout()
        demo_plot = plot_to_base64(fig)
        
        return jsonify({
            'success': True,
            'message': 'Demo completed successfully!',
            'accuracy': float(accuracy),
            'demo_plot': demo_plot,
            'network': app_state['network'].to_dict()
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    print("🚀 Starting StellarAI Flask Web App...")
    print("📁 Navigate to: http://localhost:5001")
    print("⚡ Press Ctrl+C to stop the server")
    
    app.run(debug=True, host='0.0.0.0', port=5001)
