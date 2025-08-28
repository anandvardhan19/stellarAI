# StellarAI - Custom AI Development Framework

A comprehensive framework for building neural networks and machine learning models from scratch, focusing on understanding the fundamentals of AI/ML.

## 🎯 Project Overview

StellarAI is designed to provide educational and practical implementations of AI algorithms from first principles. Rather than relying on high-level APIs, this project builds neural networks, optimization algorithms, and data processing pipelines using fundamental mathematical operations.

## 🚀 Features

- **Custom Neural Networks**: Build neural networks from scratch using NumPy
- **Multiple Architectures**: Support for feedforward, convolutional, and recurrent networks
- **Educational Focus**: Well-documented code with mathematical explanations
- **Modular Design**: Reusable components for different AI model types
- **Comprehensive Testing**: Unit tests for all components
- **Jupyter Tutorials**: Interactive notebooks explaining concepts
- **🚀 Interactive CLI**: User-friendly command-line interface for beginners

## 📁 Project Structure

```
stellarAI/
├── src/
│   ├── neural_networks/     # Neural network implementations
│   ├── algorithms/          # ML algorithms and optimizers
│   ├── utils/              # Utility functions and data processing
│   └── data/               # Data loaders and preprocessors
├── notebooks/              # Jupyter tutorials and experiments
├── tests/                  # Unit tests
├── examples/              # Example implementations
├── simple_cli.py           # 🚀 Interactive CLI interface
├── CLI_README.md           # CLI documentation
└── docs/                  # Documentation
```

## 🔧 Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd stellarAI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install -r requirements-dev.txt
```

## 🏃‍♂️ Quick Start

### 🚀 Interactive CLI (Recommended for Beginners)

```bash
# Launch the interactive CLI
python3 simple_cli.py

# Follow the prompts to create, train, and test neural networks!
StellarAI> demo    # Run a complete demonstration
StellarAI> help    # See all available commands
```

### 💻 Python API

```python
from src.neural_networks.network import NeuralNetwork
from src.neural_networks.layers import DenseLayer
from src.neural_networks.activations import ReLU, Sigmoid

# Create a simple neural network
network = NeuralNetwork()
network.add_layer(DenseLayer(784, 128))
network.add_layer(ReLU())
network.add_layer(DenseLayer(128, 64))
network.add_layer(ReLU())
network.add_layer(DenseLayer(64, 10))
network.add_layer(Sigmoid())

# Train the network
network.compile(optimizer='sgd', loss='mse')
network.fit(X_train, y_train, epochs=100)
```

## 📚 Key Components

### Neural Networks
- **Layers**: Dense, Convolutional, LSTM
- **Activations**: ReLU, Sigmoid, Tanh, Softmax
- **Optimizers**: SGD, Adam, RMSprop
- **Loss Functions**: MSE, Cross-entropy, Huber

### Machine Learning Algorithms
- **Supervised Learning**: Linear/Logistic Regression, SVM, Decision Trees
- **Unsupervised Learning**: K-Means, PCA, Autoencoders
- **Reinforcement Learning**: Q-Learning, Policy Gradients

### Data Processing
- **Preprocessing**: Normalization, feature scaling, data augmentation
- **Utilities**: Visualization, metrics, model evaluation

## 🧪 Running Tests

```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_neural_networks.py

# Run with coverage
python -m pytest tests/ --cov=src/
```

## 📖 Documentation

Visit the `notebooks/` directory for interactive tutorials:
- `01_neural_networks_basics.ipynb` - Introduction to neural networks
- `02_backpropagation.ipynb` - Understanding backpropagation
- `03_optimization_algorithms.ipynb` - Optimizers deep dive
- `04_advanced_architectures.ipynb` - CNNs and RNNs

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Inspired by educational AI resources and research papers
- Built for learning and understanding AI fundamentals
- Community contributions welcome!
