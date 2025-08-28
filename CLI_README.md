# 🚀 StellarAI CLI - Interactive Interface

The StellarAI CLI provides a simple, prompt-based interface to interact with your custom AI framework. Build, train, and test neural networks through an intuitive command-line interface!

## 🚀 Quick Start

```bash
# Navigate to StellarAI directory
cd /Users/anandvardhan/stellarAI

# Launch the CLI
python3 simple_cli.py

# Or use the launcher
./launch_cli.sh
```

## 🎯 Available Commands

### 🔧 Network Commands
- **`create`** - Create a new neural network with custom architecture
- **`summary`** - Display network architecture and parameters
- **`compile`** - Configure optimizer, loss function, and learning rate

### 📊 Data Commands  
- **`generate`** - Create sample datasets for testing
- **`show_data`** - Visualize your data with matplotlib plots

### 🎯 Training Commands
- **`train`** - Train your neural network with customizable epochs
- **`evaluate`** - Test model performance and visualize results
- **`predict`** - Make predictions on your data

### 🔍 Utility Commands
- **`status`** - Show current network and data status
- **`demo`** - Run a complete end-to-end demonstration
- **`clear`** - Clear the terminal screen
- **`help`** - Show all available commands
- **`quit`** - Exit the CLI

## 🎬 Demo Walkthrough

Try the built-in demo to see StellarAI in action:

```
StellarAI> demo
```

This will:
1. ✅ Create a neural network (2→8→1 architecture)
2. 📊 Generate binary classification data (1000 samples)
3. 🎯 Train the network for 50 epochs
4. 📈 Display training progress and final results
5. 🎨 Show beautiful visualizations

## 💡 Interactive Workflow

### Basic Workflow
```
StellarAI> create          # Create network
StellarAI> generate        # Generate data  
StellarAI> compile         # Configure training
StellarAI> train           # Train model
StellarAI> evaluate        # Test performance
```

### Example Session
```
StellarAI> create
Input size (default: 2): 2
Hidden size (default: 8): 16  
Output size (default: 1): 1
✅ Network created: 2→16→1

StellarAI> generate
Number of samples (default: 1000): 1500
✅ Generated 1500 samples

StellarAI> show_data
✅ Data visualization displayed!

StellarAI> train
Epochs (default: 100): 200
🎯 Training network...
✅ Training completed!

StellarAI> evaluate  
📈 Model Evaluation:
✅ Accuracy: 0.847
```

## 🎨 Features

- **🎯 Interactive Experience** - Guided prompts and helpful defaults
- **📊 Real-time Visualization** - Matplotlib plots for data and results  
- **🧠 Educational Focus** - Understand AI concepts step-by-step
- **⚡ Quick Testing** - Rapid prototyping and experimentation
- **🎬 Built-in Demo** - Complete example workflow
- **💫 User-Friendly** - Clear commands and error messages

## 🛠️ Technical Details

- **Neural Network**: Custom implementation with ReLU and Sigmoid activations
- **Training**: Simplified gradient descent simulation
- **Data**: Binary classification with Gaussian clusters
- **Visualization**: Matplotlib integration for plots and graphs
- **Architecture**: Modular design for easy extension

## 🚀 Next Steps

1. **Run the demo** to see StellarAI in action
2. **Create custom networks** with different architectures  
3. **Experiment with data** generation and visualization
4. **Explore training** with various epoch settings
5. **Extend the CLI** with additional features

The CLI provides an intuitive way to explore AI concepts while learning the fundamentals of neural networks!

---
**Ready to build some AI? Launch the CLI and start experimenting!** 🚀
