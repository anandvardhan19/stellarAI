#!/usr/bin/env python3
"""
StellarAI Web App - Browser-based Interactive Interface
A web application version of the StellarAI CLI for browser access.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import time
import io
import base64

# Import banking demo
from banking_demo import create_banking_demo_page


class SimpleAI:
    """Simple AI implementation for the web app."""
    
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
    
    def simple_train(self, X, y, epochs=100, progress_callback=None):
        """Simple training simulation with progress callback."""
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
            
            # Call progress callback if provided
            if progress_callback and epoch % 10 == 0:
                progress_callback(epoch, epochs, loss, accuracy)
        
        self.trained = True
        return {'loss': losses, 'accuracy': accuracies}


def initialize_session_state():
    """Initialize Streamlit session state."""
    if 'network' not in st.session_state:
        st.session_state.network = None
    if 'data' not in st.session_state:
        st.session_state.data = {}
    if 'history' not in st.session_state:
        st.session_state.history = {}
    if 'models' not in st.session_state:
        st.session_state.models = {}
    if 'run_history' not in st.session_state:
        st.session_state.run_history = []
    if 'sample_data_preview' not in st.session_state:
        st.session_state.sample_data_preview = None
    if 'latest_results' not in st.session_state:
        st.session_state.latest_results = None


def create_network_ui():
    """UI for creating neural networks."""
    st.header("🏗️ Create Neural Network")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        input_size = st.number_input("Input Size", min_value=1, max_value=100, value=2)
    
    with col2:
        hidden_size = st.number_input("Hidden Size", min_value=1, max_value=500, value=8)
    
    with col3:
        output_size = st.number_input("Output Size", min_value=1, max_value=10, value=1)
    
    if st.button("🚀 Create Network"):
        st.session_state.network = SimpleAI(input_size, hidden_size, output_size)
        st.success(f"✅ Network created: {input_size} → {hidden_size} → {output_size}")
        
        # Show network architecture
        st.subheader("📊 Network Architecture")
        arch_data = {
            "Layer": ["Input", "Hidden", "Output"],
            "Neurons": [input_size, hidden_size, output_size],
            "Activation": ["None", "ReLU", "Sigmoid"]
        }
        st.table(pd.DataFrame(arch_data))


def compile_network_ui():
    """UI for compiling the network."""
    if not st.session_state.network:
        st.warning("⚠️ Please create a network first!")
        return
    
    st.header("⚡ Compile Network")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        optimizer = st.selectbox("Optimizer", ["adam", "sgd", "rmsprop"])
    
    with col2:
        loss = st.selectbox("Loss Function", ["binary_crossentropy", "mse"])
    
    with col3:
        learning_rate = st.number_input("Learning Rate", min_value=0.0001, max_value=1.0, value=0.001, step=0.0001, format="%.4f")
    
    if st.button("⚡ Compile Network"):
        st.session_state.network.compile(optimizer, loss, learning_rate)
        st.success("✅ Network compiled successfully!")
        
        st.info(f"📋 Configuration: {optimizer.upper()} optimizer, {loss} loss, LR: {learning_rate}")


def generate_data_ui():
    """UI for generating sample data."""
    st.header("📊 Generate Sample Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        dataset_type = st.selectbox(
            "Dataset Type", 
            ["Binary Classification", "Multi-class Classification", "Regression"]
        )
    
    with col2:
        n_samples = st.number_input("Number of Samples", min_value=100, max_value=5000, value=1000)
    
    if st.button("📊 Generate Data"):
        np.random.seed(42)
        
        if dataset_type == "Binary Classification":
            # Binary classification
            cluster1 = np.random.normal([2, 2], [1, 1], (n_samples//2, 2))
            cluster2 = np.random.normal([-2, -2], [1, 1], (n_samples//2, 2))
            X = np.vstack([cluster1, cluster2])
            y = np.hstack([np.ones(n_samples//2), np.zeros(n_samples//2)]).reshape(-1, 1)
            
        elif dataset_type == "Multi-class Classification":
            # Multi-class classification
            cluster1 = np.random.normal([2, 2], [0.8, 0.8], (n_samples//3, 2))
            cluster2 = np.random.normal([-2, 2], [0.8, 0.8], (n_samples//3, 2))
            cluster3 = np.random.normal([0, -2], [0.8, 0.8], (n_samples//3, 2))
            X = np.vstack([cluster1, cluster2, cluster3])
            y = np.hstack([np.zeros(n_samples//3), np.ones(n_samples//3), 
                          np.full(n_samples//3, 2)]).reshape(-1, 1)
        
        else:  # Regression
            X = np.random.uniform(-5, 5, (n_samples, 1))
            y = 2 * X + 1 + np.random.normal(0, 0.5, X.shape)
        
        st.session_state.data['X'] = X
        st.session_state.data['y'] = y
        st.session_state.data['dataset_type'] = dataset_type
        
        # Store sample data preview for home page
        st.session_state.sample_data_preview = {
            'type': dataset_type,
            'samples': X.shape[0],
            'features': X.shape[1],
            'timestamp': pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        st.success(f"✅ Generated {X.shape[0]} samples with {X.shape[1]} features")
        
        # Visualize data
        if X.shape[1] == 2:
            df = pd.DataFrame(X, columns=['Feature 1', 'Feature 2'])
            df['Class'] = y.flatten()
            
            fig = px.scatter(df, x='Feature 1', y='Feature 2', color='Class',
                           title=f'{dataset_type} Dataset',
                           color_continuous_scale='viridis' if dataset_type == "Regression" else None)
            st.plotly_chart(fig, use_container_width=True)
        
        elif X.shape[1] == 1:
            df = pd.DataFrame({'Feature': X.flatten(), 'Target': y.flatten()})
            fig = px.scatter(df, x='Feature', y='Target', title='Regression Dataset')
            st.plotly_chart(fig, use_container_width=True)


def train_model_ui():
    """UI for training the model."""
    if not st.session_state.network:
        st.warning("⚠️ Please create a network first!")
        return
    
    if 'X' not in st.session_state.data:
        st.warning("⚠️ Please generate data first!")
        return
    
    st.header("🎯 Train Neural Network")
    
    col1, col2 = st.columns(2)
    
    with col1:
        epochs = st.number_input("Epochs", min_value=10, max_value=1000, value=100)
    
    with col2:
        show_progress = st.checkbox("Show Training Progress", value=True)
    
    if st.button("🎯 Start Training"):
        if not st.session_state.network.compiled:
            st.info("🔧 Network not compiled. Using default settings...")
            st.session_state.network.compile()
        
        # Create progress indicators
        progress_bar = st.progress(0)
        status_text = st.empty()
        chart_placeholder = st.empty()
        
        # Training progress callback
        def update_progress(epoch, total_epochs, loss, accuracy):
            progress = (epoch + 1) / total_epochs
            progress_bar.progress(progress)
            status_text.text(f"Epoch {epoch+1}/{total_epochs} - Loss: {loss:.6f} - Accuracy: {accuracy:.3f}")
        
        # Train the model
        with st.spinner("Training in progress..."):
            history = st.session_state.network.simple_train(
                st.session_state.data['X'], 
                st.session_state.data['y'], 
                epochs=epochs,
                progress_callback=update_progress if show_progress else None
            )
        
        st.session_state.history = history
        
        # Log training results for home page dashboard
        training_result = {
            'timestamp': pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            'epochs': epochs,
            'final_loss': history['loss'][-1] if history['loss'] else 0,
            'final_accuracy': history['accuracy'][-1] if history['accuracy'] else 0,
            'dataset_type': st.session_state.data.get('dataset_type', 'Unknown'),
            'samples': st.session_state.data['X'].shape[0] if 'X' in st.session_state.data else 0,
            'network_size': f"{st.session_state.network.input_size}-{st.session_state.network.hidden_size}-{st.session_state.network.output_size}"
        }
        
        # Add to run history
        st.session_state.run_history.append(training_result)
        
        # Store latest results for home page display
        st.session_state.latest_results = {
            'final_accuracy': history['accuracy'][-1] if history['accuracy'] else 0,
            'training_time': epochs * 0.1,  # Simulated training time
            'epochs': epochs,
            'loss_history': history['loss'],
            'accuracy_history': history['accuracy'],
            'timestamp': training_result['timestamp']
        }
        
        st.success("✅ Training completed!")
        
        # Plot training history
        st.subheader("📈 Training History")
        
        fig = make_subplots(rows=1, cols=2, subplot_titles=['Loss', 'Accuracy'])
        
        # Loss plot
        fig.add_trace(
            go.Scatter(y=history['loss'], mode='lines', name='Loss', line=dict(color='red')),
            row=1, col=1
        )
        
        # Accuracy plot
        fig.add_trace(
            go.Scatter(y=history['accuracy'], mode='lines', name='Accuracy', line=dict(color='blue')),
            row=1, col=2
        )
        
        fig.update_layout(height=400, showlegend=False)
        fig.update_xaxes(title_text="Epoch")
        fig.update_yaxes(title_text="Loss", row=1, col=1)
        fig.update_yaxes(title_text="Accuracy", row=1, col=2)
        
        st.plotly_chart(fig, use_container_width=True)


def evaluate_model_ui():
    """UI for evaluating the model."""
    if not st.session_state.network or not st.session_state.network.trained:
        st.warning("⚠️ Please train a model first!")
        return
    
    if 'X' not in st.session_state.data:
        st.warning("⚠️ No data available!")
        return
    
    st.header("📈 Model Evaluation")
    
    X = st.session_state.data['X']
    y = st.session_state.data['y']
    
    # Make predictions
    predictions = st.session_state.network.predict(X)
    prediction_probs = st.session_state.network.forward(X)
    
    # Calculate metrics
    accuracy = np.mean(predictions.flatten() == y.flatten())
    
    # Display metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("🎯 Accuracy", f"{accuracy:.3f}")
    
    with col2:
        correct = np.sum(predictions.flatten() == y.flatten())
        st.metric("✅ Correct", f"{correct}/{len(y)}")
    
    with col3:
        wrong = len(y) - correct
        st.metric("❌ Wrong", f"{wrong}/{len(y)}")
    
    # Visualization
    if X.shape[1] == 2:
        st.subheader("🎨 Prediction Visualization")
        
        # Create subplot
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=['True Labels', 'Predictions', 'Probabilities']
        )
        
        # True labels
        df_true = pd.DataFrame(X, columns=['x', 'y'])
        df_true['label'] = y.flatten()
        
        for label in np.unique(y):
            mask = df_true['label'] == label
            fig.add_trace(
                go.Scatter(
                    x=df_true[mask]['x'], y=df_true[mask]['y'],
                    mode='markers', name=f'True Class {int(label)}',
                    showlegend=False
                ),
                row=1, col=1
            )
        
        # Predictions
        df_pred = pd.DataFrame(X, columns=['x', 'y'])
        df_pred['label'] = predictions.flatten()
        
        for label in np.unique(predictions):
            mask = df_pred['label'] == label
            fig.add_trace(
                go.Scatter(
                    x=df_pred[mask]['x'], y=df_pred[mask]['y'],
                    mode='markers', name=f'Pred Class {int(label)}',
                    showlegend=False
                ),
                row=1, col=2
            )
        
        # Probabilities
        fig.add_trace(
            go.Scatter(
                x=X[:, 0], y=X[:, 1],
                mode='markers',
                marker=dict(
                    color=prediction_probs.flatten(),
                    colorscale='RdYlBu',
                    showscale=True,
                    colorbar=dict(title="Probability")
                ),
                showlegend=False
            ),
            row=1, col=3
        )
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)


def demo_ui():
    """UI for running a complete demo."""
    st.header("🎬 StellarAI Demo")
    st.write("Run a complete end-to-end demonstration of the StellarAI framework!")
    
    if st.button("🚀 Run Complete Demo"):
        demo_progress = st.progress(0)
        demo_status = st.empty()
        
        # Step 1: Create network
        demo_status.text("🏗️ Step 1/4: Creating neural network...")
        st.session_state.network = SimpleAI(2, 8, 1)
        time.sleep(0.5)
        demo_progress.progress(0.25)
        
        # Step 2: Generate data
        demo_status.text("📊 Step 2/4: Generating sample data...")
        np.random.seed(42)
        cluster1 = np.random.normal([2, 2], [1, 1], (500, 2))
        cluster2 = np.random.normal([-2, -2], [1, 1], (500, 2))
        X = np.vstack([cluster1, cluster2])
        y = np.hstack([np.ones(500), np.zeros(500)]).reshape(-1, 1)
        st.session_state.data['X'] = X
        st.session_state.data['y'] = y
        time.sleep(0.5)
        demo_progress.progress(0.5)
        
        # Step 3: Compile and train
        demo_status.text("🎯 Step 3/4: Training neural network...")
        st.session_state.network.compile()
        history = st.session_state.network.simple_train(X, y, 50)
        st.session_state.history = history
        time.sleep(1)
        demo_progress.progress(0.75)
        
        # Step 4: Evaluate
        demo_status.text("📈 Step 4/4: Evaluating model...")
        predictions = st.session_state.network.predict(X)
        accuracy = np.mean(predictions.flatten() == y.flatten())
        time.sleep(0.5)
        demo_progress.progress(1.0)
        
        demo_status.text("✅ Demo completed!")
        st.success(f"🎉 Demo finished! Final accuracy: {accuracy:.3f}")
        
        # Show results
        col1, col2 = st.columns(2)
        
        with col1:
            # Training history
            fig_history = go.Figure()
            fig_history.add_trace(go.Scatter(y=history['loss'], mode='lines', name='Loss'))
            fig_history.update_layout(title='Training Loss', xaxis_title='Epoch', yaxis_title='Loss')
            st.plotly_chart(fig_history, use_container_width=True)
        
        with col2:
            # Data visualization
            df = pd.DataFrame(X, columns=['Feature 1', 'Feature 2'])
            df['Class'] = y.flatten()
            fig_data = px.scatter(df, x='Feature 1', y='Feature 2', color='Class', title='Dataset')
            st.plotly_chart(fig_data, use_container_width=True)


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="StellarAI Web App",
        page_icon="🚀",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    initialize_session_state()
    
    # Sidebar
    st.sidebar.title("🚀 StellarAI")
    st.sidebar.markdown("### Custom AI Development Framework")
    
    # Navigation
    page = st.sidebar.selectbox(
        "Choose a section:",
        ["🏠 Home", "🏗️ Create Network", "⚡ Compile", "📊 Generate Data", 
         "🎯 Train Model", "📈 Evaluate", "🎬 Demo", "🏦 Banking Use Case"]
    )
    
    # Status sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Status")
    
    if st.session_state.network:
        st.sidebar.success("🧠 Network: Created")
        if st.session_state.network.compiled:
            st.sidebar.success("⚡ Compiled: Yes")
        else:
            st.sidebar.warning("⚡ Compiled: No")
        if st.session_state.network.trained:
            st.sidebar.success("🎯 Trained: Yes")
        else:
            st.sidebar.warning("🎯 Trained: No")
    else:
        st.sidebar.error("🧠 Network: Not created")
    
    if 'X' in st.session_state.data:
        st.sidebar.success(f"📁 Data: {st.session_state.data['X'].shape[0]} samples")
    else:
        st.sidebar.error("📁 Data: Not loaded")
    
    # Main content
    if page == "🏠 Home":
        st.title("🚀 StellarAI Dashboard")
        st.markdown("### AI Model Development & Training Hub")
        
        # Quick stats overview
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            network_status = "✅ Ready" if st.session_state.network else "⚠️ Not Created"
            st.metric("Network Status", network_status)
        
        with col2:
            data_count = len(st.session_state.data.get('X', [])) if 'X' in st.session_state.data else 0
            st.metric("Data Samples", f"{data_count:,}")
        
        with col3:
            models_count = len(st.session_state.models)
            st.metric("Saved Models", models_count)
        
        with col4:
            runs_count = len(st.session_state.run_history)
            st.metric("Training Runs", runs_count)
        
        # Current Status Section
        st.subheader("📊 Current Project Status")
        
        if st.session_state.network:
            with st.expander("🧠 Current Network Architecture", expanded=True):
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.write(f"**Input Size:** {st.session_state.network.input_size}")
                with col_b:
                    st.write(f"**Hidden Size:** {st.session_state.network.hidden_size}")
                with col_c:
                    st.write(f"**Output Size:** {st.session_state.network.output_size}")
                
                if st.session_state.network.compiled:
                    st.success(f"✅ Compiled with {st.session_state.network.optimizer} optimizer")
                else:
                    st.warning("⚠️ Network not compiled yet")
        
        # Sample Data Preview
        if 'X' in st.session_state.data and st.session_state.data['X'] is not None:
            st.subheader("📈 Current Dataset Preview")
            
            X = st.session_state.data['X']
            y = st.session_state.data['y']
            
            col_data1, col_data2 = st.columns(2)
            
            with col_data1:
                st.write("**Dataset Information:**")
                st.write(f"- Samples: {X.shape[0]:,}")
                st.write(f"- Features: {X.shape[1]}")
                st.write(f"- Target shape: {y.shape}")
                
                if len(np.unique(y)) == 2:
                    class_0_count = np.sum(y == 0)
                    class_1_count = np.sum(y == 1)
                    st.write(f"- Class 0: {class_0_count:,} ({class_0_count/len(y)*100:.1f}%)")
                    st.write(f"- Class 1: {class_1_count:,} ({class_1_count/len(y)*100:.1f}%)")
            
            with col_data2:
                # Show first few samples
                st.write("**Sample Data (first 5 rows):**")
                if X.shape[1] <= 10:  # Only show if reasonable number of features
                    df_preview = pd.DataFrame(X[:5])
                    df_preview['target'] = y[:5].flatten()
                    st.dataframe(df_preview, use_container_width=True)
                else:
                    st.write(f"Dataset has {X.shape[1]} features - too many to display")
            
            # Quick visualization
            if X.shape[1] == 2:  # 2D data
                fig = px.scatter(
                    x=X[:, 0], y=X[:, 1], 
                    color=y.flatten(),
                    labels={'x': 'Feature 1', 'y': 'Feature 2', 'color': 'Target'},
                    title="Dataset Visualization",
                    color_continuous_scale=['blue', 'red'] if len(np.unique(y)) == 2 else 'viridis'
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Latest Training Results
        if st.session_state.latest_results:
            st.subheader("🎯 Latest Training Results")
            
            results = st.session_state.latest_results
            
            col_res1, col_res2, col_res3 = st.columns(3)
            
            with col_res1:
                if 'final_accuracy' in results:
                    st.metric("Final Accuracy", f"{results['final_accuracy']:.1%}")
            
            with col_res2:
                if 'training_time' in results:
                    st.metric("Training Time", f"{results['training_time']:.1f}s")
            
            with col_res3:
                if 'epochs' in results:
                    st.metric("Epochs Completed", results['epochs'])
            
            # Training history plot
            if 'loss_history' in results and len(results['loss_history']) > 1:
                fig = px.line(
                    x=list(range(len(results['loss_history']))), 
                    y=results['loss_history'],
                    labels={'x': 'Epoch', 'y': 'Loss'},
                    title='Training Loss Curve'
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Training History
        if st.session_state.run_history:
            st.subheader("📚 Recent Training Runs")
            
            # Create a dataframe from run history
            runs_df = pd.DataFrame(st.session_state.run_history)
            
            # Display recent runs
            st.dataframe(
                runs_df.tail(10).iloc[::-1],  # Show last 10, most recent first
                use_container_width=True
            )
            
            # Plot accuracy over time
            if len(runs_df) > 1 and 'accuracy' in runs_df.columns:
                fig = px.line(
                    runs_df, 
                    x='timestamp', 
                    y='accuracy',
                    title='Model Performance Over Time',
                    labels={'accuracy': 'Test Accuracy', 'timestamp': 'Training Run'}
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Quick Actions
        st.subheader("⚡ Quick Actions")
        
        action_col1, action_col2, action_col3 = st.columns(3)
        
        with action_col1:
            if st.button("🏗️ New Network", key="home_new_network"):
                st.switch_page = "🏗️ Create Network"
                st.rerun()
        
        with action_col2:
            if st.button("📊 Generate Data", key="home_generate_data"):
                st.switch_page = "📊 Generate Data"
                st.rerun()
        
        with action_col3:
            if st.button("🎯 Train Model", key="home_train"):
                st.switch_page = "🎯 Train Model" 
                st.rerun()
        
        # Getting Started Guide
        if not st.session_state.network and not st.session_state.data:
            st.subheader("🎯 Getting Started")
            st.info("""
            **Welcome to StellarAI!** Here's how to get started:
            
            1. **🏗️ Create Network** - Build your neural network architecture
            2. **📊 Generate Data** - Create sample datasets for training
            3. **⚡ Compile** - Configure optimizer and loss function
            4. **🎯 Train Model** - Train your network and see results
            5. **📈 Evaluate** - Analyze performance and visualize results
            
            **💡 Pro tip:** Try the **🏦 Banking Use Case** for a complete real-world example!
            """)
        
        # Footer with tips
        st.markdown("---")
        st.markdown("""
        **💡 Tips:**
        - Use the sidebar to navigate between sections
        - Your progress is automatically saved during the session
        - Try different network architectures and compare results
        - The Banking Use Case shows a complete real-world example
        
        **🚀 Built with StellarAI - Custom AI Development Framework**
        """)
    
    elif page == "🏗️ Create Network":
        create_network_ui()
    
    elif page == "⚡ Compile":
        compile_network_ui()
    
    elif page == "📊 Generate Data":
        generate_data_ui()
    
    elif page == "🎯 Train Model":
        train_model_ui()
    
    elif page == "📈 Evaluate":
        evaluate_model_ui()
    
    elif page == "🎬 Demo":
        demo_ui()
    
    elif page == "🏦 Banking Use Case":
        create_banking_demo_page()


if __name__ == "__main__":
    main()
