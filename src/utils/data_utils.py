"""
Data utility functions for machine learning.
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any


def normalize_data(X: np.ndarray, 
                  stats: Optional[Dict[str, np.ndarray]] = None,
                  return_stats: bool = False) -> Tuple[np.ndarray, ...]:
    """
    Normalize data to zero mean and unit variance.
    
    Parameters:
    -----------
    X : np.ndarray
        Input data to normalize
    stats : dict, optional
        Pre-computed statistics (mean, std) for normalization
    return_stats : bool
        Whether to return normalization statistics
        
    Returns:
    --------
    np.ndarray or tuple
        Normalized data, optionally with statistics
    """
    if stats is None:
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        # Prevent division by zero
        std = np.where(std == 0, 1, std)
        stats = {'mean': mean, 'std': std}
    else:
        mean = stats['mean']
        std = stats['std']
    
    X_normalized = (X - mean) / std
    
    if return_stats:
        return X_normalized, stats
    else:
        return X_normalized


def train_test_split(X: np.ndarray, y: np.ndarray, 
                    test_size: float = 0.2, 
                    random_state: Optional[int] = None) -> Tuple[np.ndarray, ...]:
    """
    Split data into training and test sets.
    
    Parameters:
    -----------
    X : np.ndarray
        Input features
    y : np.ndarray
        Target values
    test_size : float
        Fraction of data to use for testing
    random_state : int, optional
        Random seed for reproducible results
        
    Returns:
    --------
    tuple
        X_train, X_test, y_train, y_test
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples = len(X)
    n_test = int(n_samples * test_size)
    
    # Shuffle indices
    indices = np.random.permutation(n_samples)
    
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test


def generate_batches(X: np.ndarray, y: np.ndarray, 
                    batch_size: int, 
                    shuffle: bool = True):
    """
    Generate mini-batches for training.
    
    Parameters:
    -----------
    X : np.ndarray
        Input features
    y : np.ndarray
        Target values
    batch_size : int
        Size of each batch
    shuffle : bool
        Whether to shuffle the data
        
    Yields:
    -------
    tuple
        (X_batch, y_batch) for each batch
    """
    n_samples = len(X)
    
    if shuffle:
        indices = np.random.permutation(n_samples)
        X = X[indices]
        y = y[indices]
    
    for i in range(0, n_samples, batch_size):
        end_idx = min(i + batch_size, n_samples)
        yield X[i:end_idx], y[i:end_idx]


def one_hot_encode(y: np.ndarray, num_classes: Optional[int] = None) -> np.ndarray:
    """
    Convert integer labels to one-hot encoding.
    
    Parameters:
    -----------
    y : np.ndarray
        Integer labels
    num_classes : int, optional
        Number of classes (inferred if not provided)
        
    Returns:
    --------
    np.ndarray
        One-hot encoded labels
    """
    if num_classes is None:
        num_classes = int(np.max(y)) + 1
    
    one_hot = np.zeros((len(y), num_classes))
    one_hot[np.arange(len(y)), y.astype(int)] = 1
    
    return one_hot


def load_data(filepath: str, 
             delimiter: str = ',',
             skip_header: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load data from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to the data file
    delimiter : str
        Delimiter used in the file
    skip_header : bool
        Whether to skip the first row (header)
        
    Returns:
    --------
    tuple
        (X, y) features and targets
    """
    data = np.loadtxt(filepath, delimiter=delimiter, 
                     skiprows=1 if skip_header else 0)
    
    # Assume last column is target
    X = data[:, :-1]
    y = data[:, -1].reshape(-1, 1)
    
    return X, y


def save_model_data(model_data: Dict[str, Any], filepath: str):
    """
    Save model data to file.
    
    Parameters:
    -----------
    model_data : dict
        Dictionary containing model parameters and metadata
    filepath : str
        Path to save the data
    """
    np.savez(filepath, **model_data)


def load_model_data(filepath: str) -> Dict[str, Any]:
    """
    Load model data from file.
    
    Parameters:
    -----------
    filepath : str
        Path to the saved model data
        
    Returns:
    --------
    dict
        Model data dictionary
    """
    data = np.load(filepath, allow_pickle=True)
    return dict(data)


def shuffle_data(X: np.ndarray, y: np.ndarray, 
                random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Shuffle data samples.
    
    Parameters:
    -----------
    X : np.ndarray
        Input features
    y : np.ndarray
        Target values
    random_state : int, optional
        Random seed for reproducible results
        
    Returns:
    --------
    tuple
        Shuffled (X, y)
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples = len(X)
    indices = np.random.permutation(n_samples)
    
    return X[indices], y[indices]
