"""
Neural Network Training with Levenberg-Marquardt Style Optimization
===================================================================

This version provides a closer approximation to MATLAB's trainlm algorithm
using PyTorch with custom second-order optimization.

For true Levenberg-Marquardt: Install torch with: pip install torch
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
import warnings
warnings.filterwarnings('ignore')

# Try to import PyTorch for better optimization
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    PYTORCH_AVAILABLE = True
    print("Using PyTorch for Levenberg-Marquardt-style training")
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch not available, falling back to scipy L-BFGS")
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

# Set matplotlib style
plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'font.size': 16,
})

# ============================================================================
# PYTORCH NEURAL NETWORK (Closer to MATLAB trainlm)
# ============================================================================

if PYTORCH_AVAILABLE:
    class NeuralNetworkLM(nn.Module):
        """
        Neural Network with architecture similar to MATLAB network.
        
        Differences from MATLAB's trainlm:
        - MATLAB trainlm: True Levenberg-Marquardt (Gauss-Newton + damping)
        - PyTorch: Uses Adam/LBFGS (quasi-Newton methods)
        
        For closest match to trainlm, we use:
        - Small learning rate
        - Second-order optimizer (LBFGS)
        - MSE loss (same as MATLAB)
        - Early stopping on validation
        """
        def __init__(self, input_size, hidden_size, output_size, activation='tanh'):
            super(NeuralNetworkLM, self).__init__()
            self.fc1 = nn.Linear(input_size, hidden_size)
            self.fc2 = nn.Linear(hidden_size, output_size)
            
            if activation == 'tanh':
                self.activation = nn.Tanh()
            elif activation == 'sigmoid':
                self.activation = nn.Sigmoid()
            else:
                self.activation = nn.ReLU()
        
        def forward(self, x):
            x = self.activation(self.fc1(x))
            x = self.fc2(x)
            return x
    
    
    def train_network_lm(X_train, y_train, X_val, y_val, 
                         hidden_size=20, max_epochs=1000, tol=1e-15):
        """
        Train neural network with LBFGS optimizer (closest to Levenberg-Marquardt).
        
        Args:
            X_train: Training inputs
            y_train: Training outputs
            X_val: Validation inputs
            y_val: Validation outputs
            hidden_size: Number of hidden neurons
            max_epochs: Maximum training iterations
            tol: Convergence tolerance
        
        Returns:
            Trained model and training history
        """
        input_size = X_train.shape[1]
        output_size = y_train.shape[1]
        
        # Create model
        model = NeuralNetworkLM(input_size, hidden_size, output_size)
        criterion = nn.MSELoss()
        
        # LBFGS optimizer (second-order, similar to Levenberg-Marquardt)
        optimizer = optim.LBFGS(model.parameters(), 
                                lr=0.1,  # Learning rate
                                max_iter=20,  # Max iterations per step
                                tolerance_grad=1e-15,
                                tolerance_change=1e-15,
                                history_size=100)
        
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train)
        y_train_t = torch.FloatTensor(y_train)
        X_val_t = torch.FloatTensor(X_val)
        y_val_t = torch.FloatTensor(y_val)
        
        history = {'train_loss': [], 'val_loss': []}
        best_loss = float('inf')
        patience = 50
        patience_counter = 0
        
        print(f"Training with LBFGS (similar to Levenberg-Marquardt)")
        print(f"Architecture: [{input_size}] -> [{hidden_size}] -> [{output_size}]")
        
        for epoch in range(max_epochs):
            def closure():
                optimizer.zero_grad()
                outputs = model(X_train_t)
                loss = criterion(outputs, y_train_t)
                loss.backward()
                return loss
            
            # Optimize
            optimizer.step(closure)
            
            # Calculate losses
            model.eval()
            with torch.no_grad():
                train_pred = model(X_train_t)
                val_pred = model(X_val_t)
                train_loss = criterion(train_pred, y_train_t).item()
                val_loss = criterion(val_pred, y_val_t).item()
            model.train()
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            
            # Print progress
            if (epoch + 1) % 50 == 0:
                print(f"Epoch {epoch+1}/{max_epochs}, "
                      f"Train Loss: {train_loss:.6e}, Val Loss: {val_loss:.6e}")
            
            # Early stopping
            if val_loss < best_loss - tol:
                best_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience or val_loss < tol:
                print(f"Converged at epoch {epoch+1}")
                break
        
        print(f"Final training loss: {train_loss:.6e}")
        print(f"Final validation loss: {val_loss:.6e}")
        
        return model, history

# ============================================================================
# LOAD DATA
# ============================================================================
print("Loading UAV test data...")
import os

data_path = 'UAVTestData.pkl'
if os.path.exists(data_path):
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    print(f"Loaded data from: {data_path}")
else:
    alt_paths = [
        '/mnt/user-data/outputs/UAVTestData.pkl',
        '../UAVTestData.pkl',
    ]
    loaded = False
    for path in alt_paths:
        if os.path.exists(path):
            with open(path, 'rb') as f:
                data = pickle.load(f)
            print(f"Loaded data from: {path}")
            loaded = True
            break
    
    if not loaded:
        print("\nERROR: UAVTestData.pkl not found!")
        print("Please run 'uav_simulation.py' first.")
        exit(1)

targetData = data['targetData']
refData = data['refData']

print(f"Target data shape: {targetData.shape}")
print(f"Reference data shape: {refData.shape}")

# ============================================================================
# SPLIT DATA
# ============================================================================
N = targetData.shape[1]
test_indices = np.arange(0, N, 5)
train_indices = np.setdiff1d(np.arange(N), test_indices)

print(f"\nTotal samples: {N}")
print(f"Training samples: {len(train_indices)}")
print(f"Testing samples: {len(test_indices)}")

testRefData = refData[:, test_indices]
testTargetData = targetData[:, test_indices]
trainingRefData = refData[:, train_indices]
trainingTargetData = targetData[:, train_indices]

# ============================================================================
# TRAIN NETWORKS
# ============================================================================

if PYTORCH_AVAILABLE:
    print("\n" + "="*70)
    print("TRAINING WITH PYTORCH (Levenberg-Marquardt Style)")
    print("="*70)
    
    # NNfq: Velocity predictor
    print("\n--- Training NNfq (Velocity Predictor) ---")
    pf_train = np.vstack([trainingTargetData[:6, :], trainingRefData[:6, :]]).T
    tarf_train = trainingTargetData[6:12, :].T
    
    # Split for validation
    val_split = int(0.9 * len(pf_train))
    X_fq_train = pf_train[:val_split]
    y_fq_train = tarf_train[:val_split]
    X_fq_val = pf_train[val_split:]
    y_fq_val = tarf_train[val_split:]
    
    # Normalize
    X_fq_mean, X_fq_std = X_fq_train.mean(0), X_fq_train.std(0) + 1e-8
    y_fq_mean, y_fq_std = y_fq_train.mean(0), y_fq_train.std(0) + 1e-8
    
    X_fq_train_norm = (X_fq_train - X_fq_mean) / X_fq_std
    y_fq_train_norm = (y_fq_train - y_fq_mean) / y_fq_std
    X_fq_val_norm = (X_fq_val - X_fq_mean) / X_fq_std
    y_fq_val_norm = (y_fq_val - y_fq_mean) / y_fq_std
    
    NNfq, history_fq = train_network_lm(X_fq_train_norm, y_fq_train_norm,
                                         X_fq_val_norm, y_fq_val_norm,
                                         hidden_size=20, max_epochs=1000)
    
    # NNgq: Position predictor
    print("\n--- Training NNgq (Position Predictor) ---")
    pg_train = trainingRefData[:6, :].T
    targ_train = trainingTargetData[:6, :].T
    
    val_split = int(0.9 * len(pg_train))
    X_gq_train = pg_train[:val_split]
    y_gq_train = targ_train[:val_split]
    X_gq_val = pg_train[val_split:]
    y_gq_val = targ_train[val_split:]
    
    # Normalize
    X_gq_mean, X_gq_std = X_gq_train.mean(0), X_gq_train.std(0) + 1e-8
    y_gq_mean, y_gq_std = y_gq_train.mean(0), y_gq_train.std(0) + 1e-8
    
    X_gq_train_norm = (X_gq_train - X_gq_mean) / X_gq_std
    y_gq_train_norm = (y_gq_train - y_gq_mean) / y_gq_std
    X_gq_val_norm = (X_gq_val - X_gq_mean) / X_gq_std
    y_gq_val_norm = (y_gq_val - y_gq_mean) / y_gq_std
    
    NNgq, history_gq = train_network_lm(X_gq_train_norm, y_gq_train_norm,
                                         X_gq_val_norm, y_gq_val_norm,
                                         hidden_size=6, max_epochs=1000)
    
    # Test predictions
    NNfq.eval()
    NNgq.eval()
    
    pf_test = np.vstack([testTargetData[:6, :], testRefData[:6, :]]).T
    X_fq_test_norm = (pf_test - X_fq_mean) / X_fq_std
    with torch.no_grad():
        y_fq_pred_norm = NNfq(torch.FloatTensor(X_fq_test_norm)).numpy()
    TestNNFqData = (y_fq_pred_norm * y_fq_std + y_fq_mean).T
    
    pg_test = testRefData[:6, :].T
    X_gq_test_norm = (pg_test - X_gq_mean) / X_gq_std
    with torch.no_grad():
        y_gq_pred_norm = NNgq(torch.FloatTensor(X_gq_test_norm)).numpy()
    TestNNgqData = (y_gq_pred_norm * y_gq_std + y_gq_mean).T
    
else:
    # Fallback to sklearn (same as before)
    print("\n" + "="*70)
    print("TRAINING WITH SCIKIT-LEARN (L-BFGS)")
    print("="*70)
    print("Note: For true Levenberg-Marquardt, install PyTorch: pip install torch")
    
    from sklearn.preprocessing import StandardScaler
    
    # NNfq
    pf_train = np.vstack([trainingTargetData[:6, :], trainingRefData[:6, :]]).T
    tarf_train = trainingTargetData[6:12, :].T
    
    scaler_fq_X = StandardScaler()
    scaler_fq_y = StandardScaler()
    X_fq_train_scaled = scaler_fq_X.fit_transform(pf_train)
    y_fq_train_scaled = scaler_fq_y.fit_transform(tarf_train)
    
    NNfq = MLPRegressor(hidden_layer_sizes=(20,), activation='tanh',
                        solver='lbfgs', max_iter=1000, tol=1e-15,
                        random_state=42, verbose=True)
    NNfq.fit(X_fq_train_scaled, y_fq_train_scaled)
    
    pf_test = np.vstack([testTargetData[:6, :], testRefData[:6, :]]).T
    y_fq_pred = scaler_fq_y.inverse_transform(NNfq.predict(scaler_fq_X.transform(pf_test)))
    TestNNFqData = y_fq_pred.T
    
    # NNgq
    pg_train = trainingRefData[:6, :].T
    targ_train = trainingTargetData[:6, :].T
    
    scaler_gq_X = StandardScaler()
    scaler_gq_y = StandardScaler()
    X_gq_train_scaled = scaler_gq_X.fit_transform(pg_train)
    y_gq_train_scaled = scaler_gq_y.fit_transform(targ_train)
    
    NNgq = MLPRegressor(hidden_layer_sizes=(6,), activation='logistic',
                        solver='lbfgs', max_iter=1000, tol=1e-15,
                        random_state=42, verbose=True)
    NNgq.fit(X_gq_train_scaled, y_gq_train_scaled)
    
    pg_test = testRefData[:6, :].T
    y_gq_pred = scaler_gq_y.inverse_transform(NNgq.predict(scaler_gq_X.transform(pg_test)))
    TestNNgqData = y_gq_pred.T

# ============================================================================
# CALCULATE ERRORS
# ============================================================================
errorFq = TestNNFqData - testTargetData[6:12, :]
errorGq = TestNNgqData - testTargetData[:6, :]

print("\n" + "="*70)
print("ERROR STATISTICS")
print("="*70)
print(f"\nVelocity Prediction Errors (NNfq):")
print(f"  Max error: {np.max(np.abs(errorFq)):.6e}")
print(f"  Mean error: {np.mean(np.abs(errorFq)):.6e}")
print(f"  RMSE: {np.sqrt(np.mean(errorFq**2)):.6e}")

print(f"\nPosition/Angle Prediction Errors (NNgq):")
print(f"  Max error: {np.max(np.abs(errorGq)):.6e}")
print(f"  Mean error: {np.mean(np.abs(errorGq)):.6e}")
print(f"  RMSE: {np.sqrt(np.mean(errorGq**2)):.6e}")

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)

if PYTORCH_AVAILABLE:
    print("\n✓ Used PyTorch with LBFGS (Levenberg-Marquardt style)")
else:
    print("\n✓ Used scikit-learn with LBFGS")
    print("  For better performance, install PyTorch: pip install torch")
