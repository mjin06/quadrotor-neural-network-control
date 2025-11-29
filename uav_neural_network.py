"""
Neural Network Training and Testing for UAV Control
Converted from MATLAB to Python

This script trains two neural networks:
1. NNfq: Maps [positions, velocities] -> velocities (f(x))
2. NNgq: Maps references -> positions/angles (g(x))
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib style
plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'font.size': 16,
    'axes.labelsize': 16,
    'axes.titlesize': 16,
    'legend.fontsize': 14,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'axes.linewidth': 1.2,
})

# ============================================================================
# LOAD DATA
# ============================================================================
print("Loading UAV test data...")
import os

# Try to load from the outputs directory first (if simulation was run)
data_path = 'UAVTestData.pkl'
if os.path.exists(data_path):
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    print(f"Loaded data from: {data_path}")
else:
    # Try alternative locations
    alt_paths = [
        '/mnt/user-data/outputs/UAVTestData.pkl',
        '../UAVTestData.pkl',
        './UAVTestData.pkl'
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
        print("\n" + "="*70)
        print("ERROR: UAVTestData.pkl not found!")
        print("="*70)
        print("\nPlease run 'uav_simulation.py' first to generate training data.")
        print("\nExample:")
        print("  python uav_simulation.py")
        print("  python uav_neural_network.py")
        print("\n" + "="*70)
        exit(1)

targetData = data['targetData']  # Shape: (12, N)
refData = data['refData']        # Shape: (12, N)
KpData = data['KpData']
KvData = data['KvData']

print(f"Target data shape: {targetData.shape}")
print(f"Reference data shape: {refData.shape}")

# ============================================================================
# SPLIT DATA: 80% TRAINING, 20% TESTING
# ============================================================================
N = targetData.shape[1]
test_indices = np.arange(0, N, 5)  # Every 5th sample for testing
train_indices = np.setdiff1d(np.arange(N), test_indices)

print(f"\nTotal samples: {N}")
print(f"Training samples: {len(train_indices)} ({len(train_indices)/N*100:.1f}%)")
print(f"Testing samples: {len(test_indices)} ({len(test_indices)/N*100:.1f}%)")

# Split data
testRefData = refData[:, test_indices]
testTargetData = targetData[:, test_indices]
trainingRefData = refData[:, train_indices]
trainingTargetData = targetData[:, train_indices]

# ============================================================================
# NEURAL NETWORK 1: NNfq - Maps [states, references] -> velocities
# ============================================================================
print("\n" + "="*70)
print("TRAINING NEURAL NETWORK 1: f(x) - Velocity Predictor")
print("="*70)

# Prepare training data for NNfq
# Input: [positions(6), references(6)] stacked
# Output: velocities(6)
pf_train = np.vstack([trainingTargetData[:6, :], trainingRefData[:6, :]])  # (12, n_train)
tarf_train = trainingTargetData[6:12, :]  # (6, n_train)

# Transpose for sklearn (samples, features)
X_fq_train = pf_train.T
y_fq_train = tarf_train.T

print(f"Input shape: {X_fq_train.shape}")
print(f"Output shape: {y_fq_train.shape}")

# Scale data for better training
scaler_fq_X = StandardScaler()
scaler_fq_y = StandardScaler()
X_fq_train_scaled = scaler_fq_X.fit_transform(X_fq_train)
y_fq_train_scaled = scaler_fq_y.fit_transform(y_fq_train)

# Create and train neural network
# MATLAB: 1 layer with tansig (tanh) activation, trainlm optimizer
print("\nTraining NNfq with architecture: [12] -> [6] output")
print("Activation: tanh, Solver: lbfgs (similar to Levenberg-Marquardt)")

NNfq = MLPRegressor(
    hidden_layer_sizes=(20,),  # Single hidden layer with 20 neurons
    activation='tanh',          # tansig equivalent
    solver='lbfgs',            # Similar to trainlm
    learning_rate_init=0.05,
    max_iter=1000,
    tol=1e-15,
    random_state=42,
    verbose=True
)

NNfq.fit(X_fq_train_scaled, y_fq_train_scaled)
print(f"Training completed. Final loss: {NNfq.loss_:.6e}")

# Test NNfq
pf_test = np.vstack([testTargetData[:6, :], testRefData[:6, :]])
X_fq_test = pf_test.T
X_fq_test_scaled = scaler_fq_X.transform(X_fq_test)
y_fq_pred_scaled = NNfq.predict(X_fq_test_scaled)
y_fq_pred = scaler_fq_y.inverse_transform(y_fq_pred_scaled)
TestNNFqData = y_fq_pred.T  # (6, n_test)

print(f"NNfq prediction shape: {TestNNFqData.shape}")

# ============================================================================
# NEURAL NETWORK 2: NNgq - Maps references -> positions/angles
# ============================================================================
print("\n" + "="*70)
print("TRAINING NEURAL NETWORK 2: g(x) - Position/Angle Predictor")
print("="*70)

# Prepare training data for NNgq
# Input: references(6)
# Output: positions/angles(6)
pg_train = trainingRefData[:6, :]  # (6, n_train)
targ_train = trainingTargetData[:6, :]  # (6, n_train)

X_gq_train = pg_train.T
y_gq_train = targ_train.T

print(f"Input shape: {X_gq_train.shape}")
print(f"Output shape: {y_gq_train.shape}")

# Scale data
scaler_gq_X = StandardScaler()
scaler_gq_y = StandardScaler()
X_gq_train_scaled = scaler_gq_X.fit_transform(X_gq_train)
y_gq_train_scaled = scaler_gq_y.fit_transform(y_gq_train)

# Create and train neural network
# MATLAB: 2 layers, [logsig, purelin], 6 neurons each layer
print("\nTraining NNgq with architecture: [6] -> [6] -> [6] output")
print("Activation: [logistic, linear], Solver: lbfgs")

NNgq = MLPRegressor(
    hidden_layer_sizes=(6,),   # Single hidden layer with 6 neurons
    activation='logistic',      # logsig equivalent (output uses identity)
    solver='lbfgs',
    learning_rate_init=0.005,
    max_iter=1000,
    tol=1e-15,
    random_state=42,
    verbose=True
)

NNgq.fit(X_gq_train_scaled, y_gq_train_scaled)
print(f"Training completed. Final loss: {NNgq.loss_:.6e}")

# Test NNgq
pg_test = testRefData[:6, :]
X_gq_test = pg_test.T
X_gq_test_scaled = scaler_gq_X.transform(X_gq_test)
y_gq_pred_scaled = NNgq.predict(X_gq_test_scaled)
y_gq_pred = scaler_gq_y.inverse_transform(y_gq_pred_scaled)
TestNNgqData = y_gq_pred.T  # (6, n_test)

print(f"NNgq prediction shape: {TestNNgqData.shape}")

# ============================================================================
# CALCULATE ERRORS
# ============================================================================
errorFq = TestNNFqData - testTargetData[6:12, :]  # Velocity errors
errorGq = TestNNgqData - testTargetData[:6, :]     # Position/angle errors

print("\n" + "="*70)
print("ERROR STATISTICS")
print("="*70)
print("\nVelocity Prediction Errors (NNfq):")
print(f"  Max error: {np.max(np.abs(errorFq)):.6e}")
print(f"  Mean error: {np.mean(np.abs(errorFq)):.6e}")
print(f"  RMSE: {np.sqrt(np.mean(errorFq**2)):.6e}")

print("\nPosition/Angle Prediction Errors (NNgq):")
print(f"  Max error: {np.max(np.abs(errorGq)):.6e}")
print(f"  Mean error: {np.mean(np.abs(errorGq)):.6e}")
print(f"  RMSE: {np.sqrt(np.mean(errorGq**2)):.6e}")

# ============================================================================
# SETUP PLOTTING
# ============================================================================
dt = 0.005
tmax = 10
t = np.linspace(0, tmax, testTargetData.shape[1])

print(f"\nGenerating plots with {len(t)} time points...")

# ============================================================================
# FIGURE 1: POSITIONS & ANGLES (Neural vs Plant vs Reference)
# ============================================================================
fig1, axes1 = plt.subplots(3, 2, figsize=(14, 10))
fig1.suptitle('Positions & Angles: Neural Network vs Plant', fontsize=18, fontweight='bold')

colors = plt.cm.tab10(np.linspace(0, 1, 2))
ref_color = [0.3, 0.3, 0.3]

# Reference values
rx = testRefData[0, :]
ry = testRefData[1, :]
rz = testRefData[2, :]
rphi = testRefData[3, :]
rtheta = testRefData[4, :]
rpsi = testRefData[5, :]

labels = ['x', 'y', 'z', r'$\phi$', r'$\theta$', r'$\psi$']
units = ['(m)', '(m)', '(m)', '(rad)', '(rad)', '(rad)']
refs = [rx, ry, rz, rphi, rtheta, rpsi]

for i in range(6):
    ax = axes1[i // 2, i % 2]
    ax.plot(t, TestNNgqData[i, :], '-', color=colors[0], linewidth=1.6, label='Neural')
    ax.plot(t, testTargetData[i, :], '--', color=colors[1], linewidth=1.2, label='Plant')
    ax.plot(t, refs[i], '-.', color=ref_color, linewidth=1.0, label='Ref')
    ax.set_ylabel(f'{labels[i]} {units[i]}')
    ax.set_xlabel('Time (s)')
    ax.set_title(f'{labels[i]}(t)')
    ax.legend(loc='best')
    ax.grid(True)

plt.tight_layout()
try:
    plt.savefig('/mnt/user-data/outputs/nn_positions_angles.png', dpi=300, bbox_inches='tight')
    print("Saved: /mnt/user-data/outputs/nn_positions_angles.png")
except:
    plt.savefig('nn_positions_angles.png', dpi=300, bbox_inches='tight')
    print("Saved: nn_positions_angles.png")

# ============================================================================
# FIGURE 2: VELOCITIES (Neural vs Plant)
# ============================================================================
fig2, axes2 = plt.subplots(3, 2, figsize=(14, 10))
fig2.suptitle('Translational & Rotational Velocities: Neural Network vs Plant', 
              fontsize=18, fontweight='bold')

vel_labels = [r'$\dot{x}$', r'$\dot{y}$', r'$\dot{z}$', 
              r'$\dot{\phi}$', r'$\dot{\theta}$', r'$\dot{\psi}$']
vel_units = ['(m/s)', '(m/s)', '(m/s)', '(rad/s)', '(rad/s)', '(rad/s)']

colors_vel = plt.cm.tab10(np.linspace(0, 1, 6))

for i in range(6):
    ax = axes2[i // 2, i % 2]
    ax.plot(t, TestNNFqData[i, :], '-', color=colors_vel[i], linewidth=1.6, label='Neural')
    ax.plot(t, testTargetData[6 + i, :], '--', color='black', linewidth=1.2, label='Plant')
    ax.set_ylabel(f'{vel_labels[i]} {vel_units[i]}')
    ax.set_xlabel('Time (s)')
    ax.set_title(f'{vel_labels[i]}(t)')
    ax.legend(loc='best')
    ax.grid(True)

plt.tight_layout()
try:
    plt.savefig('/mnt/user-data/outputs/nn_velocities.png', dpi=300, bbox_inches='tight')
    print("Saved: /mnt/user-data/outputs/nn_velocities.png")
except:
    plt.savefig('nn_velocities.png', dpi=300, bbox_inches='tight')
    print("Saved: nn_velocities.png")

# ============================================================================
# FIGURE 3: COMBINED ERROR PLOT
# ============================================================================
fig3, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
fig3.suptitle('Neural Network Prediction Errors', fontsize=18, fontweight='bold')

colors_err = plt.cm.tab10(np.linspace(0, 1, 6))
styles = ['-', '--', ':', '-.', '-', '--']
markers = ['none', 'none', 'none', 'none', 'o', 'x']
midx = np.linspace(0, len(t)-1, 12, dtype=int)

# Position & Angle Errors
error_labels_PA = ['$e_x$ (m)', '$e_y$ (m)', '$e_z$ (m)', 
                   '$e_\\phi$ (rad)', '$e_\\theta$ (rad)', '$e_\\psi$ (rad)']
ax1.axhline(0, color='gray', linewidth=0.75, alpha=0.5)
for i in range(6):
    ax1.plot(t, errorGq[i, :], linestyle=styles[i], color=colors_err[i], 
             linewidth=2.0, marker=markers[i], markevery=midx, markersize=5,
             label=error_labels_PA[i])
ax1.set_ylabel('Error (SI units)')
ax1.set_title('Position and Angle Errors (Neural - Plant)')
ax1.legend(loc='upper right', ncol=3, fontsize=13)
ax1.grid(True)
ax1.set_xlim([t[0], t[-1]])

# Velocity Errors
error_labels_V = ['$\dot{e}_x$ (m/s)', '$\dot{e}_y$ (m/s)', '$\dot{e}_z$ (m/s)',
                  '$\dot{e}_\\phi$ (rad/s)', '$\dot{e}_\\theta$ (rad/s)', 
                  '$\dot{e}_\\psi$ (rad/s)']
ax2.axhline(0, color='gray', linewidth=0.75, alpha=0.5)
for i in range(6):
    ax2.plot(t, errorFq[i, :], linestyle=styles[i], color=colors_err[i], 
             linewidth=2.0, marker=markers[i], markevery=midx, markersize=5,
             label=error_labels_V[i])
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Error Velocities')
ax2.set_title('Velocity Errors (Neural - Plant)')
ax2.legend(loc='upper right', ncol=3, fontsize=13)
ax2.grid(True)
ax2.set_xlim([t[0], t[-1]])

plt.tight_layout()
try:
    plt.savefig('/mnt/user-data/outputs/nn_errors_combined.png', dpi=300, bbox_inches='tight')
    print("Saved: /mnt/user-data/outputs/nn_errors_combined.png")
except:
    plt.savefig('nn_errors_combined.png', dpi=300, bbox_inches='tight')
    print("Saved: nn_errors_combined.png")

# ============================================================================
# SAVE NEURAL NETWORK MODELS
# ============================================================================
print("\nSaving trained neural networks...")
models = {
    'NNfq': NNfq,
    'NNgq': NNgq,
    'scaler_fq_X': scaler_fq_X,
    'scaler_fq_y': scaler_fq_y,
    'scaler_gq_X': scaler_gq_X,
    'scaler_gq_y': scaler_gq_y,
    'TestNNFqData': TestNNFqData,
    'TestNNgqData': TestNNgqData,
    'testRefData': testRefData,
    'testTargetData': testTargetData,
    'errorFq': errorFq,
    'errorGq': errorGq
}

saved = False
save_paths = [
    '/mnt/user-data/outputs/trained_nn_models.pkl',
    'trained_nn_models.pkl'
]

for save_path in save_paths:
    try:
        with open(save_path, 'wb') as f:
            pickle.dump(models, f)
        print(f"Models saved to {save_path}")
        saved = True
        break
    except (FileNotFoundError, PermissionError):
        continue

if not saved:
    with open('trained_nn_models.pkl', 'wb') as f:
        pickle.dump(models, f)
    print("Models saved to trained_nn_models.pkl")

# ============================================================================
# CALCULATE STEP RESPONSE METRICS FOR NN
# ============================================================================
def calculate_step_info(signal, time, reference=None):
    """Calculate overshoot and settling time."""
    if reference is None:
        reference = signal[-1]
    
    # Overshoot
    if isinstance(reference, np.ndarray):
        reference = reference[-1]
    overshoot = (np.max(signal) - reference) / reference * 100 if reference != 0 else 0
    
    # Settling time (2% criterion)
    settling_band = 0.02 * abs(reference)
    settled_indices = np.where(np.abs(signal - reference) <= settling_band)[0]
    settling_time = time[settled_indices[0]] if len(settled_indices) > 0 else time[-1]
    
    return {'Overshoot': overshoot, 'SettlingTime': settling_time}

print("\n" + "="*70)
print("NEURAL NETWORK STEP RESPONSE METRICS")
print("="*70)
print(f"X: {calculate_step_info(TestNNgqData[0, :], t)}")
print(f"Y: {calculate_step_info(TestNNgqData[1, :], t)}")
print(f"Z: {calculate_step_info(TestNNgqData[2, :], t)}")
print(f"Phi: {calculate_step_info(TestNNgqData[3, :], t)}")
print(f"Theta: {calculate_step_info(TestNNgqData[4, :], t)}")
print(f"Psi: {calculate_step_info(TestNNgqData[5, :], t)}")

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)
print("\nGenerated files:")
print("  • trained_nn_models.pkl - Trained neural networks and scalers")
print("  • nn_positions_angles.png - NN vs Plant comparison")
print("  • nn_velocities.png - Velocity predictions")
print("  • nn_errors_combined.png - Error analysis")
print("\nAll neural network training completed successfully!")
