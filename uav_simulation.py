"""
UAV Simulation for Master's Thesis - Maxwell Jin


This script simulates a quadrotor UAV with PD control for position and attitude.
All angular units are in radians during calculations.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.signal import find_peaks
import pickle

# Set matplotlib to use LaTeX-style rendering
plt.rcParams.update({
    'text.usetex': False,  # Set to True if you have LaTeX installed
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
# SYSTEM PARAMETERS
# ============================================================================
m = 1.121  # kg
g = 9.81   # m/s^2
J_phi = 1e-2       # kg*m^2
J_theta = 8.2e-3   # kg*m^2
J_psi = 1.48e-2    # kg*m^2

# ============================================================================
# CONTROL GAINS
# ============================================================================
kp = np.array([100, 100, 9, 10, 10, 10])

zeta = np.sqrt(1/2)
wnp = np.sqrt(kp / (kp + 1))
zetap = 1 / np.sqrt(2 * kp + 2)
wn = np.sqrt(kp)
kv = np.sqrt(2 * kp)

KpList = kp
zetaList = zetap
wnList = wn
KvList = 2 * zeta * wnList

Kp_x, Kp_y, Kp_z = KpList[0], KpList[1], KpList[2]
Kv_x, Kv_y, Kv_z = KvList[0], KvList[1], KvList[2]

KpPhi, KpTheta, KpPsi = KpList[3], KpList[4], KpList[5]
KvPhi, KvTheta, KvPsi = KvList[3], KvList[4], KvList[5]

# Reference angles (radians)
rAng = np.array([0.26,   # phi
                 0.26,   # theta
                 0.00])  # psi

# ============================================================================
# DIFFERENTIAL EQUATIONS
# ============================================================================

def accel_ang(state, t, J, KpAng, KvAng, r_ang):
    """
    Angular acceleration differential equation.
    
    Args:
        state: [angle, angular_velocity]
        t: time
        J: moment of inertia
        KpAng: proportional gain
        KvAng: derivative gain
        r_ang: reference angle
    
    Returns:
        [angular_velocity, angular_acceleration]
    """
    ang, ang_dot = state
    ang_ddot = (1/J) * (KpAng * (r_ang - ang) - KvAng * ang_dot)
    return [ang_dot, ang_ddot]


def accel_x(state, t, theta_interp, Kp, Kv, m, r_x_interp, g):
    """
    X-direction acceleration differential equation.
    
    Args:
        state: [x, x_dot]
        t: time
        theta_interp: interpolated theta values
        Kp, Kv: control gains
        m: mass
        r_x_interp: interpolated reference x
        g: gravity
    
    Returns:
        [x_velocity, x_acceleration]
    """
    x, x_dot = state
    theta = theta_interp(t)
    r_x = r_x_interp(t)
    x_ddot = theta * ((Kp/m) * (r_x - x) - (Kv/m) * x_dot + g)
    return [x_dot, x_ddot]


def accel_y(state, t, phi_interp, theta_interp, Kp, Kv, m, r_y_interp, g):
    """
    Y-direction acceleration differential equation.
    
    Args:
        state: [y, y_dot]
        t: time
        phi_interp: interpolated phi values
        theta_interp: interpolated theta values
        Kp, Kv: control gains
        m: mass
        r_y_interp: interpolated reference y
        g: gravity
    
    Returns:
        [y_velocity, y_acceleration]
    """
    y, y_dot = state
    phi = phi_interp(t)
    theta = theta_interp(t)
    r_y = r_y_interp(t)
    y_ddot = (phi / (1 - (theta**2) / 2)) * ((Kp/m) * (r_y - y) - (Kv/m) * y_dot + g)
    return [y_dot, y_ddot]


def accel_z(state, t, Kp, Kv, m, r_z):
    """
    Z-direction acceleration differential equation.
    
    Args:
        state: [z, z_dot]
        t: time
        Kp, Kv: control gains
        m: mass
        r_z: reference z position
    
    Returns:
        [z_velocity, z_acceleration]
    """
    z, z_dot = state
    z_ddot = (Kp/m) * (r_z - z) - (Kv/m) * z_dot
    return [z_dot, z_ddot]


# ============================================================================
# SIMULATION SETUP
# ============================================================================
dt = 0.001
tmax = 10
t = np.arange(0, tmax + dt, dt)

# ============================================================================
# SOLVE ANGULAR DYNAMICS
# ============================================================================
print("Solving angular dynamics...")

# Phi (roll)
phi0 = [0, 0]  # [angle, angular_velocity]
phi_sol = odeint(accel_ang, phi0, t, args=(J_phi, KpPhi, KvPhi, rAng[0]))

# Theta (pitch)
theta0 = [0, 0]
theta_sol = odeint(accel_ang, theta0, t, args=(J_theta, KpTheta, KvTheta, rAng[1]))

# Psi (yaw)
psi0 = [0.2, 0]
psi_sol = odeint(accel_ang, psi0, t, args=(J_psi, KpTheta, KvTheta, rAng[2]))

# ============================================================================
# REFERENCE POSITIONS (time-varying trajectory)
# ============================================================================
rPos_x = 0.5 * np.cos(theta_sol[:, 0])  # meters
rPos_y = 0.5 * np.sin(theta_sol[:, 0])  # meters
zd = 10  # meters

# Create interpolation functions for reference positions
from scipy.interpolate import interp1d

theta_interp = interp1d(t, theta_sol[:, 0], kind='linear', fill_value='extrapolate')
phi_interp = interp1d(t, phi_sol[:, 0], kind='linear', fill_value='extrapolate')
r_x_interp = interp1d(t, rPos_x, kind='linear', fill_value='extrapolate')
r_y_interp = interp1d(t, rPos_y, kind='linear', fill_value='extrapolate')

# ============================================================================
# SOLVE TRANSLATIONAL DYNAMICS
# ============================================================================
print("Solving translational dynamics...")

# X position
x0 = [0.00, 0]  # [position, velocity]
x_sol = odeint(accel_x, x0, t, args=(theta_interp, Kp_x, Kv_x, m, r_x_interp, g))

# Y position
y0 = [0.00, 0]
y_sol = odeint(accel_y, y0, t, args=(phi_interp, theta_interp, Kp_y, Kv_y, m, r_y_interp, g))

# Z position
z0 = [0.00, 0]
z_sol = odeint(accel_z, z0, t, args=(Kp_z, Kv_z, m, zd))

# ============================================================================
# SAVE DATA FOR NEURAL NETWORK TRAINING
# ============================================================================
print("Saving data for neural network training...")

KpData = np.array([Kp_x, Kp_y, Kp_z, KpPhi, KpTheta, KpPsi])
KvData = np.array([Kv_x, Kv_y, Kv_z, KvPhi, KvTheta, KvPsi])

# Reference data: [x_ref, y_ref, z_ref, phi_ref, theta_ref, psi_ref, zeros(6)]
refData = np.column_stack([
    rPos_x, rPos_y, np.full(len(t), zd),
    np.full(len(t), rAng[0]), np.full(len(t), rAng[1]), np.full(len(t), rAng[2]),
    np.zeros((len(t), 6))
]).T

# Target data: [x, y, z, phi, theta, psi, x_dot, y_dot, z_dot, phi_dot, theta_dot, psi_dot]
targetData = np.column_stack([
    x_sol[:, 0], y_sol[:, 0], z_sol[:, 0],
    phi_sol[:, 0], theta_sol[:, 0], psi_sol[:, 0],
    x_sol[:, 1], y_sol[:, 1], z_sol[:, 1],
    phi_sol[:, 1], theta_sol[:, 1], psi_sol[:, 1]
]).T

# Save as pickle file
data_dict = {
    'KpData': KpData,
    'KvData': KvData,
    'targetData': targetData,
    'refData': refData
}

# Try to save to outputs directory, fallback to current directory
save_paths = [
    '/mnt/user-data/outputs/UAVTestData.pkl',
    'UAVTestData.pkl'
]

saved = False
for save_path in save_paths:
    try:
        with open(save_path, 'wb') as f:
            pickle.dump(data_dict, f)
        print(f"Data saved to {save_path}")
        saved = True
        break
    except (FileNotFoundError, PermissionError):
        continue

if not saved:
    # Fallback to current directory
    with open('UAVTestData.pkl', 'wb') as f:
        pickle.dump(data_dict, f)
    print("Data saved to UAVTestData.pkl")

# ============================================================================
# CALCULATE STEP RESPONSE METRICS
# ============================================================================
def calculate_step_info(signal, time, reference=None):
    """Calculate overshoot and settling time for step response."""
    if reference is None:
        reference = signal[-1]
    
    # Find overshoot
    overshoot = (np.max(signal) - reference) / reference * 100 if reference != 0 else 0
    
    # Find settling time (2% criterion)
    settling_band = 0.02 * abs(reference)
    settled_indices = np.where(np.abs(signal - reference) <= settling_band)[0]
    settling_time = time[settled_indices[0]] if len(settled_indices) > 0 else time[-1]
    
    return {'Overshoot': overshoot, 'SettlingTime': settling_time}

print("\n=== Step Response Metrics ===")
print(f"X: {calculate_step_info(x_sol[:, 0], t)}")
print(f"Y: {calculate_step_info(y_sol[:, 0], t)}")
print(f"Z: {calculate_step_info(z_sol[:, 0], t, zd)}")
print(f"Phi: {calculate_step_info(phi_sol[:, 0], t, rAng[0])}")
print(f"Theta: {calculate_step_info(theta_sol[:, 0], t, rAng[1])}")
print(f"Psi: {calculate_step_info(psi_sol[:, 0], t, rAng[2])}")

# ============================================================================
# PLOTTING
# ============================================================================
print("\nGenerating plots...")

# Figure 1: Positions & Angles
fig1, axes1 = plt.subplots(3, 2, figsize=(14, 10))
fig1.suptitle('Positions & Angles', fontsize=18, fontweight='bold')

# X position
axes1[0, 0].plot(t, x_sol[:, 0], 'b-', linewidth=1.6, label='x')
axes1[0, 0].plot(t, rPos_x, 'r--', linewidth=1.2, label='$r_x$')
axes1[0, 0].set_ylabel('$x$ (m)')
axes1[0, 0].set_title('$x(t)$')
axes1[0, 0].legend()
axes1[0, 0].grid(True)

# Y position
axes1[0, 1].plot(t, y_sol[:, 0], 'b-', linewidth=1.6, label='y')
axes1[0, 1].plot(t, rPos_y, 'r--', linewidth=1.2, label='$r_y$')
axes1[0, 1].set_ylabel('$y$ (m)')
axes1[0, 1].set_title('$y(t)$')
axes1[0, 1].legend()
axes1[0, 1].grid(True)

# Z position
axes1[1, 0].plot(t, z_sol[:, 0], 'b-', linewidth=1.6, label='z')
axes1[1, 0].plot(t, np.full(len(t), zd), 'r--', linewidth=1.2, label='$r_z$')
axes1[1, 0].set_ylabel('$z$ (m)')
axes1[1, 0].set_title('$z(t)$')
axes1[1, 0].legend()
axes1[1, 0].grid(True)

# Phi (roll)
axes1[1, 1].plot(t, phi_sol[:, 0], 'b-', linewidth=1.6, label=r'$\phi$')
axes1[1, 1].plot(t, np.full(len(t), rAng[0]), 'r-.', linewidth=1.2, label=r'$r_\phi$')
axes1[1, 1].set_ylabel(r'$\phi$ (rad)')
axes1[1, 1].set_title(r'$\phi(t)$')
axes1[1, 1].legend()
axes1[1, 1].grid(True)

# Theta (pitch)
axes1[2, 0].plot(t, theta_sol[:, 0], 'b-', linewidth=1.6, label=r'$\theta$')
axes1[2, 0].plot(t, np.full(len(t), rAng[1]), 'r-.', linewidth=1.2, label=r'$r_\theta$')
axes1[2, 0].set_ylabel(r'$\theta$ (rad)')
axes1[2, 0].set_xlabel('Time (s)')
axes1[2, 0].set_title(r'$\theta(t)$')
axes1[2, 0].legend()
axes1[2, 0].grid(True)

# Psi (yaw)
axes1[2, 1].plot(t, psi_sol[:, 0], 'b-', linewidth=1.6, label=r'$\psi$')
axes1[2, 1].plot(t, np.full(len(t), rAng[2]), 'r-.', linewidth=1.2, label=r'$r_\psi$')
axes1[2, 1].set_ylabel(r'$\psi$ (rad)')
axes1[2, 1].set_xlabel('Time (s)')
axes1[2, 1].set_title(r'$\psi(t)$')
axes1[2, 1].legend()
axes1[2, 1].grid(True)

plt.tight_layout()
try:
    plt.savefig('/mnt/user-data/outputs/positions_angles.png', dpi=300, bbox_inches='tight')
    print("Saved: /mnt/user-data/outputs/positions_angles.png")
except:
    plt.savefig('positions_angles.png', dpi=300, bbox_inches='tight')
    print("Saved: positions_angles.png")

# Figure 2: Velocities
fig2, axes2 = plt.subplots(3, 2, figsize=(14, 10))
fig2.suptitle('Translational & Rotational Velocities', fontsize=18, fontweight='bold')

colors = plt.cm.tab10(np.linspace(0, 1, 6))

# Translational velocities
axes2[0, 0].plot(t, x_sol[:, 1], '-', color=colors[0], linewidth=1.6)
axes2[0, 0].set_ylabel(r'$\dot{x}$ (m/s)')
axes2[0, 0].set_title(r'$\dot{x}(t)$')
axes2[0, 0].grid(True)

axes2[0, 1].plot(t, y_sol[:, 1], '--', color=colors[1], linewidth=1.6)
axes2[0, 1].set_ylabel(r'$\dot{y}$ (m/s)')
axes2[0, 1].set_title(r'$\dot{y}(t)$')
axes2[0, 1].grid(True)

axes2[1, 0].plot(t, z_sol[:, 1], ':', color=colors[2], linewidth=1.6)
axes2[1, 0].set_ylabel(r'$\dot{z}$ (m/s)')
axes2[1, 0].set_title(r'$\dot{z}(t)$')
axes2[1, 0].grid(True)

# Rotational velocities
axes2[1, 1].plot(t, phi_sol[:, 1], '-', color=colors[3], linewidth=1.6)
axes2[1, 1].set_ylabel(r'$\dot{\phi}$ (rad/s)')
axes2[1, 1].set_title(r'$\dot{\phi}(t)$')
axes2[1, 1].grid(True)

axes2[2, 0].plot(t, theta_sol[:, 1], '--', color=colors[4], linewidth=1.6)
axes2[2, 0].set_ylabel(r'$\dot{\theta}$ (rad/s)')
axes2[2, 0].set_xlabel('Time (s)')
axes2[2, 0].set_title(r'$\dot{\theta}(t)$')
axes2[2, 0].grid(True)

axes2[2, 1].plot(t, psi_sol[:, 1], ':', color=colors[5], linewidth=1.6)
axes2[2, 1].set_ylabel(r'$\dot{\psi}$ (rad/s)')
axes2[2, 1].set_xlabel('Time (s)')
axes2[2, 1].set_title(r'$\dot{\psi}(t)$')
axes2[2, 1].grid(True)

plt.tight_layout()
try:
    plt.savefig('/mnt/user-data/outputs/velocities.png', dpi=300, bbox_inches='tight')
    print("Saved: /mnt/user-data/outputs/velocities.png")
except:
    plt.savefig('velocities.png', dpi=300, bbox_inches='tight')
    print("Saved: velocities.png")

# Figure 3: Trajectory on X-Y plane
fig3, ax3 = plt.subplots(figsize=(8, 8))
ax3.plot(x_sol[:, 0], y_sol[:, 0], 'b-', linewidth=2, label='UAV Trajectory')
ax3.plot(x_sol[0, 0], y_sol[0, 0], 'go', markersize=10, label='Start')
ax3.plot(x_sol[-1, 0], y_sol[-1, 0], 'ro', markersize=10, label='End')
ax3.set_xlabel('$x$ (m)')
ax3.set_ylabel('$y$ (m)')
ax3.set_title('UAV Trajectory on X-Y Plane')
ax3.legend()
ax3.grid(True)
ax3.axis('equal')
plt.tight_layout()
try:
    plt.savefig('/mnt/user-data/outputs/trajectory_xy.png', dpi=300, bbox_inches='tight')
    print("Saved: /mnt/user-data/outputs/trajectory_xy.png")
except:
    plt.savefig('trajectory_xy.png', dpi=300, bbox_inches='tight')
    print("Saved: trajectory_xy.png")

print("\nSimulation complete! All outputs saved.")
print("\nGenerated files:")
print("  • UAVTestData.pkl - Training data for neural networks")
print("  • positions_angles.png - Position and angle trajectories")
print("  • velocities.png - Velocity profiles")
print("  • trajectory_xy.png - 2D trajectory plot")
print("\nNext step: Run 'python uav_neural_network.py' to train neural networks")
