import numpy as np
import matplotlib.pyplot as plt
import control

# --- Physical Constants ---
dt = 0.05
mc, mp, l, g = 1.0, 0.5, 0.5, 9.81

# --- Linearization (around theta = pi, upright) ---
s = mc + mp
Ac = np.array([
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [0, (mp * g) / mc, 0, 0],
    [0, (s * g) / (mc * l), 0, 0]
])
Bc = np.array([[0], [0], [1 / mc], [1 / (mc * l)]])

# Discretize: x[k+1] = Ax[k] + Bu[k]
A = np.eye(4) + Ac * dt
B = Bc * dt

# LQR: High penalty on angle (index 1) and angular velocity (index 3)
Q = np.diag([1, 10, 1, 5])
R = np.array([[0.1]])
K, S, E = control.dlqr(A, B, Q, R)

# --- Plotting Setup ---
plt.ioff()  # For final static display in PyCharm
fig = plt.figure(figsize=(12, 5))
ax1 = fig.add_subplot(121)  # Animation
ax2 = fig.add_subplot(122)  # Phase Portrait (Theta vs Theta_dot)

# Setup Animation Axis
ax1.set_xlim(-2, 2);
ax1.set_ylim(-0.2, 1.2)
ax1.set_aspect('equal')
cart_box, = ax1.plot([], [], 'ks-', lw=4, markersize=20)
pole_line, = ax1.plot([], [], 'ro-', lw=3)

# Setup Phase Portrait Axis
ax2.set_xlim(-np.pi, np.pi);
ax2.set_ylim(-5, 5)
ax2.set_xlabel('Theta Error (rad)');
ax2.set_ylabel('Theta Dot (rad/s)')
ax2.set_title('Basin of Attraction (Phase Portrait)')
ax2.grid(True)
phase_path, = ax2.plot([], [], 'b-', alpha=0.5)
current_state_dot, = ax2.plot([], [], 'go')

# --- Simulation ---
# Initial state: [x, theta, x_dot, theta_dot]
# Start at pi + 0.3 rad (approx 17 degrees off)
x = np.array([0.0, np.pi + 0.3, 0.0, 0.0])
history_theta = []
history_theta_dot = []

for k in range(200):
    # 1. Wrap theta to handle the 2pi discontinuity
    # We want theta_err to be 0 when pole is at pi (upright)
    theta_err = (x[1] - np.pi + np.pi) % (2 * np.pi) - np.pi

    # 2. Control logic
    if np.abs(theta_err) > np.deg2rad(60):  # Basin limit check
        u = np.array([0.0])
        status = "FALLING"
    else:
        u = -K @ np.array([x[0], theta_err, x[2], x[3]])
        status = "STABILIZING"

    # 3. Step Physics
    x = A @ x + B @ u

    # 4. Update Data
    history_theta.append(theta_err)
    history_theta_dot.append(x[3])

    # Update Visuals
    cart_x = x[0]
    ax1.set_title(f"Status: {status} | Step: {k}")
    cart_box.set_data([cart_x], [0])
    pole_line.set_data([cart_x, cart_x + l * np.sin(x[1])], [0, l * np.cos(x[1])])

    phase_path.set_data(history_theta, history_theta_dot)
    current_state_dot.set_data([theta_err], [x[3]])

    plt.pause(0.01)

plt.show()