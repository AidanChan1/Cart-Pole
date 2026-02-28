import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches


# --- Kalman Filter Class ---
class KalmanFilter:
    def __init__(self, A, B, H, Q, R, x_0, P_0):
        self.A = A  # State transition matrix
        self.B = B  # Control input matrix
        self.H = H  # Measurement matrix
        self.Q = Q  # Process noise covariance
        self.R = R  # Measurement noise covariance
        self.x = x_0  # Initial state estimate
        self.P = P_0  # Initial error covariance

    def predict(self, u):
        # 1. Project state ahead
        # x_pred = A * x + B * u
        self.x = self.A @ self.x + self.B @ u

        # 2. Project error covariance ahead
        # P_pred = A * P * A.T + Q
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, z):
        # 1. Compute Kalman Gain
        # K = P * H.T * inv(H * P * H.T + R)
        S = self.H @ self.P @ self.H.T + self.R  # Innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # 2. Update estimate with measurement z
        # y = z - H * x_pred (Innovation/Residual)
        y = z - (self.H @ self.x)
        self.x = self.x + K @ y

        # 3. Update error covariance
        # P = (I - K * H) * P
        I = np.eye(len(self.x))
        self.P = (I - K @ self.H) @ self.P


# --- Main CartPole System ---
class CartPoleSystem:
    def __init__(self):
        # Physical parameters
        self.M = 5.0
        self.m = 0.1
        self.l = 1.0
        self.g = 9.81
        self.dt = 0.02

        # LQR Costs
        self.Q_lqr = np.diag([1.0, 1.0, 100.0, 10.0])
        self.R_lqr = np.array([[0.1]])

    def dynamics_continuous(self, state, u):
        x, x_dot, theta, theta_dot = state
        F = u[0]
        sin_th = np.sin(theta)
        cos_th = np.cos(theta)
        denom = self.M + self.m * (sin_th ** 2)

        term1 = -F * cos_th
        term2 = -(self.m + self.M) * self.g * sin_th
        term3 = self.m * self.l * (theta_dot ** 2) * sin_th * cos_th
        ddtheta = (term1 + term2 + term3) / (self.l * denom)

        term4 = F
        term5 = self.m * self.l * (theta_dot ** 2) * sin_th
        term6 = self.m * self.g * sin_th * cos_th
        ddx = (term4 + term5 - term6) / denom

        return np.array([x_dot, ddx, theta_dot, ddtheta])

    def get_linearized_discrete_matrices(self):
        """Returns discretized A, B matrices for the KF and LQR"""
        # Linearize around equilibrium (0,0,0,0)
        # Using simple analytic approximation for upright cart-pole
        # (Alternatively, could use the numerical Jacobian from your code)

        # Simplification for linearized model around theta=0:
        # A_cont = [[0, 1, 0, 0], [0, 0, -mg/M, 0], [0, 0, 0, 1], [0, 0, (M+m)g/Ml, 0]]
        # But let's stick to the numerical Jacobian method you had to be safe
        x_eq = np.zeros(4)
        u_eq = np.zeros(1)
        epsilon = 1e-5

        f0 = self.dynamics_continuous(x_eq, u_eq)
        A_cont = np.zeros((4, 4))
        B_cont = np.zeros((4, 1))

        # Jacobian A
        for i in range(4):
            x_p = x_eq.copy();
            x_p[i] += epsilon
            A_cont[:, i] = (self.dynamics_continuous(x_p, u_eq) - f0) / epsilon

        # Jacobian B
        for i in range(1):
            u_p = u_eq.copy();
            u_p[i] += epsilon
            B_cont[:, i] = (self.dynamics_continuous(x_eq, u_p) - f0) / epsilon

        # Discretize
        A_d = np.eye(4) + A_cont * self.dt
        B_d = B_cont * self.dt
        return A_d, B_d

    def compute_lqr_gain(self, A, B):
        # Solve Discrete Algebraic Riccati Equation (simplified iterative approach)
        P = self.Q_lqr.copy()
        for _ in range(100):
            P = self.Q_lqr + A.T @ P @ A - (A.T @ P @ B) @ np.linalg.inv(self.R_lqr + B.T @ P @ B) @ (B.T @ P @ A)

        K = np.linalg.inv(self.R_lqr + B.T @ P @ B) @ (B.T @ P @ A)
        return K

    def run_simulation(self):
        # 1. Setup Models
        A_d, B_d = self.get_linearized_discrete_matrices()
        K_lqr = self.compute_lqr_gain(A_d, B_d)

        # 2. Kalman Filter Configuration
        # H: Measurement Matrix. We measure all states directly (Identity)
        H = np.eye(4)

        # Q: Process Noise (Uncertainty in our physics model)
        Q_kf = np.eye(4) * 0.001

        # R: Measurement Noise (How noisy are our sensors?)
        # We assume the angle sensor is noisier than position
        R_kf = np.diag([0.05, 0.05, 0.1, 0.1])

        # Initial Estimates
        x_init_est = np.array([0.0, 0.0, 0.2, 0.0])  # KF starts slightly wrong
        P_init = np.eye(4) * 1.0

        kf = KalmanFilter(A_d, B_d, H, Q_kf, R_kf, x_init_est, P_init)

        # 3. Simulation Initialization
        # True State: Cart at 0, Pole tilted ~10 deg
        true_state = np.array([0.0, 0.0, 10 * np.pi / 180, 0.0])
        steps = 400

        history = {
            'true': [],
            'measured': [],
            'estimated': [],
            'u': []
        }

        print("Starting Simulation with Kalman Filter...")

        for i in range(steps):
            # --- A. SENSOR READINGS ---
            # Generate noise
            noise = np.random.multivariate_normal(np.zeros(4), R_kf)
            measurement = true_state + noise  # Conflicting data created here!

            # --- B. KALMAN FILTER ---
            # 1. Prediction (Time Update)
            # Use the control input from the PREVIOUS step (or 0 if first step)
            u_applied = history['u'][-1] if i > 0 else np.array([0.0])
            kf.predict(u_applied)

            # 2. Correction (Measurement Update)
            kf.update(measurement)

            # --- C. CONTROL (LQR) ---
            # CRITICAL: LQR calculates force based on ESTIMATED state, not True state
            state_est = kf.x

            # Simple saturation check for "fallen" pole
            if abs(state_est[2]) > np.pi / 3:
                u = np.array([0.0])
            else:
                u = -K_lqr @ state_est
                u = np.clip(u, -50, 50)

            # --- D. PHYSICS SIMULATION (Ground Truth) ---
            dx = self.dynamics_continuous(true_state, u)
            true_state = true_state + dx * self.dt

            # Store data
            history['true'].append(true_state)
            history['measured'].append(measurement)
            history['estimated'].append(state_est)
            history['u'].append(u)

        return np.arange(steps) * self.dt, history


# --- Visualization ---
def plot_results(t, hist):
    true_st = np.array(hist['true'])
    meas_st = np.array(hist['measured'])
    est_st = np.array(hist['estimated'])

    plt.figure(figsize=(12, 10))

    # Plot Angle (Theta)
    plt.subplot(3, 1, 1)
    plt.title("Kalman Filter Performance: Pole Angle")
    plt.plot(t, meas_st[:, 2], 'g.', alpha=0.3, label="Noisy Measurement", markersize=2)
    plt.plot(t, true_st[:, 2], 'k-', linewidth=2, label="True State")
    plt.plot(t, est_st[:, 2], 'r--', linewidth=2, label="KF Estimate")
    plt.ylabel("Angle (rad)")
    plt.legend()
    plt.grid(True)

    # Plot Position (X)
    plt.subplot(3, 1, 2)
    plt.title("Cart Position")
    plt.plot(t, meas_st[:, 0], 'g.', alpha=0.3, label="Noisy Measurement", markersize=2)
    plt.plot(t, true_st[:, 0], 'k-', label="True State")
    plt.plot(t, est_st[:, 0], 'r--', label="KF Estimate")
    plt.ylabel("Position (m)")
    plt.grid(True)

    # Plot Error Variance (Optional check)
    plt.subplot(3, 1, 3)
    plt.title("Estimation Error (True - Estimated)")
    plt.plot(t, true_st[:, 2] - est_st[:, 2], label="Angle Error")
    plt.axhline(0, color='k')
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    sys = CartPoleSystem()
    t, history = sys.run_simulation()
    plot_results(t, history)