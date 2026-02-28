import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches


class CartPoleLQR:
    def __init__(self):
        # Physical parameters
        self.M = 5.0  # Mass of the cart (kg)
        self.m = 0.1  # Mass of the pole (kg)
        self.l = 1.0  # Length to pole center of mass (half of full length)
        self.g = 9.81  # Gravity (m/s^2)

        # Simulation parameters
        self.dt = 0.02  # Time step (s)

        # State definition: [x, x_dot, theta, theta_dot]
        # x: Cart position (m)
        # theta: Pole angle (rad) -> 0 is Upright (standard control convention)

        # LQR Costs
        # Q: Penalize state errors [x, dx, theta, dtheta]
        # Heavily penalize theta error to prioritize balancing
        self.Q = np.diag([1.0, 1.0, 100.0, 10.0])
        self.R = np.array([[0.1]])  # Penalize control effort (Force)

    def dynamics_continuous(self, state, u):
        """
        Computes x_dot = f(x, u) for the non-linear Cart-Pole.
        Source: Standard derivations (e.g., MIT Underactuated)
        """
        x, x_dot, theta, theta_dot = state
        F = u[0]  # Force on cart

        # Precompute trig
        sin_th = np.sin(theta)
        cos_th = np.cos(theta)

        # Denominator for dynamics (common term)
        denom = self.M + self.m * (sin_th ** 2)

        # Angular acceleration (theta_double_dot)
        term1 = -F * cos_th
        term2 = -(self.m + self.M) * self.g * sin_th
        term3 = self.m * self.l * (theta_dot ** 2) * sin_th * cos_th

        # Note: Derivations vary on signs depending on if 0 is Up or Down.
        # Here: 0 is Upright. Gravity pulls 'away' from 0.
        ddtheta = (term1 + term2 + term3) / (self.l * denom)

        # Linear acceleration (x_double_dot)
        term4 = F
        term5 = self.m * self.l * (theta_dot ** 2) * sin_th
        term6 = self.m * self.g * sin_th * cos_th

        ddx = (term4 + term5 - term6) / denom

        # Return state derivative
        return np.array([x_dot, ddx, theta_dot, ddtheta])

    def get_linearized_matrices(self, x_bar, u_bar):
        """
        Linearizes dynamics around x_bar, u_bar using Taylor Series (Numerical Jacobian).
        Returns continuous A, B.
        """
        n = 4
        m = 1
        epsilon = 1e-5

        A = np.zeros((n, n))
        B = np.zeros((n, m))

        f0 = self.dynamics_continuous(x_bar, u_bar)

        # Jacobian w.r.t x (A matrix)
        for i in range(n):
            x_p = x_bar.copy()
            x_p[i] += epsilon
            f_p = self.dynamics_continuous(x_p, u_bar)
            A[:, i] = (f_p - f0) / epsilon

        # Jacobian w.r.t u (B matrix)
        for i in range(m):
            u_p = u_bar.copy()
            u_p[i] += epsilon
            f_p = self.dynamics_continuous(x_bar, u_p)
            B[:, i] = (f_p - f0) / epsilon

        return A, B

    import numpy as np

    def compute_lqr_gain_manual(self, max_iters=1000, tol=1e-8):
        """
        Computes LQR Gain manually using the Riccati Recursion
        derived via Lagrange Multipliers.
        """
        # 1. Linearize and Discretize (same as before)
        x_eq = np.array([0.0, 0.0, 0.0, 0.0])
        u_eq = np.array([0.0])
        A_cont, B_cont = self.get_linearized_matrices(x_eq, u_eq)

        A = np.eye(4) + A_cont * self.dt
        B = B_cont * self.dt

        # 2. Initialize P with the terminal cost Q
        P = self.Q.copy()
        K = np.zeros((1, 4))

        # 3. Iterate backwards (Riccati Difference Equation)
        # In infinite horizon, we iterate forward in 'steps' until P converges
        for i in range(max_iters):
            P_prev = P.copy()

            # Lagrange Multiplier derivation leads to these update rules:
            # K = (R + B.T @ P @ B)^-1 @ (B.T @ P @ A)
            # P = Q + A.T @ P @ A - A.T @ P @ B @ K

            # Matrix inversion term (Control weight + Cost-to-go weight)
            inv_term = np.linalg.inv(self.R + B.T @ P @ B)

            # Compute Gain K
            K = inv_term @ (B.T @ P @ A)

            # Update P (Algebraic Riccati Equation iteration)
            P = self.Q + A.T @ P @ A - (A.T @ P @ B) @ K

            # Check convergence
            if np.max(np.abs(P - P_prev)) < tol:
                print(f"LQR converged in {i} iterations.")
                break

        return K

    def compute_lqr_gain(self):
        """
        Computes Discrete LQR Gain for the balancing point.
        """
        # Linearize around Equilibrium: Upright (theta=0), Stationary.
        x_eq = np.array([0.0, 0.0, 0.0, 0.0])
        u_eq = np.array([0.0])

        A_cont, B_cont = self.get_linearized_matrices(x_eq, u_eq)

        # Discretize: Euler method (First order Taylor
        # x_{k+1} = (I + A*dt)x_k + (B*dt)u_k
        A_d = np.eye(4) + A_cont * self.dt
        B_d = B_cont * self.dt

        # Solve Discrete Algebraic Riccati Equation (DARE)
        #P = scipy.linalg.solve_discrete_are(A_d, B_d, self.Q, self.R)

        # Compute K
        # K = (R + B^T P B)^-1 (B^T P A)
        #K = np.linalg.inv(self.R + B_d.T @ P @ B_d) @ (B_d.T @ P @ A_d)
        K = self.compute_lqr_gain_manual()
        return K

    def wrap_angle(self, theta):
        """Wraps angle to [-pi, pi]"""
        return (theta + np.pi) % (2 * np.pi) - np.pi

    def run_simulation(self):
        K = self.compute_lqr_gain()

        # Initial State: Cart at 0, Pole tilted 10 degrees (0.17 rad)
        state = np.array([0.0, 0.0, 10 * np.pi / 180, 0.0])
        goal = np.array([0.0, 0.0, 0.0, 0.0])  # Target: 0 position, 0 angle

        steps = 300
        time = np.arange(steps) * self.dt

        history_x = []
        history_u = []

        print("Starting Simulation...")

        for i in range(steps):
            # 1. Error Calculation with Wrapping
            error = state - goal
            error[2] = self.wrap_angle(error[2])  # Wrap theta error

            # 2. Control Logic
            # Basin of attraction check: If angle > 90 deg (pi/2), stop control
            if abs(error[2]) > np.pi / 2:
                u = np.array([0.0])
                # Optional: break simulation or let it fall naturally
            else:
                u = -K @ error

            # 3. Apply Control Limits (Saturation)
            u = np.clip(u, -50, 50)  # Limit force to +/- 50N

            # 4. Integrate Dynamics (Euler Integration)
            # x_{k+1} = x_k + x_dot * dt
            x_dot = self.dynamics_continuous(state, u)
            state = state + x_dot * self.dt

            history_x.append(state)
            history_u.append(u)

        return time, np.array(history_x), np.array(history_u)


# --- Visualization ---
def animate_cartpole(history_x, dt):
    # Parameters for drawing
    cart_width = 0.5
    cart_height = 0.3
    pole_len = 1.0  # Visual length

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_xlim(-2, 2)
    ax.set_ylim(-1, 2)
    ax.set_aspect('equal')
    ax.grid(True)

    # Create objects
    ground = ax.axhline(0, color='black', lw=1)
    cart = patches.Rectangle((-cart_width / 2, -cart_height / 2), cart_width, cart_height, fc='blue', ec='black')
    pole, = ax.plot([], [], 'r-', lw=6)
    ax.add_patch(cart)

    time_text = ax.text(0.05, 0.9, '', transform=ax.transAxes)

    def init():
        cart.set_x(-cart_width / 2)
        pole.set_data([], [])
        time_text.set_text('')
        return cart, pole, time_text

    def update(i):
        x = history_x[i, 0]
        theta = history_x[i, 2]  # 0 is Up

        # Update Cart
        cart.set_x(x - cart_width / 2)

        # Update Pole
        # Tip position: x_tip = x + L*sin(theta), y_tip = L*cos(theta)
        pole_x = [x, x + pole_len * np.sin(theta)]
        pole_y = [0, pole_len * np.cos(theta)]

        pole.set_data(pole_x, pole_y)
        time_text.set_text(f'Time = {i * dt:.2f}s')
        return cart, pole, time_text

    ani = FuncAnimation(fig, update, frames=len(history_x),
                        init_func=init, interval=dt * 1000, blit=True)
    plt.show()


# --- Main ---
if __name__ == "__main__":
    cp = CartPoleLQR()
    t, h_x, h_u = cp.run_simulation()

    # Plotting Results
    plt.figure(figsize=(10, 6))

    plt.subplot(3, 1, 1)
    plt.plot(t, h_x[:, 0], label="Cart Position (m)")
    plt.ylabel("Position (m)")
    plt.legend()
    plt.title("Cart-Pole LQR Stabilization")

    plt.subplot(3, 1, 2)
    plt.plot(t, h_x[:, 2], label="Pole Angle (rad)")
    plt.axhline(0, color='r', linestyle='--', alpha=0.5, label="Upright Target")
    plt.ylabel("Angle (rad)")
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(t, h_u[:, 0], 'g', label="Control Force (N)")
    plt.ylabel("Force (N)")
    plt.xlabel("Time (s)")
    plt.legend()

    plt.tight_layout()
    plt.show()

    print("Close the graph window to view animation.")
    animate_cartpole(h_x, cp.dt)