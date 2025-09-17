import contextlib
import numpy as np

@contextlib.contextmanager
def temp_seed(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)

def EulerIntegrate(controller, f, B, xstar, ustar, xinit, t_max = 10, dt = 0.05, with_tracking = False, sigma = 0., noise_bound = None):
    t = np.arange(0, t_max, dt)

    trace = []
    u = []

    xcurr = xinit
    trace.append(xcurr)

    for i in range(len(t)):
        if with_tracking:
            xe = xcurr - xstar[i]
        ui = controller(xcurr, xe, ustar[i]) if with_tracking else ustar[i]
        if with_tracking:
            #  print(xcurr.reshape(-1), xstar[i].reshape(-1), ui.reshape(-1))
            pass

        if not noise_bound:
            noise_bound = 3 * sigma
        noise = np.random.randn(*xcurr.shape) * sigma
        noise[noise>noise_bound] = noise_bound
        noise[noise<-noise_bound] = -noise_bound

        dx = f(xcurr) + B(xcurr).dot(ui) + noise
        xnext = xcurr + dx*dt
        # xnext[xnext>100] = 100
        # xnext[xnext<-100] = -100

        trace.append(xnext)
        u.append(ui)
        xcurr = xnext
    return trace, u


def RK4(controller, f, B, xstar, ustar, xinit, t_max = 10, dt = 0.05, with_tracking = False, sigma = 0., noise_bound = None):
    t = np.arange(0, t_max, dt)

    trace = []
    u = []

    xcurr = xinit
    trace.append(xcurr)

    for i in range(len(t)):
        if with_tracking:
            xe = xcurr - xstar[i]
        ui = controller(xcurr, xe, ustar[i]) if with_tracking else ustar[i]
        if with_tracking:
            #  print(xcurr.reshape(-1), xstar[i].reshape(-1), ui.reshape(-1))
            pass

        if not noise_bound:
            noise_bound = 3 * sigma
        noise = np.random.randn(*xcurr.shape) * sigma
        noise[noise>noise_bound] = noise_bound
        noise[noise<-noise_bound] = -noise_bound
        
        k1 = f(xcurr) + B(xcurr).dot(ui)
        ui_k1 = controller(xcurr + 0.5*dt*k1, xe, ustar[i]) if with_tracking else ustar[i]
        k2 = f(xcurr + 0.5*dt*k1) + B(xcurr + 0.5*dt*k1).dot(ui_k1)
        ui_k2 = controller(xcurr + 0.5*dt*k2, xe, ustar[i]) if with_tracking else ustar[i]
        k3 = f(xcurr + 0.5*dt*k2) + B(xcurr + 0.5*dt*k2).dot(ui_k2)
        ui_k3 = controller(xcurr + dt*k3, xe, ustar[i]) if with_tracking else ustar[i]
        k4 = f(xcurr + dt*k3) + B(xcurr + dt*k3).dot(ui_k3)

        dx = (k1 + 2*k2 + 2*k3 + k4) / 6
        xnext = xcurr + dx*dt
        # xnext[xnext>100] = 100
        # xnext[xnext<-100] = -100

        trace.append(xnext)
        u.append(ui)
        xcurr = xnext
    return trace, u

def RK4_UDE(controller, f, B, B_w, num_dim_noise, xstar, ustar, xinit, t_max = 10, dt = 0.05, with_tracking = False, sigma = 0., disturbance_switch = False, noise_bound = None):
    t = np.arange(0, t_max, dt)

    trace = []
    u = []

    xcurr = xinit
    trace.append(xcurr)

    for i in range(len(t)):
        if with_tracking:
            xe = xcurr - xstar[i]
        ui = controller(xcurr, xe, ustar[i]) if with_tracking else ustar[i]
        if with_tracking:
            #  print(xcurr.reshape(-1), xstar[i].reshape(-1), ui.reshape(-1))
            pass

        if not noise_bound:
            noise_bound = 3 * sigma
        # noise = np.random.randn(num_dim_noise) * sigma
        noise = np.ones(num_dim_noise) * sigma
        noise = noise.reshape(-1, 1)

        if disturbance_switch == True:
            noise = np.zeros(num_dim_noise)
            noise[0] = 0.1
            noise[1] = -0.5
            noise[2:11] = 0.3
            noise = noise.reshape(-1, 1)

        # noise[noise>noise_bound] = noise_bound
        # noise[noise<-noise_bound] = -noise_bound
        
        k1 = f(xcurr) + B(xcurr).dot(ui) + B_w(xcurr).dot(noise)
        ui_k1 = controller(xcurr + 0.5*dt*k1, xe, ustar[i]) if with_tracking else ustar[i]
        k2 = f(xcurr + 0.5*dt*k1) + B(xcurr + 0.5*dt*k1).dot(ui_k1) + B_w(xcurr + 0.5*dt*k1).dot(noise)
        ui_k2 = controller(xcurr + 0.5*dt*k2, xe, ustar[i]) if with_tracking else ustar[i]
        k3 = f(xcurr + 0.5*dt*k2) + B(xcurr + 0.5*dt*k2).dot(ui_k2) + B_w(xcurr + 0.5*dt*k2).dot(noise)
        ui_k3 = controller(xcurr + dt*k3, xe, ustar[i]) if with_tracking else ustar[i]
        k4 = f(xcurr + dt*k3) + B(xcurr + dt*k3).dot(ui_k3) + B_w(xcurr + dt*k3).dot(noise)

        dx = (k1 + 2*k2 + 2*k3 + k4) / 6
        xnext = xcurr + dx*dt 
        # xnext[xnext>100] = 100
        # xnext[xnext<-100] = -100

        trace.append(xnext)
        u.append(ui)
        xcurr = xnext
    return trace, u


def attitude_thrust_extraction(f_d_p2, f_d_p1, f_d, dt):
    # f_d = desired force vector at timestep k = T_d * n_d 
    # f_d_p1 = desired force vector at timestep k-1
    # f_d_p2 = desired force vector at timestep k-2
    T_d = np.linalg.norm(f_d)
    n_d = f_d / T_d
    n_d_p1 = f_d_p1/np.linalg.norm(f_d_p1)
    n_d_p2 = f_d_p2/np.linalg.norm(f_d_p2)
    psi = 0
    R_IB_d = rotation_matrix_extraction(n_d,psi)
    R_IB_d_p1 = rotation_matrix_extraction(n_d_p1,psi)
    R_IB_d_p2 = rotation_matrix_extraction(n_d_p2,psi)
    omega_d = get_omega(R_IB_d, R_IB_d_p1, dt)
    omega_d_p1 = get_omega(R_IB_d_p1, R_IB_d_p2, dt)
    omega_dot_d = get_omega_dot(omega_d, omega_d_p1, dt)
    return T_d, R_IB_d, omega_d, omega_dot_d

def get_omega(R_IB, R_IB_prev, dt):
    # Get omega from numerical integration of rotation matrices
    R_dot = (R_IB - R_IB_prev)/dt
    omega_cross = np.matmul(np.transpose(R_IB), R_dot)
    omega_cross = (omega_cross - np.transpose(omega_cross))/2
    return vee_map(omega_cross)

def get_omega_dot(omega, omega_prev, dt):
    omega_dot = (omega - omega_prev)/dt
    return omega_dot

def rotation_matrix_extraction(n_d, psi):
    # R_IB = [n_x, n_y, n_z]
    n_z = n_d
    x_c = np.array([np.cos(psi), np.sin(psi), 0])
    n_y = np.cross(n_z, x_c)
    n_y = n_y/np.linalg.norm(n_y)
    n_x = np.cross(n_y, n_z)
    R_IB = np.transpose(np.array([n_x, n_y, n_z]))
    return R_IB

def vee_map(matrix):
    # Extracts the vector from a 3x3 skew-symmetric matrix.
    if matrix.shape != (3, 3):
        raise ValueError("Input must be a 3x3 matrix.")
    if not np.allclose(matrix, -matrix.T):
        raise ValueError("Input must be a skew-symmetric matrix.")
    
    # Extract the vector components
    a = matrix[2, 1]
    b = matrix[0, 2]
    c = matrix[1, 0]
    
    return np.array([a, b, c])

print(attitude_thrust_extraction(np.array([0,0,0.8]), np.array([0.1,0,0.9]), np.array([0.2,0,1]), 0.03))

def attitude_tracker(R_IB_d, omega_d, omega_dot_d, R_IB, omega):
    # R_IB_d = desired rotation matrix
    # omega_d = desired angular velocity
    # omega_dot_d = desired angular acceleration
    # R_IB = current rotation matrix
    # omega = current angular velocity
    # J = inertia matrix of the quadrotor
    # k_R, k_omega = attitude and angular velocity gains

    # e_R_matrix = 0.5 * (np.matmul(np.transpose(R_IB_d), R_IB) - np.matmul(np.transpose(R_IB), R_IB_d))
    # e_R = vee_map(e_R_matrix)
    # e_omega = omega - np.matmul(np.matmul(np.transpose(R_IB), R_IB_d), omega_d)

    # tau_d = -k_R * e_R - k_omega * e_omega 
    # tau_1 = np.cross(omega, np.matmul(J, omega))
    # tau_2 = - np.matmul(J, (np.matmul(np.matmul(np.transpose(R_IB), R_IB_d), omega_dot_d))
    # tau_3 = - np.cross(omega, np.matmul(np.matmul(np.transpose(R_IB), R_IB_d), omega_d)))
    

    # M = 
    return T, M, e_R, e_omega