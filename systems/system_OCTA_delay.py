import torch

num_dim_x = 13
num_dim_control = 4

g = 9.81
m = 1.2  # mass of the octocopter
tau_T = 0.2  # time constant for thrust
tau_omega = 0.2  # time constant for angular velocity

def f_func(x):
    # x: bs x n x 1
    # f: bs x n x 1
    bs = x.shape[0]
    _x, _y, _z, v_x, v_y, v_z, phi, theta, psi, T, omega_x, omega_y, omega_z = [x[:,i,0] for i in range(num_dim_x)]

    # Compute cos and sin for angles
    c_phi = torch.cos(phi)
    s_phi = torch.sin(phi)
    c_theta = torch.cos(theta)
    s_theta = torch.sin(theta)
    c_psi = torch.cos(psi)
    s_psi = torch.sin(psi)

    # Third row of rotation matrix for ZYX convention
    R13 = c_psi * s_theta * c_phi + s_psi * s_phi
    R23 = s_psi * s_theta * c_phi - c_psi * s_phi
    R33 = c_theta * c_phi
    
    R_3 = torch.stack([R13, R23, R33], dim=1)  # (bs, 3)
    
    # Compute Euler angle rates
    S_B_inv = torch.stack([
        torch.stack([
            torch.ones_like(phi),
            torch.sin(phi) * torch.tan(theta),
            torch.cos(phi) * torch.tan(theta)
        ], dim=1),
        torch.stack([
            torch.zeros_like(phi),
            torch.cos(phi),
            -torch.sin(phi)
        ], dim=1),
        torch.stack([
            torch.zeros_like(phi),
            torch.sin(phi) / torch.cos(theta),
            torch.cos(phi) / torch.cos(theta)
        ], dim=1)
    ], dim=1)  # (bs, 3, 3)

    # Velocities stacked
    vel = torch.stack([v_x, v_y, v_z], dim=1)  # (bs, 3)

    # Grace vector in earth frame
    g_I = torch.tensor([0, 0, -g]).view(1, 3).expand(bs, 3).type(x.type())  # (bs, 3)

    # Compute acceleration vector
    accel = g_I + (1/m * torch.bmm(R_3.view(bs, 3, 1), T.view(bs, 1, 1))).squeeze(-1)  # (bs, 3)

    # Compute angular velocity vector
    omega = torch.stack([omega_x, omega_y, omega_z], dim=1)  # (bs, 3)

    # Compute euler angle rates
    euler_dot = torch.bmm(S_B_inv, omega.view(bs, 3, 1)).squeeze(-1)  # (bs, 3)
    
    # Compute f vector
    f = torch.zeros(bs, num_dim_x, 1).type(x.type())
    f[:, 0:3, 0] = vel
    f[:, 3:6, 0] = accel
    f[:, 6:9, 0] = euler_dot
    f[:, 9, 0] = -T * 1/tau_T
    f[:, 10:13, 0] = -omega * 1/tau_omega
        
    return f


def DfDx_func(x):
    raise NotImplemented('NotImplemented')


def B_func(x):
    bs = x.shape[0]
    
    B = torch.zeros(bs, num_dim_x, num_dim_control).type(x.type())

    B[:, 9, 0] = torch.tensor(1/tau_T).type(x.type())
    B[:, 10:13, 1:4] = torch.eye(3).view(1, 3, 3).expand(bs, 3, 3).type(x.type()) / tau_omega
    return B


def DBDx_func(x):
    raise NotImplemented('NotImplemented')


# def Bbot_func(B):
#     # Compute Bbot
#     Bbot = []
#     for i in range(B.shape[0]):
#         gi = B[i]  # num_dim_x x num_dim_control
#         # SVD: Bi = U S Vh
#         U, S, Vh = torch.linalg.svd(gi, full_matrices=True)
#         # Null space: columns of U corresponding to zero singular values
#         # For numerical stability, use a tolerance
#         tol = 1e-7
#         null_mask = S < tol
#         if null_mask.sum() == 0:
#             # If no exact zeros, take the last (n-m) columns of U
#             Bbot_i = U[:, num_dim_control:]
#         else:
#             Bbot_i = U[:, null_mask]
#         Bbot.append(Bbot_i)
#     # Stack to shape bs x n x (n-m)
#     Bbot = torch.stack(Bbot, dim=0).type(B.type())
    
#     print(Bbot[0, :, :])
#     print(torch.bmm(Bbot.transpose(1, 2), B)[0, :, :])
#     return Bbot