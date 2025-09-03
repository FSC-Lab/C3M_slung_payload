import torch
import numpy as np
import math

num_dim_x = 14
num_dim_control = 6

g = 9.81
m_p = 1.3  # mass of the payload
m_q = [1.5, 1.5]  # mass of the quadrotor
l = [0.98, 0.98]  # length of the cable
theta = torch.deg2rad(torch.tensor(15.0))  # angle of the cable with respect to the vertical


def get_Z(r, l):
    # Calculate the z component of the cable
    Z = torch.sqrt(l**2 - torch.bmm(r.transpose(1, 2), r))  # ENU frame
    return Z


def get_B(r, l):
    bs = r.shape[0]
    Z = get_Z(r, l)
    I2 = torch.eye(2).repeat(bs, 1, 1).type(r.type())  # shape (bs, 2, 2)
    B = torch.cat([I2, -r.transpose(1, 2)/Z], dim=1)
    return B


def get_B_dot(r, v, l):
    bs = r.shape[0]
    O2 = torch.zeros(bs, 2, 2).type(r.type())  # shape (bs, 2, 2)
    Z = get_Z(r, l)
    r_T = r.transpose(1, 2)  # shape (bs, 1, 2)
    v_T = v.transpose(1, 2)  # shape (bs, 1, 2)
    B_dot = torch.cat([O2, -(Z ** 2 * v_T + torch.bmm(r_T, v) * r_T)/(Z ** 3)], dim=1)  # shape (bs, 3, 2)
    return B_dot


def f_func(x):
    # x: bs x n x 1
    # f: bs x n x 1
    bs = x.shape[0]
    r_p_x, r_p_y, r_p_z, r_1_x, r_1_y, r_2_x, r_2_y, v_p_x, v_p_y, v_p_z, v_1_x, v_1_y, v_2_x, v_2_y = [x[:,i,0] for i in range(num_dim_x)]  # For state reversal
    
    # Define r_p, v_p vector
    r_p = torch.stack([r_p_x, r_p_y, r_p_z], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    v_p = torch.stack([v_p_x, v_p_y, v_p_z], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    
    # Define r_1, v_1 vector
    r_1 = torch.stack([r_1_x, r_1_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    v_1 = torch.stack([v_1_x, v_1_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    
    # Define r_2, v_2 vector
    r_2 = torch.stack([r_2_x, r_2_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    v_2 = torch.stack([v_2_x, v_2_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    
    # Define B and B_dot matrices
    B_1 = get_B(r_1, l[0])  # (bs, 3, 2)
    B_2 = get_B(r_2, l[1])  # (bs, 3, 2)
    B_1_T = B_1.transpose(1, 2)
    B_2_T = B_2.transpose(1, 2) 
    B_1_dot = get_B_dot(r_1, v_1, l[0])  # (bs, 3, 2)
    B_2_dot = get_B_dot(r_2, v_2, l[1])  # (bs, 3, 2)
    
    # Kane's method
    # Define M matrix for slung payload
    M = torch.zeros(bs, 7, 7).type(x.type())
    M11 = (m_p + m_q[0] + m_q[1]) * torch.eye(3).repeat(bs, 1, 1).type(x.type())  # (bs, 3, 3)
    M12 = m_q[0] * B_1
    M13 = m_q[1] * B_2
    M22 = m_q[0] * torch.bmm(B_1_T, B_1)
    M23 = torch.zeros(bs, 2, 2).type(x.type())
    M33 = m_q[1] * torch.bmm(B_2_T, B_2)
     
    # Concactenate M matrix: (bs, 6, 6)
    M = torch.cat([
        torch.cat([M11, M12, M13], dim=2),
        torch.cat([M12.transpose(1, 2), M22, M23], dim=2),
        torch.cat([M13.transpose(1, 2), M23.transpose(1, 2), M33], dim=2)
    ], dim=1)
   
    # Compute C matrix
    C = torch.zeros(bs, 7, 7).type(x.type())
    C11 = torch.zeros(bs, 3, 3).type(x.type())
    C12 = m_q[0] * B_1_dot
    C13 = m_q[1] * B_2_dot
    C21 = torch.zeros(bs, 2, 3).type(x.type())
    C22 = m_q[0] * torch.bmm(B_1_T, B_1_dot)
    C23 = torch.zeros(bs, 2, 2).type(x.type())
    C31 = torch.zeros(bs, 2, 3).type(x.type())
    C32 = torch.zeros(bs, 2, 2).type(x.type())
    C33 = m_q[1] * torch.bmm(B_2_T, B_2_dot)
    
    C = torch.cat([
        torch.cat([C11, C12, C13], dim=2),
        torch.cat([C21, C22, C23], dim=2),
        torch.cat([C31, C32, C33], dim=2)
    ], dim=1)
    
    # Compute G matrix
    F_g = torch.zeros(bs, 7, 1).type(x.type())
    G1 = torch.zeros(bs, 3, 1).type(x.type())
    g_1_element = torch.tensor([0, -torch.tan(theta), 1]).repeat(bs, 1, 1).type(x.type()).transpose(1, 2)  # (bs, 3, 1)
    g_2_element = torch.tensor([0, torch.tan(theta), 1]).repeat(bs, 1, 1).type(x.type()).transpose(1, 2)  # (bs, 3, 1)
    G2 = 0.5 * m_p * g * torch.bmm(B_1_T, g_1_element)  # (bs, 3, 1)
    G3 = 0.5 * m_p * g * torch.bmm(B_2_T, g_2_element)  # (bs, 3, 1)
    F_g = torch.cat([G1, G2, G3], dim=1)
    
    # Compute the force due to gravity
    vel = torch.cat([v_p, v_1, v_2], dim=1)  # (bs, 7, 1)
    f = torch.zeros(bs, num_dim_x, 1).type(x.type())
    f[:, 0:7, 0] = vel.squeeze(-1)
    f[:, 7:14, 0] = torch.linalg.solve(M, F_g - torch.bmm(C, vel)).squeeze(-1)
    
    return f


def DfDx_func(x):
    raise NotImplemented('NotImplemented')


def B_func(x):
    bs = x.shape[0]
    r_p_x, r_p_y, r_p_z, r_1_x, r_1_y, r_2_x, r_2_y, v_p_x, v_p_y, v_p_z, v_1_x, v_1_y, v_2_x, v_2_y = [x[:,i,0] for i in range(num_dim_x)]  # For state reversal
    
    # Define r_p, v_p vector
    r_p = torch.stack([r_p_x, r_p_y, r_p_z], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    v_p = torch.stack([v_p_x, v_p_y, v_p_z], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    
    # Define r_1, v_1 vector
    r_1 = torch.stack([r_1_x, r_1_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    v_1 = torch.stack([v_1_x, v_1_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    
    # Define r_2, v_2 vector
    r_2 = torch.stack([r_2_x, r_2_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    v_2 = torch.stack([v_2_x, v_2_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    
    # Define B and B_dot matrices
    B_1 = get_B(r_1, l[0])  # (bs, 3, 2)
    B_2 = get_B(r_2, l[1])  # (bs, 3, 2)
    B_1_T = B_1.transpose(1, 2)
    B_2_T = B_2.transpose(1, 2) 
    
    # Kane's method
    # Define M matrix for slung payload
    M = torch.zeros(bs, 7, 7).type(x.type())
    M11 = (m_p + m_q[0] + m_q[1]) * torch.eye(3).repeat(bs, 1, 1).type(x.type())  # (bs, 3, 3)
    M12 = m_q[0] * B_1
    M13 = m_q[1] * B_2
    M22 = m_q[0] * torch.bmm(B_1_T, B_1)
    M23 = torch.zeros(bs, 2, 2).type(x.type())
    M33 = m_q[1] * torch.bmm(B_2_T, B_2)
     
    # Concactenate M matrix: (bs, 6, 6)
    M = torch.cat([
        torch.cat([M11, M12, M13], dim=2),
        torch.cat([M12.transpose(1, 2), M22, M23], dim=2),
        torch.cat([M13.transpose(1, 2), M23.transpose(1, 2), M33], dim=2)
    ], dim=1)
    
    H = torch.zeros(bs, 7, num_dim_control).type(x.type())
    H11 = torch.eye(3).repeat(bs, 1, 1).type(x.type())  # (bs, 3, 3)
    H12 = torch.eye(3).repeat(bs, 1, 1).type(x.type())  # (bs, 3, 3)
    H21 = B_1_T  # (bs, 2, 3)
    H22 = torch.zeros(bs, 2, 3).type(x.type())
    H31 = torch.zeros(bs, 2, 3).type(x.type())
    H32 = B_2_T  # (bs, 2, 3)
    
    H = torch.cat([
        torch.cat([H11, H12], dim=2),
        torch.cat([H21, H22], dim=2),
        torch.cat([H31, H32], dim=2)
    ], dim=1)

    B = torch.cat([torch.zeros(bs, 7, num_dim_control).type(x.type()), torch.linalg.solve(M, H)], dim=1)
    return B


def DBDx_func(x):
    raise NotImplemented('NotImplemented')


# How to calculate Bbot: ????
def Bbot_func(B):
    # Compute Bbot
    Bbot = []
    for i in range(B.shape[0]):
        gi = B[i]  # num_dim_x x num_dim_control
        # SVD: Bi = U S Vh
        U, S, Vh = torch.linalg.svd(gi, full_matrices=True)
        # Null space: columns of U corresponding to zero singular values
        # For numerical stability, use a tolerance
        tol = 1e-7
        null_mask = S < tol
        if null_mask.sum() == 0:
            # If no exact zeros, take the last (n-m) columns of U
            Bbot_i = U[:, num_dim_control:]
        else:
            Bbot_i = U[:, null_mask]
        Bbot.append(Bbot_i)
    # Stack to shape bs x n x (n-m)
    Bbot = torch.stack(Bbot, dim=0).type(B.type())
    return Bbot
