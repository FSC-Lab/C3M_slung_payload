import torch
import numpy as np
import math

num_dim_x = 24
num_dim_control = 9

g = 9.81
m_p = 1.3  # mass of the payload
J_p = torch.diag(torch.tensor([0.5, 0.5, 0.5])).unsqueeze(0)  # moment of inertia of the payload
m_q = [1.5, 1.5, 1.5]  # mass of the quadrotor
M_q = sum(m_q)  # total mass of the quadrotor
l = [0.98, 0.98, 0.98]  # length of the cable
t = torch.tensor([[1.085, 0, 0],
                  [-0.5425, -0.9396, 0],
                  [-0.5425, 0.9396, 0]]).unsqueeze(0)  # unit vectors in the direction of the cables


def skew_symmetric(v):
    # v: (bs, 3)
    # returns: (bs, 3, 3)
    O = torch.zeros_like(v[:, 0])
    M = torch.stack([
        torch.stack([O, -v[:, 2], v[:, 1]], dim=1),
        torch.stack([v[:, 2], O, -v[:, 0]], dim=1),
        torch.stack([-v[:, 1], v[:, 0], O], dim=1)
    ], dim=1)
    return M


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


def get_R_IP(phi, theta, psi):
    # 3-2-1 (ZYX) Euler angles: psi (yaw, z), theta (pitch, y), phi (roll, x)
    # Each input can be scalar or tensor
    # Compute rotation matrix for each batch
    c_phi = torch.cos(phi)
    s_phi = torch.sin(phi)
    c_theta = torch.cos(theta)
    s_theta = torch.sin(theta)
    c_psi = torch.cos(psi)
    s_psi = torch.sin(psi)

    # Each element is (bs,)
    R11 = c_psi * c_theta
    R12 = c_psi * s_theta * s_phi - s_psi * c_phi
    R13 = c_psi * s_theta * c_phi + s_psi * s_phi
    R21 = s_psi * c_theta
    R22 = s_psi * s_theta * s_phi + c_psi * c_phi
    R23 = s_psi * s_theta * c_phi - c_psi * s_phi
    R31 = -s_theta
    R32 = c_theta * s_phi
    R33 = c_theta * c_phi

    # Stack into rotation matrix: (bs, 3, 3)
    R_IP = torch.stack([
        torch.stack([R11, R12, R13], dim=1),
        torch.stack([R21, R22, R23], dim=1),
        torch.stack([R31, R32, R33], dim=1)
    ], dim=1)
    return R_IP


def get_S_B(phi, theta):
    # Compute the S_B_inv matrix for Euler angle rates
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
    return S_B_inv



def f_func(x):
    # x: bs x n x 1
    # f: bs x n x 1
    bs = x.shape[0]
    r_p_x, r_p_y, r_p_z, phi_p, theta_p, psi_p, r_1_x, r_1_y, r_2_x, r_2_y, r_3_x, r_3_y, v_p_x, v_p_y, v_p_z, omega_p_x, omega_p_y, omega_p_z, v_1_x, v_1_y, v_2_x, v_2_y , v_3_x, v_3_y = [x[:,i,0] for i in range(num_dim_x)]  # For state reversal
    
    # Define r_p, v_p vector
    r_p = torch.stack([r_p_x, r_p_y, r_p_z], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    v_p = torch.stack([v_p_x, v_p_y, v_p_z], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    
    # Define euler_p and omega_p vector
    euler_p = torch.stack([phi_p, theta_p, psi_p], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    omega_p = torch.stack([omega_p_x, omega_p_y, omega_p_z], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    omega_cross = skew_symmetric(omega_p.squeeze(-1))  # (bs, 3, 3)
    
    # Define r_1, v_1 vector
    r_1 = torch.stack([r_1_x, r_1_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    v_1 = torch.stack([v_1_x, v_1_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    
    # Define r_2, v_2 vector
    r_2 = torch.stack([r_2_x, r_2_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    v_2 = torch.stack([v_2_x, v_2_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    
    # Define r_3, v_3 vector
    r_3 = torch.stack([r_3_x, r_3_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    v_3 = torch.stack([v_3_x, v_3_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    
    # Define B and B_dot matrices
    B_1 = get_B(r_1, l[0])  # (bs, 3, 2)
    B_2 = get_B(r_2, l[1])  # (bs, 3, 2)
    B_3 = get_B(r_3, l[2])  # (bs, 3, 2)
    B_1_T = B_1.transpose(1, 2)
    B_2_T = B_2.transpose(1, 2)
    B_3_T = B_3.transpose(1, 2)
    B_1_dot = get_B_dot(r_1, v_1, l[0])  # (bs, 3, 2)
    B_2_dot = get_B_dot(r_2, v_2, l[1])  # (bs, 3, 2)
    B_3_dot = get_B_dot(r_3, v_3, l[2])  # (bs, 3, 2)
    
    # Get rotation matrix and S_B_inv
    R_IP = get_R_IP(phi_p, theta_p, psi_p)  # (bs, 3, 3)
    S_B_inv = get_S_B(phi_p, theta_p)  # (bs, 3, 3)
    R_PI = R_IP.transpose(1, 2)  # (bs, 3, 3)
    
    # Define kinematics
    t1_cross = skew_symmetric(t[:, 0, :]).type(x.type())  # skew-symmetric matrix for the first cable
    t2_cross = skew_symmetric(t[:, 1, :]).type(x.type())  # skew-symmetric matrix for the second cable
    t3_cross = skew_symmetric(t[:, 2, :]).type(x.type())  # skew-symmetric matrix for the third cable
    J_q = -(m_q[0]*torch.bmm(t1_cross, t1_cross) + m_q[0]*torch.bmm(t2_cross, t2_cross) + m_q[2]*torch.bmm(t3_cross, t3_cross))
    A = m_q[0]*t1_cross + m_q[1]*t2_cross + m_q[2]*t3_cross  # A matrix for the quadrotor
    
    # Kane's method
    # Define M matrix for slung payload
    M_11 = (m_p + M_q) * torch.eye(3).repeat(bs, 1, 1).type(x.type())  # (bs, 3, 3)
    M_12 = torch.bmm(R_IP, A.repeat(bs, 1, 1).transpose(1, 2))  # (bs, 3, 3)
    M_13 = m_q[0] * B_1
    M_14 = m_q[1] * B_2
    M_15 = m_q[2] * B_3
    M_22 = (J_p.type(x.type()) + J_q).repeat(bs, 1, 1)  # (bs, 3, 3)
    M_23 = m_q[0] * torch.bmm(torch.bmm(t1_cross.repeat(bs, 1, 1), R_PI), B_1)
    M_24 = m_q[1] * torch.bmm(torch.bmm(t2_cross.repeat(bs, 1, 1), R_PI), B_2)
    M_25 = m_q[2] * torch.bmm(torch.bmm(t3_cross.repeat(bs, 1, 1), R_PI), B_3)
    M_33 = m_q[0] * torch.bmm(B_1_T, B_1)
    M_44 = m_q[1] * torch.bmm(B_2_T, B_2)
    M_55 = m_q[2] * torch.bmm(B_3_T, B_3)
    
    # Concatenate M matrix: (bs, 12, 12)
    M = torch.zeros(bs, 12, 12).type(x.type())
    M[:, 0:3, 0:3] = M_11
    M[:, 0:3, 3:6] = M_12
    M[:, 0:3, 6:8] = M_13
    M[:, 0:3, 8:10] = M_14
    M[:, 0:3, 10:12] = M_15
    M[:, 3:6, 0:3] = M_12.transpose(1, 2)
    M[:, 3:6, 3:6] = M_22
    M[:, 3:6, 6:8] = M_23
    M[:, 3:6, 8:10] = M_24
    M[:, 3:6, 10:12] = M_25
    M[:, 6:8, 0:3] = M_13.transpose(1, 2)
    M[:, 6:8, 3:6] = M_23.transpose(1, 2)
    M[:, 8:10, 0:3] = M_14.transpose(1, 2)
    M[:, 8:10, 3:6] = M_24.transpose(1, 2)
    M[:, 10:12, 0:3] = M_15.transpose(1, 2)
    M[:, 10:12, 3:6] = M_25.transpose(1, 2)
    M[:, 6:8, 6:8] = M_33
    M[:, 8:10, 8:10] = M_44
    M[:, 10:12, 10:12] = M_55
    
    # Define C matrix
    C = torch.zeros(bs, 12, 12).type(x.type())
    C_12 = torch.bmm(torch.bmm(R_IP, omega_cross), A.repeat(bs, 1, 1).transpose(1, 2))  # (bs, 3, 3)
    C_13 = m_q[0] * B_1_dot
    C_14 = m_q[1] * B_2_dot
    C_15 = m_q[2] * B_3_dot
    C_22 = -skew_symmetric(torch.bmm(J_p.repeat(bs, 1, 1).type(x.type()), omega_p).squeeze(-1)) - (
            m_q[0] * torch.bmm(torch.bmm(t1_cross.repeat(bs, 1, 1), omega_cross), t1_cross.repeat(bs, 1, 1)) + 
            m_q[1] * torch.bmm(torch.bmm(t2_cross.repeat(bs, 1, 1), omega_cross), t2_cross.repeat(bs, 1, 1)) + 
            m_q[2] * torch.bmm(torch.bmm(t3_cross.repeat(bs, 1, 1), omega_cross), t3_cross.repeat(bs, 1, 1)))
    C_23 = m_q[0] * torch.bmm(torch.bmm(t1_cross.repeat(bs, 1, 1), R_PI), B_1_dot)
    C_24 = m_q[1] * torch.bmm(torch.bmm(t2_cross.repeat(bs, 1, 1), R_PI), B_2_dot)
    C_25 = m_q[2] * torch.bmm(torch.bmm(t3_cross.repeat(bs, 1, 1), R_PI), B_3_dot)
    C_32 = -m_q[0] * torch.bmm(torch.bmm(torch.bmm(B_1_T, R_IP), omega_cross), t1_cross.repeat(bs, 1, 1))
    C_42 = -m_q[1] * torch.bmm(torch.bmm(torch.bmm(B_2_T, R_IP), omega_cross), t2_cross.repeat(bs, 1, 1))
    C_52 = -m_q[2] * torch.bmm(torch.bmm(torch.bmm(B_3_T, R_IP), omega_cross), t3_cross.repeat(bs, 1, 1))
    C_33 = m_q[0] * torch.bmm(B_1_T, B_1_dot)
    C_44 = m_q[1] * torch.bmm(B_2_T, B_2_dot)
    C_55 = m_q[2] * torch.bmm(B_3_T, B_3_dot)
    
    # Concatenate C matrix: (bs, 12, 12)
    C[:, 0:3, 3:6] = C_12
    C[:, 0:3, 6:8] = C_13
    C[:, 0:3, 8:10] = C_14
    C[:, 0:3, 10:12] = C_15
    C[:, 3:6, 3:6] = C_22
    C[:, 3:6, 6:8] = C_23
    C[:, 3:6, 8:10] = C_24
    C[:, 3:6, 10:12] = C_25
    C[:, 6:8, 3:6] = C_32
    C[:, 6:8, 6:8] = C_33
    C[:, 8:10, 3:6] = C_42
    C[:, 8:10, 8:10] = C_44
    C[:, 10:12, 3:6] = C_52
    C[:, 10:12, 10:12] = C_55
    
    # Define F_g matrix
    F_g = torch.zeros(bs, 12, 1).type(x.type())
    g_I = torch.tensor([0, 0, -g])  # Gravity vector in inertial frame
    # Original system
    # G1 = (m_p + M_q) * torch.eye(3).repeat(bs, 1, 1).type(x.type())  # (bs, 3, 3)
    # G2 = torch.bmm(A.repeat(bs, 1, 1), R_PI)  # (bs, 3, 3)
    # G3 = m_q[0] * B_1_T
    # G4 = m_q[1] * B_2_T
    # G5 = m_q[2] * B_3_T
    # Drone balanced system
    G1 = m_p * torch.eye(3).repeat(bs, 1, 1).type(x.type())  # (bs, 3, 3)
    G2 = torch.zeros(bs, 3, 3).type(x.type())  # (bs, 3, 3)
    G3 = torch.zeros(bs, 2, 3).type(x.type())
    G4 = torch.zeros(bs, 2, 3).type(x.type())
    G5 = torch.zeros(bs, 2, 3).type(x.type())
    
    G = torch.cat([G1, G2, G3, G4, G5], dim=1)  # (bs, 12, 1)
    F_g[:, 0:12, :] = torch.bmm(G, g_I.view(1, 3, 1).expand(bs, 3, 1).type(x.type()))  # (bs, 12, 1)
    
    # Define f vector
    vel = torch.cat([v_p, omega_p, v_1, v_2, v_3], dim=1)  # (bs, 12, 1)
    f = torch.zeros(bs, num_dim_x, 1).type(x.type())
    f[:, 0:12, 0] = vel.squeeze(-1)  # (bs, 12)
    f[:, 3:6, 0] = torch.bmm(S_B_inv, omega_p).squeeze(-1)  # (bs, 3)
    f[:, 12:24, 0] = torch.linalg.solve(M, -torch.bmm(C, vel) + F_g).squeeze(-1)  # (bs, 12)
    
    return f


def DfDx_func(x):
    raise NotImplemented('NotImplemented')


def B_func(x):
    bs = x.shape[0]
    r_p_x, r_p_y, r_p_z, phi_p, theta_p, psi_p, r_1_x, r_1_y, r_2_x, r_2_y, r_3_x, r_3_y, v_p_x, v_p_y, v_p_z, omega_p_x, omega_p_y, omega_p_z, v_1_x, v_1_y, v_2_x, v_2_y , v_3_x, v_3_y = [x[:,i,0] for i in range(num_dim_x)]  # For state reversal
    
    # Define r_p, v_p vector
    r_p = torch.stack([r_p_x, r_p_y, r_p_z], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    v_p = torch.stack([v_p_x, v_p_y, v_p_z], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    
    # Define euler_p and omega_p vector
    euler_p = torch.stack([phi_p, theta_p, psi_p], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    omega_p = torch.stack([omega_p_x, omega_p_y, omega_p_z], dim=1).unsqueeze(-1)  # (bs, 3, 1)
    omega_cross = skew_symmetric(omega_p.squeeze(-1))  # (bs, 3, 3)
    
    # Define r_1, v_1 vector
    r_1 = torch.stack([r_1_x, r_1_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    v_1 = torch.stack([v_1_x, v_1_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    
    # Define r_2, v_2 vector
    r_2 = torch.stack([r_2_x, r_2_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    v_2 = torch.stack([v_2_x, v_2_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    
    # Define r_3, v_3 vector
    r_3 = torch.stack([r_3_x, r_3_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    v_3 = torch.stack([v_3_x, v_3_y], dim=1).unsqueeze(-1) # (bs, 2, 1)
    
    # Define B and B_dot matrices
    B_1 = get_B(r_1, l[0])  # (bs, 3, 2)
    B_2 = get_B(r_2, l[1])  # (bs, 3, 2)
    B_3 = get_B(r_3, l[2])  # (bs, 3, 2)
    B_1_T = B_1.transpose(1, 2)
    B_2_T = B_2.transpose(1, 2)
    B_3_T = B_3.transpose(1, 2)
    B_1_dot = get_B_dot(r_1, v_1, l[0])  # (bs, 3, 2)
    B_2_dot = get_B_dot(r_2, v_2, l[1])  # (bs, 3, 2)
    B_3_dot = get_B_dot(r_3, v_3, l[2])  # (bs, 3, 2)
    
    
    # Get rotation matrix and S_B_inv
    R_IP = get_R_IP(phi_p, theta_p, psi_p)  # (bs, 3, 3)
    S_B_inv = get_S_B(phi_p, theta_p)  # (bs, 3, 3)
    R_PI = R_IP.transpose(1, 2)  # (bs, 3, 3)
    
    # Define kinematics
    t1_cross = skew_symmetric(t[:, 0, :]).type(x.type())  # skew-symmetric matrix for the first cable
    t2_cross = skew_symmetric(t[:, 1, :]).type(x.type())  # skew-symmetric matrix for the second cable
    t3_cross = skew_symmetric(t[:, 2, :]).type(x.type())  # skew-symmetric matrix for the third cable
    J_q = -(m_q[0]*torch.bmm(t1_cross, t1_cross) + m_q[0]*torch.bmm(t2_cross, t2_cross) + m_q[2]*torch.bmm(t3_cross, t3_cross))
    A = m_q[0]*t1_cross + m_q[1]*t2_cross + m_q[2]*t3_cross  # A matrix for the quadrotor
    
    # Kane's method
    # Define M matrix for slung payload
    M_11 = (m_p + M_q) * torch.eye(3).repeat(bs, 1, 1).type(x.type())  # (bs, 3, 3)
    M_12 = torch.bmm(R_IP, A.repeat(bs, 1, 1).transpose(1, 2))  # (bs, 3, 3)
    M_13 = m_q[0] * B_1
    M_14 = m_q[1] * B_2
    M_15 = m_q[2] * B_3
    M_22 = (J_p.type(x.type()) + J_q).repeat(bs, 1, 1)  # (bs, 3, 3)
    M_23 = m_q[0] * torch.bmm(torch.bmm(t1_cross.repeat(bs, 1, 1), R_PI), B_1)
    M_24 = m_q[1] * torch.bmm(torch.bmm(t2_cross.repeat(bs, 1, 1), R_PI), B_2)
    M_25 = m_q[2] * torch.bmm(torch.bmm(t3_cross.repeat(bs, 1, 1), R_PI), B_3)
    M_33 = m_q[0] * torch.bmm(B_1_T, B_1)
    M_44 = m_q[1] * torch.bmm(B_2_T, B_2)
    M_55 = m_q[2] * torch.bmm(B_3_T, B_3)
    
    # Concatenate M matrix: (bs, 12, 12)
    M = torch.zeros(bs, 12, 12).type(x.type())
    M[:, 0:3, 0:3] = M_11
    M[:, 0:3, 3:6] = M_12
    M[:, 0:3, 6:8] = M_13
    M[:, 0:3, 8:10] = M_14
    M[:, 0:3, 10:12] = M_15
    M[:, 3:6, 0:3] = M_12.transpose(1, 2)
    M[:, 3:6, 3:6] = M_22
    M[:, 3:6, 6:8] = M_23
    M[:, 3:6, 8:10] = M_24
    M[:, 3:6, 10:12] = M_25
    M[:, 6:8, 0:3] = M_13.transpose(1, 2)
    M[:, 6:8, 3:6] = M_23.transpose(1, 2)
    M[:, 8:10, 0:3] = M_14.transpose(1, 2)
    M[:, 8:10, 3:6] = M_24.transpose(1, 2)
    M[:, 10:12, 0:3] = M_15.transpose(1, 2)
    M[:, 10:12, 3:6] = M_25.transpose(1, 2)
    M[:, 6:8, 6:8] = M_33
    M[:, 8:10, 8:10] = M_44
    M[:, 10:12, 10:12] = M_55
    
    # Define H matrix
    H = torch.zeros(bs, 12, 9).type(x.type())
    H[:, 0:3, 0:3] = torch.eye(3).unsqueeze(0).expand(bs, -1, -1).type(x.type())  # Quad 1 forces
    H[:, 0:3, 3:6] = torch.eye(3).unsqueeze(0).expand(bs, -1, -1).type(x.type())  # Quad 2 forces
    H[:, 0:3, 6:9] = torch.eye(3).unsqueeze(0).expand(bs, -1, -1).type(x.type())  # Quad 3 forces
    H[:, 3:6, 0:3] = torch.bmm(t1_cross.repeat(bs, 1, 1), R_PI)  # Quad 1 torques
    H[:, 3:6, 3:6] = torch.bmm(t2_cross.repeat(bs, 1, 1), R_PI)  # Quad 2 torques
    H[:, 3:6, 6:9] = torch.bmm(t3_cross.repeat(bs, 1, 1), R_PI)  # Quad 3 torques
    H[:, 6:8, 0:3] = B_1_T  # Cable 1 forces
    H[:, 8:10, 3:6] = B_2_T  # Cable 2 forces
    H[:, 10:12, 6:9] = B_3_T  # Cable 3 forces
    
    B = torch.cat([torch.zeros(bs, 12, 9).type(x.type()), torch.bmm(torch.linalg.inv(M), H)], dim=1)  # (bs, 24, 9)
    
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
