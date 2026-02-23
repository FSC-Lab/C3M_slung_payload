import torch

num_dim_x = 5
num_dim_control = 2
num_dim_noise = 2


def f_func(x):
    # x: bs x n x 1
    # f: bs x n x 1
    bs = x.shape[0]
    _x, _y, v_x, v_y, phi = [x[:,i,0] for i in range(num_dim_x)]

    # Velocities stacked
    vel = torch.stack([v_x, v_y], dim=1)  # (bs, 2)

    # ACcelerations
    g = 9.81

    # Compute f vector
    f = torch.zeros(bs, num_dim_x, 1).type(x.type())
    f[:, 0:2, 0] = vel
    f[:, 3, 0] = -g
        
    return f


def DfDx_func(x):
    raise NotImplemented('NotImplemented')


def B_func(x):
    bs = x.shape[0]
    B = torch.zeros(bs, num_dim_x, num_dim_control).type(x.type())
    B[:, 2, 0] = -torch.sin(x[:,4,0])
    B[:, 3, 0] = torch.cos(x[:,4,0])
    B[:, 4, 1] = 1.0
    return B


def DBDx_func(x):
    raise NotImplemented('NotImplemented')


def Bbot_func(B):
    bs = B.shape[0]
    Bbot = torch.zeros(bs, num_dim_x, num_dim_x-num_dim_control).type(B.type())
    Bbot[:, 0:2, 0:2] = torch.eye(2).view(1, 2, 2).expand(bs, 2, 2).type(B.type())
    Bbot[:, 2, 2] = B[:, 3, 0]
    Bbot[:, 3, 2] = -B[:, 2, 0]
    return Bbot


def B_w_func(x):
    bs = x.shape[0]
    B_w = torch.zeros(bs, num_dim_x, num_dim_noise).type(x.type())