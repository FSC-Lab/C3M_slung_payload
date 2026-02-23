import torch

num_dim_x = 6
num_dim_control = 3
num_dim_noise = 3


def f_func(x):
    # x: bs x n x 1
    # f: bs x n x 1
    bs = x.shape[0]
    _x, _y, _z, v_x, v_y, v_z = [x[:,i,0] for i in range(num_dim_x)]

    # Velocities stacked
    vel = torch.stack([v_x, v_y, v_z], dim=1)  # (bs, 3)

    # Compute f vector
    f = torch.zeros(bs, num_dim_x, 1).type(x.type())
    f[:, 0:3, 0] = vel
        
    return f


def DfDx_func(x):
    raise NotImplemented('NotImplemented')


def B_func(x):
    bs = x.shape[0]
    B = torch.zeros(bs, num_dim_x, num_dim_control).type(x.type())
    B[:, 3:6, :] = torch.eye(3).view(1, 3, 3).expand(bs, 3, 3).type(x.type())
    return B


def DBDx_func(x):
    raise NotImplemented('NotImplemented')


def Bbot_func(B):
    bs = B.shape[0]
    Bbot = torch.zeros(bs, num_dim_x, num_dim_control).type(B.type())
    Bbot[:, 0:3, :] = torch.eye(3).view(1, 3, 3).expand(bs, 3, 3).type(B.type())
    return Bbot


def B_w_func(x):
    bs = x.shape[0]
    B_w = torch.zeros(bs, num_dim_x, num_dim_noise).type(x.type())