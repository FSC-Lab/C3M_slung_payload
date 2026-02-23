import torch
from torch import nn
from torch.autograd import grad
import numpy as np

effective_dim_start = 1
effective_dim_end = 2

u_max = 3.0
saturation_factor = 0.1 

class U_FUNC(nn.Module):
    """docstring for U_FUNC."""

    def __init__(self, model_u_w1, model_u_w2, num_dim_x, num_dim_control):
        super(U_FUNC, self).__init__()
        self.model_u_w1 = model_u_w1
        self.model_u_w2 = model_u_w2
        self.num_dim_x = num_dim_x
        self.num_dim_control = num_dim_control

    def forward(self, x, xstar, uref):
        # x: B x n x 1
        # u: B x m x 1
        bs = x.shape[0]

        w1 = self.model_u_w1(torch.cat([x[:,effective_dim_start:effective_dim_end,:],(xstar)[:,effective_dim_start:effective_dim_end,:]],dim=1).squeeze(-1)).reshape(bs, -1, self.num_dim_x)
        w2 = self.model_u_w2(torch.cat([x[:,effective_dim_start:effective_dim_end,:],(xstar)[:,effective_dim_start:effective_dim_end,:]],dim=1).squeeze(-1)).reshape(bs, self.num_dim_control, -1)

        # Compute control action with proper scaling
        xe = x - xstar
        u_raw = w2.matmul(torch.tanh(w1.matmul(xe)))

        # Use soft saturation function tanh
        # u = u_max * torch.tanh(u_raw * saturation_factor) + uref
        u = u_raw + uref

        return u

def get_model(num_dim_x, num_dim_control, w_lb, use_cuda = False):
    model_Wbot = torch.nn.Sequential(
        torch.nn.Linear(1, 128, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(128, (num_dim_x-num_dim_control) ** 2, bias=False))

    dim = effective_dim_end - effective_dim_start
    model_W = torch.nn.Sequential(
        torch.nn.Linear(dim, 128, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(128, num_dim_x * num_dim_x, bias=False))

    c = 3 * num_dim_x
    model_u_w1 = torch.nn.Sequential(
        torch.nn.Linear(2*dim, 128, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(128, c*num_dim_x, bias=True))

    model_u_w2 = torch.nn.Sequential(
        torch.nn.Linear(2*dim, 128, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(128, num_dim_control*c, bias=True))

    if use_cuda:
        model_W = model_W.cuda()
        model_Wbot = model_Wbot.cuda()
        model_u_w1 = model_u_w1.cuda()
        model_u_w2 = model_u_w2.cuda()

    def W_func(x):
        bs = x.shape[0]
        x = x.squeeze(-1)

        W = model_W(x[:,effective_dim_start:effective_dim_end]).view(bs, num_dim_x, num_dim_x)
        Wbot = model_Wbot(torch.ones(bs, 1).type(x.type())).view(bs, num_dim_x-num_dim_control, num_dim_x-num_dim_control)
        W[:, 0:num_dim_x-num_dim_control, 0:num_dim_x-num_dim_control] = Wbot
        W[:, num_dim_x-num_dim_control::, 0:num_dim_x-num_dim_control] = 0

        # W = model_W(x[:, effective_dim_start:effective_dim_end]).view(bs, num_dim_x, num_dim_x)

        W = W.transpose(1,2).matmul(W)
        W = W + w_lb * torch.eye(num_dim_x).view(1, num_dim_x, num_dim_x).type(x.type())
        return W

    u_func = U_FUNC(model_u_w1, model_u_w2, num_dim_x, num_dim_control)

    return model_W, model_Wbot, model_u_w1, model_u_w2, W_func, u_func


# import torch
# from torch import nn
# from torch.autograd import grad
# import numpy as np

# # States that are used in the model
# effective_dim_start = 0
# effective_dim_end = 2


# class U_FUNC(nn.Module):
#     """docstring for U_FUNC."""

#     def __init__(self, model_u_w1, model_u_w2, num_dim_x, num_dim_control):
#         super(U_FUNC, self).__init__()
#         self.model_u_w1 = model_u_w1
#         self.model_u_w2 = model_u_w2
#         self.num_dim_x = num_dim_x
#         self.num_dim_control = num_dim_control

#     def forward(self, x, xe, uref):
#         # x: B x n x 1
#         # u: B x m x 1
#         bs = x.shape[0]

#         w1 = self.model_u_w1(torch.cat([x[:,effective_dim_start:effective_dim_end,:],(x-xe)[:,effective_dim_start:effective_dim_end,:]],dim=1).squeeze(-1)).reshape(bs, -1, self.num_dim_x)
#         w2 = self.model_u_w2(torch.cat([x[:,effective_dim_start:effective_dim_end,:],(x-xe)[:,effective_dim_start:effective_dim_end,:]],dim=1).squeeze(-1)).reshape(bs, self.num_dim_control, -1)
#         u = 3*torch.tanh(w2.matmul(torch.tanh(w1.matmul(xe)))) + uref

#         return u


# def get_model(num_dim_x, num_dim_control, w_lb, use_cuda=False):
#     dim = effective_dim_end - effective_dim_start
#     model_Wbot = torch.nn.Sequential(
#         torch.nn.Linear(dim-num_dim_control, 128, bias=True),
#         torch.nn.Tanh(),
#         torch.nn.Linear(128, (num_dim_x-num_dim_control) ** 2, bias=False))

#     model_W = torch.nn.Sequential(
#         torch.nn.Linear(dim, 128, bias=True),
#         torch.nn.Tanh(),
#         torch.nn.Linear(128, num_dim_x * num_dim_x, bias=False))

#     c = 3 * num_dim_x
#     model_u_w1 = torch.nn.Sequential(
#         torch.nn.Linear(2*dim, 128, bias=True),
#         torch.nn.Tanh(),
#         torch.nn.Linear(128, c*num_dim_x, bias=True))

#     model_u_w2 = torch.nn.Sequential(
#         torch.nn.Linear(2*dim, 128, bias=True),
#         torch.nn.Tanh(),
#         torch.nn.Linear(128, num_dim_control*c, bias=True))

#     if use_cuda:
#         model_W = model_W.cuda()
#         model_Wbot = model_Wbot.cuda()
#         model_u_w1 = model_u_w1.cuda()
#         model_u_w2 = model_u_w2.cuda()

#     def W_func(x):
#         bs = x.shape[0]
#         x = x.squeeze(-1)

#         W = model_W(x[:, effective_dim_start:effective_dim_end]).view(bs, num_dim_x, num_dim_x)
        
#         # Assuming the B(x) is structured as follows:
#         # B(x) = [0, b(x)], where b(x) is invertible
#         Wbot = model_Wbot(x[:, effective_dim_start:effective_dim_end-num_dim_control]).view(bs, num_dim_x-num_dim_control, num_dim_x-num_dim_control)
#         W[:, 0:num_dim_x-num_dim_control, 0:num_dim_x-num_dim_control] = Wbot
#         W[:, num_dim_x-num_dim_control::, 0:num_dim_x-num_dim_control] = 0

#         W = W.transpose(1,2).matmul(W)
#         W = W + w_lb * torch.eye(num_dim_x).view(1, num_dim_x, num_dim_x).type(x.type())
        
#         return W

#     u_func = U_FUNC(model_u_w1, model_u_w2, num_dim_x, num_dim_control)

#     return model_W, model_Wbot, model_u_w1, model_u_w2, W_func, u_func
