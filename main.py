import torch
from torch.autograd import grad
import torch.nn.functional as F

import importlib
import numpy as np
import time
from tqdm import tqdm

import os
import sys
sys.path.append('systems')
sys.path.append('configs')
sys.path.append('models')
import argparse

np.random.seed(1024)

parser = argparse.ArgumentParser(description="")
parser.add_argument('--task', type=str,
                        default='CAR', help='Name of the model.')
parser.add_argument('--no_cuda', dest='use_cuda', action='store_false', help='Disable cuda.')
parser.set_defaults(use_cuda=True)
parser.add_argument('--bs', type=int, default=1024, help='Batch size.')
parser.add_argument('--num_train', type=int, default=1024*128, help='Number of samples for training.') # 1024 * 128
parser.add_argument('--num_test', type=int, default=1024*32, help='Number of samples for testing.') # 1024 * 32
parser.add_argument('--lr', dest='learning_rate', type=float, default=0.001, help='Base learning rate.')
parser.add_argument('--epochs', type=int, default=15, help='Number of training epochs.')
parser.add_argument('--lr_step', type=int, default=5, help='')
parser.add_argument('--lambda', type=float, dest='_lambda', default=0.5, help='Convergence rate: lambda')
parser.add_argument('--w_ub', type=float, default=10, help='Upper bound of the eigenvalue of the dual metric.') # Chaged from 30 to 20
parser.add_argument('--w_lb', type=float, default=0.1, help='Lower bound of the eigenvalue of the dual metric.')
parser.add_argument('--log', type=str, help='Path to a directory for storing the log.')
parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from.')

args = parser.parse_args()

# Ensure the log directory exists
os.makedirs(args.log, exist_ok=True)
# Copies all files into log for reference
os.system('cp *.py '+args.log)
os.system('cp -r models/ '+args.log)
os.system('cp -r configs/ '+args.log)
os.system('cp -r systems/ '+args.log)

epsilon = args._lambda * 0.1

config = importlib.import_module('config_'+args.task)
X_MIN = config.X_MIN
X_MAX = config.X_MAX
U_MIN = config.UREF_MIN
U_MAX = config.UREF_MAX
XE_MIN = config.XE_MIN
XE_MAX = config.XE_MAX

system = importlib.import_module('system_'+args.task)
f_func = system.f_func
B_func = system.B_func
num_dim_x = system.num_dim_x
num_dim_control = system.num_dim_control
if hasattr(system, 'Bbot_func'):
    Bbot_func = system.Bbot_func

model = importlib.import_module('model_'+args.task)
get_model = model.get_model

model_W, model_Wbot, model_u_w1, model_u_w2, W_func, u_func = get_model(num_dim_x, num_dim_control, w_lb=args.w_lb, use_cuda=args.use_cuda)

# constructing datasets
def sample_xef():
    return (X_MAX-X_MIN) * np.random.rand(num_dim_x, 1) + X_MIN

def sample_x(xref):
    xe = (XE_MAX-XE_MIN) * np.random.rand(num_dim_x, 1) + XE_MIN
    x = xref + xe
    x[x>X_MAX] = X_MAX[x>X_MAX]
    x[x<X_MIN] = X_MIN[x<X_MIN]
    return x

def sample_uref():
    return (U_MAX-U_MIN) * np.random.rand(num_dim_control, 1) + U_MIN

def sample_full():
    xref = sample_xef()
    uref = sample_uref()
    x = sample_x(xref)
    return (x, xref, uref)

X_tr = [sample_full() for _ in range(args.num_train)]
X_te = [sample_full() for _ in range(args.num_test)]

if 'Bbot_func' not in locals():
    def Bbot_func(B):  # columns of Bbot forms a basis of the null space of B^T
        bs = B.shape[0]
        Bbot = torch.cat((torch.eye(num_dim_x-num_dim_control, num_dim_x-num_dim_control),
            torch.zeros(num_dim_control, num_dim_x-num_dim_control)), dim=0)
        if args.use_cuda:
            Bbot = Bbot.cuda()
        Bbot.unsqueeze(0)
        return Bbot.repeat(bs, 1, 1)

def Jacobian_Matrix(M, x):
    # NOTE that this function assume that data are independent of each other
    # along the batch dimension.
    # M: B x m x m
    # x: B x n x 1
    # ret: B x m x m x n
    bs = x.shape[0]
    m = M.size(-1)
    n = x.size(1)
    J = torch.zeros(bs, m, m, n).type(x.type())
    for i in range(m):
        for j in range(m):
            J[:, i, j, :] = grad(M[:, i, j].sum(), x, create_graph=True)[0].squeeze(-1)
    return J

def Jacobian(f, x):
    # NOTE that this function assume that data are independent of each other
    f = f + 0. * x.sum() # to avoid the case that f is independent of x
    # f: B x m x 1
    # x: B x n x 1
    # ret: B x m x n
    bs = x.shape[0]
    m = f.size(1)
    n = x.size(1)
    J = torch.zeros(bs, m, n).type(x.type())
    for i in range(m):
        J[:, i, :] = grad(f[:, i, 0].sum(), x, create_graph=True)[0].squeeze(-1)
    return J

def weighted_gradients(W, v, x, detach=False):
    # v, x: bs x n x 1
    # DWDx: bs x n x n x n
    assert v.size() == x.size()
    bs = x.shape[0]
    if detach:
        return (Jacobian_Matrix(W, x).detach() * v.view(bs, 1, 1, -1)).sum(dim=3)
    else:
        return (Jacobian_Matrix(W, x) * v.view(bs, 1, 1, -1)).sum(dim=3)

K = 1024
# K = 4096  # For more states?
def loss_pos_matrix_random_sampling(A):
    # A: bs x d x d
    # z: K x d
    z = torch.randn(K, A.size(-1)).cuda()
    z = z / z.norm(dim=1, keepdim=True)
    zTAz = (z.matmul(A) * z.view(1,K,-1)).sum(dim=2).view(-1)
    negative_index = zTAz.detach().cpu().numpy() < 0
    if negative_index.sum()>0:
        negative_zTAz = zTAz[negative_index]
        return -1.0 * (negative_zTAz.mean())
    else:
        return torch.tensor(0.).type(z.type()).requires_grad_()

def loss_pos_matrix_eigen_values(A):
    # A: bs x d x d
    eigv = torch.symeig(A, eigenvectors=True)[0].view(-1)
    negative_index = eigv.detach().cpu().numpy() < 0
    negative_eigv = eigv[negative_index]
    return negative_eigv.norm()

def forward(x, xref, uref, _lambda, verbose=False, acc=False, detach=False):
    # x: bs x n x 1
    bs = x.shape[0]
    W = W_func(x)
    M = torch.inverse(W)
    f = f_func(x)
    B = B_func(x)
    DfDx = Jacobian(f, x)
    DBDx = torch.zeros(bs, num_dim_x, num_dim_x, num_dim_control).type(x.type())
    for i in range(num_dim_control):
        DBDx[:,:,:,i] = Jacobian(B[:,:,i].unsqueeze(-1), x)

    _Bbot = Bbot_func(B)
    u = u_func(x, xref, uref) # u: bs x m x 1 
    K = Jacobian(u, x)

    A = DfDx + sum([u[:, i, 0].unsqueeze(-1).unsqueeze(-1) * DBDx[:, :, :, i] for i in range(num_dim_control)])
    dot_x = f + B.matmul(u)
    dot_M = weighted_gradients(M, dot_x, x, detach=detach) # DMDt
    dot_W = weighted_gradients(W, dot_x, x, detach=detach) # DWDt
    if detach:
        Contraction = dot_M + (A + B.matmul(K)).transpose(1,2).matmul(M.detach()) + M.detach().matmul(A + B.matmul(K)) + 2 * _lambda * M.detach()
        # Contraction = W.detach().matmul(Contraction).matmul(W.detach())
    else:
        Contraction = dot_M + (A + B.matmul(K)).transpose(1,2).matmul(M) + M.matmul(A + B.matmul(K)) + 2 * _lambda * M
        # Contraction = W.matmul(Contraction).matmul(W)
    # C1
    C1_inner = - weighted_gradients(W, f, x) + DfDx.matmul(W) + W.matmul(DfDx.transpose(1,2)) + 2 * _lambda * W
    C1_LHS_1 = _Bbot.transpose(1,2).matmul(C1_inner).matmul(_Bbot) # this has to be a negative definite matrix

    # C2
    C2_inners = []
    C2s = []
    for j in range(num_dim_control):
        C2_inner = weighted_gradients(W, B[:,:,j].unsqueeze(-1), x) - (DBDx[:,:,:,j].matmul(W) + W.matmul(DBDx[:,:,:,j].transpose(1,2)))
        C2 = _Bbot.transpose(1,2).matmul(C2_inner).matmul(_Bbot)
        C2_inners.append(C2_inner)
        C2s.append(C2)

    loss = 0
    loss += loss_pos_matrix_random_sampling(-Contraction - epsilon * torch.eye(Contraction.shape[-1]).unsqueeze(0).type(x.type()))
    loss += loss_pos_matrix_random_sampling(-C1_LHS_1 - epsilon * torch.eye(C1_LHS_1.shape[-1]).unsqueeze(0).type(x.type()))
    loss += loss_pos_matrix_random_sampling(args.w_ub * torch.eye(W.shape[-1]).unsqueeze(0).type(x.type()) - W)
    loss += 1. * sum([1.*(C2**2).reshape(bs,-1).sum(dim=1).mean() for C2 in C2s])
    
    # # Control barrier function loss term for 1D point mass velocity limit
    v_max = 1.5
    alpha = 0.1
    v = x[:,1,:]
    u0 = u[:,0,:]
    barrier_penalty = 1. * torch.relu(2*v*u0 - alpha*(v_max**2 - v**2)).mean()
    # if epoch >= 5:
    #     loss += barrier_penalty

    # # Control barrier function loss term for planar quadrotor roll angle limit
    # phi_max = torch.tensor([np.pi / 6]).type(x.type())  # 30 degrees
    # alpha = 0.5
    # phi = x[:,4,:]
    # phi_dot = u[:,1,:]
    # barrier_penalty = 1. * torch.relu(torch.sin(phi)*phi_dot - alpha*(torch.cos(phi) - torch.cos(phi_max))).mean()
    # loss += barrier_penalty

    # Add a penalty for control inputs larger than 3
    control_penalty = torch.relu(u.abs() - 10).sum(dim=1).mean()
    # loss += 1. * control_penalty

    if verbose:
        print(torch.symeig(Contraction)[0].min(dim=1)[0].mean(), torch.symeig(Contraction)[0].max(dim=1)[0].mean(), torch.symeig(Contraction)[0].mean())
    if acc:
        return loss, ((torch.linalg.eigvalsh(Contraction, UPLO='L') >= 0).sum(dim=1) == 0).cpu().detach().numpy(), ((torch.linalg.eigvalsh(C1_LHS_1, UPLO='L') >= 0).sum(dim=1) == 0).cpu().detach().numpy(), sum([1.*(C2**2).reshape(bs,-1).sum(dim=1).mean() for C2 in C2s]).item(), control_penalty.item(), barrier_penalty.item()
    else:
        return loss, None, None, None, None, None

optimizer = torch.optim.Adam(list(model_W.parameters()) + list(model_Wbot.parameters()) + list(model_u_w1.parameters()) + list(model_u_w2.parameters()), lr=args.learning_rate)

def trainval(X, bs=args.bs, train=True, _lambda=args._lambda, acc=False, detach=False): # trainval a set of x
    # torch.autograd.set_detect_anomaly(True)

    if train:
        indices = np.random.permutation(len(X))
    else:
        indices = np.array(list(range(len(X))))

    total_loss = 0
    total_p1 = 0
    total_p2 = 0
    total_l3 = 0
    total_c4 = 0
    total_b5 = 0

    if train:
        _iter = tqdm(range(len(X) // bs))
    else:
        _iter = range(len(X) // bs)
    for b in _iter:
        start = time.time()
        x = []; xref = []; uref = []; 
        for id in indices[b*bs:(b+1)*bs]:
            if args.use_cuda:
                x.append(torch.from_numpy(X[id][0]).float().cuda())
                xref.append(torch.from_numpy(X[id][1]).float().cuda())
                uref.append(torch.from_numpy(X[id][2]).float().cuda())
            else:
                x.append(torch.from_numpy(X[id][0]).float())
                xref.append(torch.from_numpy(X[id][1]).float())
                uref.append(torch.from_numpy(X[id][2]).float())

        x, xref, uref = (torch.stack(d).detach() for d in (x, xref, uref))
        x = x.requires_grad_()

        start = time.time()

        loss, p1, p2, l3, c4, b5 = forward(x, xref, uref, _lambda=_lambda, verbose=False if not train else False, acc=acc, detach=detach)

        start = time.time()
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # print('backward(): %.3f s'%(time.time() - start))

        total_loss += loss.item() * x.shape[0]
        if acc:
            total_p1 += p1.sum()
            total_p2 += p2.sum()
            total_l3 += l3 * x.shape[0]
            total_c4 += c4 * x.shape[0]
            total_b5 += b5 * x.shape[0]
    return total_loss / len(X), total_p1 / len(X), total_p2 / len(X), total_l3/ len(X), total_c4 / len(X), total_b5 / len(X)


best_acc = 0

def adjust_learning_rate(optimizer, epoch):
    """Sets the learning rate to the initial LR decayed by every args.lr_step epochs"""
    lr = args.learning_rate * (0.1 ** (epoch // args.lr_step))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


start_epoch = 0
if args.resume is not None:
    print(f"Resuming from checkpoint: {args.resume}")
    checkpoint = torch.load(args.resume, map_location='cpu')
    model_W.load_state_dict(checkpoint['model_W'])
    model_Wbot.load_state_dict(checkpoint['model_Wbot'])
    model_u_w1.load_state_dict(checkpoint['model_u_w1'])
    model_u_w2.load_state_dict(checkpoint['model_u_w2'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    start_epoch = checkpoint['epoch'] + 1
    precs = checkpoint['precs']
    print("Loaded model with loss/p1/p2/l3/c4: ", precs)

for epoch in range(start_epoch, args.epochs):   
    adjust_learning_rate(optimizer, epoch)
    loss, _, _, _, _, _ = trainval(X_tr, train=True, _lambda=args._lambda, acc=False, detach=True if epoch < args.lr_step else False)
    print("Training loss: ", loss)
    loss, p1, p2, l3, c4, b5 = trainval(X_te, train=False, _lambda=0., acc=True, detach=False)
    print("Epoch %d: Testing loss/p1/p2/l3/c4/b5: "%epoch, loss, p1, p2, l3, c4, b5)  # Ideal: 0 (total loss), 1 (probability of contraction condition being satisfied), 1 (probability of C1 being satisfied), 0 (mean of C2), 0 (mean of control penalty)

    if p1+p2 >= best_acc:
        best_acc = p1 + p2
        filename = args.log+'/model_best.pth.tar'
        filename_controller = args.log+'/controller_best.pth.tar'
        torch.save({
            'args': args,
            'precs': (loss, p1, p2, l3, c4, b5),
            'model_W': model_W.state_dict(),
            'model_Wbot': model_Wbot.state_dict(),
            'model_u_w1': model_u_w1.state_dict(),
            'model_u_w2': model_u_w2.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch
        }, filename)
        torch.save(u_func, filename_controller)

        
# optimizer_LBFGS = torch.optim.LBFGS(list(model_W.parameters()) + list(model_Wbot.parameters()) + list(model_u_w1.parameters()) + list(model_u_w2.parameters()), lr=0.1, max_iter=20, history_size=10, line_search_fn='strong_wolfe')
# X_tr_lbfgs = X_tr[:len(X_tr)//4]  # Use portion of the training data for L-BFGS

# def lbfgs_closure():
#     optimizer_LBFGS.zero_grad()
#     loss = compute_batch_loss(X_tr_lbfgs, _lambda=args._lambda, acc=False, detach=False)
#     print("L-BFGS loss: ", loss.item())
#     loss.backward()
#     return loss

# def compute_batch_loss(X, _lambda=args._lambda, acc=False, detach=False):
#     x = []; xref = []; uref = []; 
#     for id in range(len(X)):
#         if args.use_cuda:
#             x.append(torch.from_numpy(X[id][0]).float().cuda())
#             xref.append(torch.from_numpy(X[id][1]).float().cuda())
#             uref.append(torch.from_numpy(X[id][2]).float().cuda())
#         else:
#             x.append(torch.from_numpy(X[id][0]).float())
#             xref.append(torch.from_numpy(X[id][1]).float())
#             uref.append(torch.from_numpy(X[id][2]).float())

#     x, xref, uref = (torch.stack(d).detach() for d in (x, xref, uref))
#     x = x.requires_grad_()

#     loss, p1, p2, l3, c4, b5 = forward(x, xref, uref, _lambda=_lambda, verbose=False, acc=acc, detach=detach)
#     return loss

# print("Starting L-BFGS optimization...")

# optimizer_LBFGS.step(lbfgs_closure)

# loss, p1, p2, l3, c4, b5 = trainval(X_te, train=False, _lambda=0., acc=True, detach=False)
# print("Epoch %d: Testing loss/p1/p2/l3/c4/b5: "%epoch, loss, p1, p2, l3, c4, b5)  # Ideal: 0 (total loss), 1 (probability of contraction condition being satisfied), 1 (probability of C1 being satisfied), 0 (mean of C2), 0 (mean of control penalty)

# filename = args.log+'/model_best.pth.tar'
# filename_controller = args.log+'/controller_best.pth.tar'
# torch.save({
#     'args': args,
#     'precs': (loss, p1, p2, l3, c4, b5),
#     'model_W': model_W.state_dict(),
#     'model_Wbot': model_Wbot.state_dict(),
#     'model_u_w1': model_u_w1.state_dict(),
#     'model_u_w2': model_u_w2.state_dict(),
#     'optimizer': optimizer.state_dict(),
#     'epoch': epoch
# }, filename)
# torch.save(u_func, filename_controller)

# print("Finished L-BFGS optimization")
