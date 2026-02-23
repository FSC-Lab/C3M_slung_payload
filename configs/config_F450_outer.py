import numpy as np
from utils import temp_seed


X_REF = np.array([0., 0., 0., 0., 0., 0.]).reshape(-1,1)

# for training
X_MIN = np.array([-10., -10., -10., -2.5, -2.5, -2.5]).reshape(-1,1)
X_MAX = np.array([10., 10., 10., 2.5, 2.5, 2.5]).reshape(-1,1)

T_bound = 2.0

UREF_MIN = np.array([-T_bound, -T_bound, -T_bound]).reshape(-1,1)
UREF_MAX = np.array([T_bound, T_bound, T_bound]).reshape(-1,1)

lim_pos_err = 2.0
lim_pos_err_z = 1.0
lim_vel_err = 1.5
XE_MIN = np.array([-lim_pos_err, -lim_pos_err, -lim_pos_err_z, -lim_vel_err, -lim_vel_err, -lim_vel_err]).reshape(-1,1)
XE_MAX = np.array([lim_pos_err, lim_pos_err, lim_pos_err_z, lim_vel_err, lim_vel_err, lim_vel_err]).reshape(-1,1)

# for sampling ref
X_INIT_MIN = np.array([0., 0., 0., 0., 0., 0.])
X_INIT_MAX = np.array([0., 0., 0., 0., 0., 0.])

# for sampling ref
lim_pos_err_init = 1.5
lim_pos_err_z_init = 0.5
lim_vel_err_init = 1.0
XE_INIT_MIN = np.array([-lim_pos_err_init, -lim_pos_err_init, -lim_pos_err_z_init, -lim_vel_err_init, -lim_vel_err_init, -lim_vel_err_init])
XE_INIT_MAX = np.array([lim_pos_err_init, lim_pos_err_init, lim_pos_err_z_init, lim_vel_err_init, lim_vel_err_init, lim_vel_err_init])

time_bound = 60.
time_step = 0.03
t = np.arange(0, time_bound, time_step)

def system_reset(seed):
    SEED_MAX = 10000000
    with temp_seed(int(seed * SEED_MAX)):
        xref_0 = X_INIT_MIN + np.random.rand(len(X_INIT_MIN)) * (X_INIT_MAX - X_INIT_MIN)
        xe_0 = XE_INIT_MIN + np.random.rand(len(XE_INIT_MIN)) * (XE_INIT_MAX - XE_INIT_MIN)
        x_0 = xref_0 + xe_0

        freqs = list(range(1, 11))
        # freqs = []
        weights = np.random.randn(len(freqs), len(UREF_MIN))
        weights = (2. * weights / np.sqrt((weights**2).sum(axis=0, keepdims=True))).tolist()
        uref = []
        for _t in t:
            u = np.array([0., 0., 0.])  # ref        
            # for freq, weight in zip(freqs, weights):
            #     u += np.array([0.1*weight[0] * np.sin(freq * _t/time_bound * 2*np.pi), 0.1*weight[1] * np.sin(freq * _t/time_bound * 2*np.pi), 0, 0])
            # u[1:4] += 0.01*np.random.randn(3)  # For random path
            uref.append(u)

    return x_0, xref_0, uref
