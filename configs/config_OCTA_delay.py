import numpy as np
from utils import temp_seed

m = 1.2
g = 9.81

X_REF = np.array([0., 0., 0., 0., 0., 0., 0., 0., 0., m*g, 0, 0, 0]).reshape(-1,1)

# for training
# X_MIN = np.array([-10., -10., -10., -2.5, -2.5, -2.5, m*g - 3, -np.pi/6, -np.pi/6, -np.pi/6]).reshape(-1,1)
# X_MAX = np.array([10., 10., 10., 2.5, 2.5, 2.5, m*g + 3, np.pi/6, np.pi/6, np.pi/6]).reshape(-1,1)
X_MIN = np.array([-10., -10., -10., -2.5, -2.5, -2.5, -np.pi/3, -np.pi/3, -np.pi/3, 5 + m*g, -4., -4., -4.]).reshape(-1,1)
X_MAX = np.array([10., 10., 10., 2.5, 2.5, 2.5, np.pi/3, np.pi/3, np.pi/3, -5 + m*g, 4., 4., 4.]).reshape(-1,1)

T_bound = 1.
omega_bound = 0.5

UREF_MIN = np.array([-T_bound + m*g, -omega_bound, -omega_bound, -omega_bound]).reshape(-1,1)
UREF_MAX = np.array([T_bound + m*g,  omega_bound, omega_bound, omega_bound]).reshape(-1,1)

lim = 1
XE_MIN = np.array([-lim, -lim, -lim, -lim/2, -lim/2, -lim/2, -lim/10, -lim/10, -lim/10, -lim, -lim/5, -lim/5, -lim/5]).reshape(-1,1)
XE_MAX = np.array([lim, lim, lim, lim/2, lim/2, lim/2, lim/10, lim/10, lim/10, lim, lim/5, lim/5, lim/5]).reshape(-1,1)

# for sampling ref
X_INIT_MIN = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, m*g, 0, 0, 0])
X_INIT_MAX = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, m*g, 0, 0, 0])

# for sampling ref
XE_INIT_MIN = np.array([-0.2, -0.2, -0.2, -0.2, -0.2, -0.2, -0.05, -0.05, -0.05, 0., 0., 0., 0.])
XE_INIT_MAX = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.05, 0.05, 0.05, 0., 0., 0., 0.])

time_bound = 26.
time_step = 0.03
t = np.arange(0, time_bound, time_step)

def system_reset(seed):
    SEED_MAX = 10000000
    with temp_seed(int(seed * SEED_MAX)):
        xref_0 = X_INIT_MIN + np.random.rand(len(X_INIT_MIN)) * (X_INIT_MAX - X_INIT_MIN)
        xe_0 = XE_INIT_MIN + np.random.rand(len(XE_INIT_MIN)) * (XE_INIT_MAX - XE_INIT_MIN)
        x_0 = xref_0 + xe_0

        g = 9.81
        freqs = list(range(1, 11))
        # freqs = []
        weights = np.random.randn(len(freqs), len(UREF_MIN))
        weights = (2. * weights / np.sqrt((weights**2).sum(axis=0, keepdims=True))).tolist()
        uref = []
        for _t in t:
            u = np.array([m*g, 0., 0., 0.])  # ref

            # Try circular path
            # ...
            
            # for freq, weight in zip(freqs, weights):
            #     u += np.array([weight[0] * np.sin(freq * _t/time_bound * 2*np.pi), 0.1*weight[1] * np.sin(freq * _t/time_bound * 2*np.pi), 0.1*weight[2] * np.sin(freq * _t/time_bound * 2*np.pi), 0.1*weight[2] * np.sin(freq * _t/time_bound * 2*np.pi)])
            # u += 0.01*np.random.randn(2)
            uref.append(u)

    return x_0, xref_0, uref
