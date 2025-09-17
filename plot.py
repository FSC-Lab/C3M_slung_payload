from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from np2pth import get_system_wrapper, get_controller_wrapper

import importlib
from utils import EulerIntegrate, RK4, RK4_UDE
import time

import os
import sys
sys.path.append('systems')
sys.path.append('configs')
sys.path.append('models')
import argparse

SMALL_SIZE = 8
MEDIUM_SIZE = 10
BIGGER_SIZE = 13
HUGE_SIZE = 25

plt.rc('font', size=BIGGER_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=HUGE_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=HUGE_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=15)    # fontsize of the tick labels
plt.rc('ytick', labelsize=15)    # fontsize of the tick labels
plt.rc('legend', fontsize=20)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title
plt.rc('axes', axisbelow=True)

left = 0.14  # the left side of the subplots of the figure
right = 0.98   # the right side of the subplots of the figure
bottom = 0.17  # the bottom of the subplots of the figure
top = 0.925     # the top of the subplots of the figure

parser = argparse.ArgumentParser(description="")
parser.add_argument('--task', type=str,
                        default='CAR')
parser.add_argument('--pretrained', type=str)
parser.add_argument('--plot_type', type=str, default='2D')
parser.add_argument('--plot_dims', nargs='+', type=int, default=[0,1])
parser.add_argument('--nTraj', type=int, default=10)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--sigma', type=float, default=0.)
parser.add_argument('--save_path', type=str, default=None, help="Path to save the plot image")
args = parser.parse_args()

np.random.seed(args.seed)

system = importlib.import_module('system_'+args.task)
f, B, B_w, _, num_dim_x, num_dim_control, num_dim_noise = get_system_wrapper(system)
controller = get_controller_wrapper(args.pretrained + '/controller_best.pth.tar')

if __name__ == '__main__':
    config = importlib.import_module('config_'+args.task)
    t = config.t
    time_bound = config.time_bound
    time_step = config.time_step
    XE_INIT_MIN = config.XE_INIT_MIN
    XE_INIT_MAX = config.XE_INIT_MAX

    x_0, xstar_0, ustar = config.system_reset(np.random.rand())
    ustar = [u.reshape(-1,1) for u in ustar]
    xstar_0 = xstar_0.reshape(-1,1)
    xstar, _ = RK4_UDE(None, f, B, B_w, num_dim_noise, None, ustar, xstar_0, time_bound, time_step, with_tracking=False)
    # xstar, _ = EulerIntegrate(None, f, B, None, ustar, xstar_0, time_bound, time_step, with_tracking=False)
    # xstar, _ = RK4(None, f, B, None, ustar, xstar_0, time_bound, time_step, with_tracking=False)

    fig = plt.figure(figsize=(8.0, 5.0))
    if args.plot_type=='3D':
        # ax = fig.gca(projection='3d')
        ax = fig.add_subplot(111, projection='3d')
    else:
        ax = fig.gca()

    if args.plot_type == 'time':
        cmap = plt.get_cmap('plasma')
        colors = [cmap(i) for i in np.linspace(0, 1, len(args.plot_dims))]

    x_closed = []
    controls = []
    errors = []
    xinits = []
    for _ in range(args.nTraj):
        xe_0 = XE_INIT_MIN + np.random.rand(len(XE_INIT_MIN)) * (XE_INIT_MAX - XE_INIT_MIN) # Randomly sample XE_init
        # xe_0 = XE_INIT_MIN + np.round(np.random.rand(len(XE_INIT_MIN))) * (XE_INIT_MAX) * 2 # Only plot XE_init_min and XE_init_max
        xinit = xstar_0 + xe_0.reshape(-1,1)
        xinits.append(xinit)
        x, u = RK4_UDE(controller, f, B, B_w, num_dim_noise, xstar,ustar,xinit,time_bound,time_step,with_tracking=True,disturbance_switch=True,sigma=args.sigma)
        # x, u = EulerIntegrate(controller, f, B, xstar,ustar,xinit,time_bound,time_step,with_tracking=True,sigma=args.sigma)
        # x, u = RK4(controller, f, B, xstar,ustar,xinit,time_bound,time_step,with_tracking=True,sigma=args.sigma)
        x_closed.append(x)
        controls.append(u)

    for n_traj in range(args.nTraj):
        initial_dist = np.sqrt(((x_closed[n_traj][0] - xstar[0])**2).sum())
        errors.append([np.sqrt(((x-xs)**2).sum()) / initial_dist for x, xs in zip(x_closed[n_traj][:-1], xstar)])

        if args.plot_type=='2D':
            plt.plot([x[args.plot_dims[0],0] for x in x_closed[n_traj]], [x[args.plot_dims[1],0] for x in x_closed[n_traj]], 'g', label='closed-loop traj' if n_traj==0 else None)
        elif args.plot_type=='3D':
            plt.plot([x[args.plot_dims[0],0] for x in x_closed[n_traj]], [x[args.plot_dims[1],0] for x in x_closed[n_traj]], [x[args.plot_dims[2],0] for x in x_closed[n_traj]], 'g', label='closed-loop traj' if n_traj==0 else None)
        elif args.plot_type=='time':
            for i, plot_dim in enumerate(args.plot_dims):
                plt.plot(t, [x[plot_dim,0] for x in x_closed[n_traj]][:-1], color=colors[i])
                # plt.plot(t, [x[plot_dim,0] for x in x_closed[n_traj]][:-1], color=colors[i], label=[r"$v_x$", r"$v_y$", r"$v_z$"][i] if n_traj==0 else None)
        elif args.plot_type=='error':
            plt.plot(t, [np.sqrt(((x-xs)**2).sum()) for x, xs in zip(x_closed[n_traj][:-1], xstar)], 'g')
        elif args.plot_type=='control':
            for i in range(len(controls[n_traj][0])):  # for each control dimension
                plt.plot(t, [u[i,0] for u in controls[n_traj]], label=f'u[{i}]' if n_traj==0 else None)
                # plt.plot(t, [u[i,0] for u in controls[n_traj]], label=[r"$T$", r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"][i] if n_traj==0 else None)
                

    if args.plot_type=='2D':
        plt.plot([x[args.plot_dims[0],0] for x in xstar], [x[args.plot_dims[1],0] for x in xstar], 'k', label='Reference')
        plt.plot(xstar_0[args.plot_dims[0]], xstar_0[args.plot_dims[1]], 'ro', markersize=3.)
        plt.xlabel("x")
        plt.ylabel("y")
    elif args.plot_type=='3D':
        plt.plot([x[args.plot_dims[0],0] for x in xstar], [x[args.plot_dims[1],0] for x in xstar], [x[args.plot_dims[2],0] for x in xstar], 'k', label='Reference')
        plt.plot(xstar_0[args.plot_dims[0]], xstar_0[args.plot_dims[1]], xstar_0[args.plot_dims[2]], 'ro', markersize=3.)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
    elif args.plot_type=='time':
        for plot_dim in args.plot_dims:
            plt.plot(t, [x[plot_dim,0] for x in xstar][:-1], 'k')
        plt.xlabel("t")
        plt.ylabel("x")
    elif args.plot_type=='error':
        plt.xlabel("t")
        plt.ylabel("error")
    elif args.plot_type=='control':
        for i in range(num_dim_control):
            plt.plot(t, [u[i,0] for u in ustar], 'k')
        plt.xlabel("t")
        plt.ylabel("u")
    
    plt.subplots_adjust(left=left, bottom=bottom, right=right, top=top)
    handles, labels = plt.gca().get_legend_handles_labels()
    if any(labels):
        plt.legend(frameon=True)  # Set legend position here
    if args.save_path is not None:
        plt.savefig(args.save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()

    #  Save the simulation data into csv files
    x_closed_arr = np.array(x_closed)[:, :-1]
    controls_arr = np.array(controls)
    xstar_arr = np.array(xstar)[:-1]
    ustar_arr = np.array(ustar)
    t_arr = np.expand_dims(t, axis=-1)

    for i in range(args.nTraj):
        x_traj_i = np.squeeze(x_closed_arr[i])
        sim_i = np.concatenate((t_arr, x_traj_i, np.squeeze(controls_arr[i])), axis=1)
        np.savetxt(args.pretrained + f'/sim_{i+1}.csv', sim_i, delimiter=',')
        print(f"Saved {args.pretrained}/sim_{i+1}.csv")
    
    sim_star = np.concatenate((t_arr, np.squeeze(xstar_arr), np.squeeze(ustar_arr)), axis=1)
    np.savetxt(args.pretrained + f'/sim_star.csv', sim_star, delimiter=',')
    print(f"Saved {args.pretrained}/sim_star.csv")
