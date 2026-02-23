import torch
import numpy as np

checkpoint = torch.load('log_F450_dual/model_best.pth.tar', map_location='cpu', weights_only=False)
print("Epoch saved in checkpoint:", checkpoint['epoch'])
print("Best accuracy in checkpoint:", checkpoint['precs'])

# sim_data = np.load('log_MUAV_point_mass_constrained_2/best_path.npz')

# x_closed = sim_data['x_closed']
# controls = sim_data['controls']
# x_star = sim_data['xstar']
# u_star = sim_data['ustar']

# print(x_closed.shape, controls.shape, x_star.shape, u_star.shape)

# x_closed = x_closed.squeeze(-1)
# x_star = x_star.squeeze(-1)
# u_star = u_star.squeeze(-1)

# # Loop through the arrays and save each to a separate CSV
# for i, traj in enumerate(x_closed):
#     filename = f"x_closed_{i+1}.csv"  # Generate unique filename
#     np.savetxt(filename, traj, delimiter=',')
#     print(f"Saved {filename}")

# np.savetxt("x_star.csv", x_star, delimiter=',')
# print("Saved x_star.csv")
# np.savetxt("u_star.csv", u_star, delimiter=',')
# print("Saved u_star.csv")