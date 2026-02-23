import torch

# Load the .pth.tar file
checkpoint = torch.load('log_1D_delay/model_best.pth.tar', weights_only=False)

# Print the keys in the checkpoint
epoch = checkpoint['epoch']
precs = checkpoint['precs']
print("Loaded model with loss/p1/p2/l3/c4: ", precs)
print("Epoch: ", epoch)