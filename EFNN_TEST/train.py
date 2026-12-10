import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from model import *
from tqdm import tqdm
from torch.nn.functional import normalize
from torch import nn

N = 10
samples = 2**11
channels = 1
layers = 1
epochs = 300
batch_size = 4
t = 1.0
J = 16.0
mu = -8.3
T = 0.1


torch.manual_seed(42)
# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"
print(f"Device: {device}. Generating {samples} samples")

### Generate training data #####
spins = normalize(torch.randn(samples, N*N, 3), dim=2)
energies, forces = energy_forces_torch(spins, t, J, mu, T)
split = int(0.8*samples)
training = TensorDataset(spins[:split], energies[:split], forces[:split])
testing = TensorDataset(spins[split:], energies[split:])
torch.save((training, testing), "sample_data.pt")
################################

### Read training data from a file ###
# all_data = torch.load("sample_data.pt", weights_only=False)
# training = all_data[0]
# testing = all_data[1]
######################################

training = DataLoader(training, batch_size=batch_size, shuffle=True)
testing = DataLoader(testing, batch_size=batch_size)
model = EFNN(channels, layers).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
gamma = 0.1**(1/max(1, epochs//50))
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=gamma)

lambda_force = 1.0
for epoch in range(epochs):
    model.train()
    squared_error = 0.0
    for x, y, force_ref in training:
        optimizer.zero_grad()
        x, y = x.to(device), y.to(device)
        x = x.reshape(x.shape[0], N, N, 3).permute(0, 3, 1, 2).contiguous()
        x = x.detach().requires_grad_(True)

        pred_e = model(x)
        pred_force = torch.autograd.grad(pred_e.sum(), x, create_graph=True)[0]
        pred_force = pred_force.reshape(x.shape[0], 3, N*N).permute(0, 2, 1).contiguous()


        energy_loss = nn.functional.mse_loss(pred_e, y)
        force_loss = nn.functional.mse_loss(pred_force, force_ref)
        loss = energy_loss+lambda_force*force_loss
        loss.backward()
        optimizer.step()

        squared_error += loss.item() * len(y)
    scheduler.step()
    print(f"Epoch {epoch + 1}/{epochs}: train RMSE = {(squared_error / len(training)) ** 0.5:.6f}")
torch.save(model.cpu().state_dict(), "efnn.pt")


# model.eval()
# squared_error = 0.0
# with torch.no_grad():
#     for x, y in testing:
#         x, y = x.to(device), y.to(device)
#         squared_error += ((model(x) - y) ** 2).sum().item()
# rmse = (squared_error / (samples - split)) ** 0.5
# relative_error = rmse / abs(energies[split:].mean().item())
# print(f"Test RMSE = {rmse:.6f}, relative error = {relative_error:.6f}")




