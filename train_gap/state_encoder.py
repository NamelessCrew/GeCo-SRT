import torch
import torch.nn as nn

class StateEncoder(nn.Module):
    def __init__(self, state_dim, hidden_dim, output_dim):
        super(StateEncoder, self).__init__()
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )
    
    def forward(self, state):
        return self.state_encoder(state)
