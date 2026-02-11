import torch
from torch import nn

class NeuralNetworkMaxUtil(nn.Module):
    def __init__(self, input_dim, output_dim, layer_dim=128):
        super(NeuralNetworkMaxUtil, self).__init__()
        self.flatten = nn.Flatten()
        self.net = nn.Sequential(
            nn.Linear(input_dim, layer_dim),
            nn.ReLU(),
            nn.Linear(layer_dim, layer_dim),
            nn.ReLU(),
            nn.Linear(layer_dim, layer_dim),
            nn.ReLU(),
            nn.Linear(layer_dim, layer_dim),
            nn.ReLU(),
            nn.Linear(layer_dim, output_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.net(x)
        return logits

class NeuralNetworkMaxFlowMaxConc(nn.Module):
    def __init__(self, input_dim, output_dim, layer_dim=128):
        super(NeuralNetworkMaxFlowMaxConc, self).__init__()
        self.flatten = nn.Flatten()
        self.net = nn.Sequential(
            nn.Linear(input_dim, layer_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(layer_dim, layer_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(layer_dim, layer_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(layer_dim, layer_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(layer_dim, output_dim),
            nn.ELU(alpha=0.1)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.net(x)
        return logits

class FiLM(nn.Module):
    def __init__(self, output_dim, control_dim):
        super().__init__()

        self.control = nn.Sequential(
            nn.Linear(control_dim, 64),
            nn.ReLU(),
            #nn.Linear(64, 2 * output_dim)
            nn.Linear(64, output_dim)
        )

        # Initialize gamma near 1
        nn.init.zeros_(self.control[-1].weight)
        nn.init.constant_(self.control[-1].bias[:output_dim], 2.0)  # gamma
        nn.init.constant_(self.control[-1].bias[output_dim:], 0.0)  # beta

    def forward(self, h, B):
        #gamma_beta = self.control(B)
        #gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = self.control(B)

        # constrain gamma to (0,1)
        gamma = torch.sigmoid(gamma)

        return gamma * h #+ beta
    
class NeuralNetworkMultiObjMultiInput(nn.Module):
    def __init__(self, input_dim, ext_input_dim, output_dim, hidden_dim=128):
        super().__init__()

        # Encoder: extracts features from the DMs
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, output_dim) #nn.Linear(hidden_dim, hidden_dim)
        )

        # FiLM modulation(s)
        self.films = nn.ModuleList()
        for i in range(len(ext_input_dim)):
            film = FiLM(output_dim, ext_input_dim[i])
            self.films.append(film)

        # Decoder: produces the output (e.g., Xt, Ze)
        self.decoder = nn.Sequential(
            #nn.Linear(hidden_dim, hidden_dim),
            #nn.LeakyReLU(0.01), #nn.ReLU(),
            #nn.Linear(hidden_dim, output_dim),
            nn.ELU(alpha=0.1) #nn.ReLU()
        )

    def forward(self, input1, ext_inputs):
        h = self.encoder(input1)
        for i in range(len(self.films)):
            h = self.films[i](h, ext_inputs[i])
        X = self.decoder(h)
        return X

class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(Autoencoder, self).__init__()
        self.flatten = nn.Flatten()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim*4),
            nn.ReLU(),
            nn.Linear(latent_dim*4, latent_dim*2),
            nn.ReLU(),
            nn.Linear(latent_dim*2, latent_dim),
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim*2),
            nn.ReLU(),
            nn.Linear(latent_dim*2, latent_dim*4),
            nn.ReLU(),
            nn.Linear(latent_dim*4, input_dim),
        )
    
    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed
