import torch
import random
import numpy as np

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

class Config:
    def __init__(self):
        self.batch_size = 128
        self.latent_dim = 100
        self.hidden_dim = 256
        self.omega = 30.0
        self.dropout_rate = 0.2
        self.learning_rate = 1e-4
        self.num_epochs = 30
        self.use_gan = True
        self.num_classes = 10
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")