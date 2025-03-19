import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SineActivation(nn.Module):
    def __init__(self, omega=30.0):
        super().__init__()
        self.omega = omega
        
    def forward(self, x):
        return torch.sin(self.omega * x)

def init_sine_weights(m, omega=30.0):
    with torch.no_grad():
        if isinstance(m, nn.Linear):
            dim = max(m.in_features, m.out_features)
            weight_scale = np.sqrt(6.0 / dim) / omega
            m.weight.uniform_(-weight_scale, weight_scale)
            if m.bias is not None:
                m.bias.uniform_(-weight_scale, weight_scale)

class ConditionalWaveGenerator(nn.Module):
    def __init__(self, latent_dim, num_classes, output_dim=784, hidden_dim=256, omega=30.0, dropout_rate=0.2):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.omega = omega
        
        self.label_embedding = nn.Embedding(num_classes, num_classes)
        
        self.fc1 = nn.Linear(latent_dim + num_classes, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.sine1 = SineActivation(omega)
        
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.sine2 = SineActivation(omega)
        
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.dropout3 = nn.Dropout(dropout_rate)
        self.sine3 = SineActivation(omega)
        
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.bn4 = nn.BatchNorm1d(hidden_dim)
        self.dropout4 = nn.Dropout(dropout_rate)
        self.sine4 = SineActivation(omega)
        
        self.fc5 = nn.Linear(hidden_dim, output_dim)
        
        self.apply(lambda m: init_sine_weights(m, omega))
    
    def get_intermediate_outputs(self, z, labels):
        c = self.label_embedding(labels)
        z = torch.cat([z, c], 1)
        
        x = self.fc1(z)
        x = self.bn1(x)
        x1 = self.sine1(x)
        x1 = self.dropout1(x1)
        
        x = self.fc2(x1)
        x = self.bn2(x)
        x2 = self.sine2(x)
        x2 = self.dropout2(x2)
        
        x = self.fc3(x2)
        x = self.bn3(x)
        x3 = self.sine3(x)
        x3 = self.dropout3(x3)
        
        x = self.fc4(x3)
        x = self.bn4(x)
        x4 = self.sine4(x)
        x4 = self.dropout4(x4)
        
        x5 = torch.tanh(self.fc5(x4))
        
        return [x1, x2, x3, x4, x5]
    
    def forward(self, z, labels):
        c = self.label_embedding(labels)
        z = torch.cat([z, c], 1)
        
        x = self.fc1(z)
        x = self.bn1(x)
        x = self.sine1(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.sine2(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.sine3(x)
        x = self.dropout3(x)
        
        x = self.fc4(x)
        x = self.bn4(x)
        x = self.sine4(x)
        x = self.dropout4(x)
        
        x = self.fc5(x)
        
        return torch.tanh(x)

class ConditionalDiscriminator(nn.Module):
    def __init__(self, input_dim=784, num_classes=10, hidden_dim=256, dropout_rate=0.2):
        super().__init__()
        
        self.label_embedding = nn.Embedding(num_classes, num_classes)
        
        self.fc1 = nn.Linear(input_dim + num_classes, hidden_dim)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(hidden_dim // 2, hidden_dim // 4)
        self.dropout3 = nn.Dropout(dropout_rate)
        
        self.fc4 = nn.Linear(hidden_dim // 4, 1)
    
    def forward(self, x, labels):
        c = self.label_embedding(labels)
        x = torch.cat([x, c], 1)
        
        x = F.leaky_relu(self.fc1(x), 0.2)
        x = self.dropout1(x)
        
        x = F.leaky_relu(self.fc2(x), 0.2)
        x = self.dropout2(x)
        
        x = F.leaky_relu(self.fc3(x), 0.2)
        x = self.dropout3(x)
        
        return torch.sigmoid(self.fc4(x))