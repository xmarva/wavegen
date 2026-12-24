import torch
import matplotlib.pyplot as plt

def generate_specific_digits(generator, config, num_per_class=5):
    device = config.device
    latent_dim = config.latent_dim
    
    generator.eval()
    plt.figure(figsize=(12, 12))
    
    for digit in range(10):
        z = torch.randn(num_per_class, latent_dim, device=device)
        labels = torch.full((num_per_class,), digit, dtype=torch.long, device=device)
        
        with torch.no_grad():
            gen_imgs = generator(z, labels).detach().cpu()
            gen_imgs = gen_imgs.reshape(num_per_class, 28, 28)
        
        for i in range(num_per_class):
            plt.subplot(10, num_per_class, digit * num_per_class + i + 1)
            plt.imshow(gen_imgs[i], cmap='gray')
            plt.axis('off')
            if i == 0:
                plt.title(f"Digit {digit}")
    
    plt.tight_layout()
    plt.suptitle("Generated Specific Digits", y=0.99)
    plt.show()

def class_interpolation(generator, config, steps=10):
    device = config.device
    latent_dim = config.latent_dim
    
    generator.eval()
    z = torch.randn(1, latent_dim, device=device)
    class_start, class_end = 2, 7
    
    plt.figure(figsize=(15, 3))
    
    with torch.no_grad():
        for i in range(steps):
            alpha = i / (steps - 1)
            label_start = torch.tensor([class_start], device=device)
            label_end = torch.tensor([class_end], device=device)
            
            emb_start = generator.label_embedding(label_start)
            emb_end = generator.label_embedding(label_end)
            
            interp_emb = (1 - alpha) * emb_start + alpha * emb_end
            
            z_combined = torch.cat([z, interp_emb], 1)
            
            x = generator.fc1(z_combined)
            x = generator.bn1(x)
            x = generator.sine1(x)
            x = generator.dropout1(x)
            
            x = generator.fc2(x)
            x = generator.bn2(x)
            x = generator.sine2(x)
            x = generator.dropout2(x)
            
            x = generator.fc3(x)
            x = generator.bn3(x)
            x = generator.sine3(x)
            x = generator.dropout3(x)
            
            x = generator.fc4(x)
            x = generator.bn4(x)
            x = generator.sine4(x)
            x = generator.dropout4(x)
            
            x = generator.fc5(x)
            img = torch.tanh(x).detach().cpu().reshape(28, 28)
            
            plt.subplot(1, steps, i+1)
            plt.imshow(img, cmap='gray')
            plt.title(f"{class_start}->{class_end}: {alpha:.1f}")
            plt.axis('off')
    
    plt.tight_layout()
    plt.show()