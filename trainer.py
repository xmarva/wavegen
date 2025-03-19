import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchvision.utils as vutils
from IPython.display import clear_output

class WaveGeneratorTrainer:
    def __init__(self, generator, discriminator, config):
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
        self.device = config.device
        
        self.optimizer_g = optim.Adam(
            generator.parameters(), 
            lr=config.learning_rate, 
            betas=(0.5, 0.999)
        )
        self.optimizer_d = optim.Adam(
            discriminator.parameters(), 
            lr=config.learning_rate, 
            betas=(0.5, 0.999)
        )
        
        self.scheduler_g = CosineAnnealingLR(self.optimizer_g, T_max=config.num_epochs, eta_min=1e-5)
        self.scheduler_d = CosineAnnealingLR(self.optimizer_d, T_max=config.num_epochs, eta_min=1e-5)
        
        self.adversarial_loss = nn.BCEWithLogitsLoss()
        self.reconstruction_loss = nn.MSELoss()
        
        self.fixed_noise = torch.randn(80, config.latent_dim, device=self.device)
        self.fixed_labels = torch.cat([
            torch.full((8,), i, dtype=torch.long, device=self.device) 
            for i in range(10)
        ])
        
        self.scaler_g = torch.cuda.amp.GradScaler()
        self.scaler_d = torch.cuda.amp.GradScaler()
    
    def train(self, train_loader, num_epochs=None):
        if num_epochs is None:
            num_epochs = self.config.num_epochs
            
        g_losses = []
        d_losses = []
        mse_losses = []
        img_list = []
        
        print("Starting Training Loop...")
        
        for epoch in range(num_epochs):
            g_loss_epoch = 0.0
            d_loss_epoch = 0.0
            mse_loss_epoch = 0.0
            batch_count = 0
            
            self.generator.train()
            self.discriminator.train()
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
            
            for batch_idx, (real_imgs, labels) in enumerate(pbar):
                batch_size = real_imgs.size(0)
                
                real_imgs = real_imgs.reshape(batch_size, -1).to(self.device)
                labels = labels.to(self.device)
                
                valid = torch.ones(batch_size, 1, device=self.device)
                fake = torch.zeros(batch_size, 1, device=self.device)
                
                # Train Generator
                self.optimizer_g.zero_grad()
                
                z = torch.randn(batch_size, self.config.latent_dim, device=self.device)
                
                with torch.cuda.amp.autocast():
                    gen_imgs = self.generator(z, labels)
                    mse_loss = self.reconstruction_loss(gen_imgs, real_imgs)
                    
                    if self.config.use_gan:
                        validity = self.discriminator(gen_imgs, labels)
                        g_loss = self.adversarial_loss(validity, valid)
                        combined_loss = mse_loss + g_loss
                    else:
                        combined_loss = mse_loss
                        g_loss = torch.tensor(0.0)
                
                self.scaler_g.scale(combined_loss).backward()
                self.scaler_g.step(self.optimizer_g)
                self.scaler_g.update()
                
                if self.config.use_gan:
                    # Train Discriminator
                    self.optimizer_d.zero_grad()
                    
                    with torch.cuda.amp.autocast():
                        real_validity = self.discriminator(real_imgs, labels)
                        real_loss = self.adversarial_loss(real_validity, valid)
                        
                        fake_validity = self.discriminator(gen_imgs.detach(), labels)
                        fake_loss = self.adversarial_loss(fake_validity, fake)
                        
                        d_loss = (real_loss + fake_loss) / 2
                    
                    self.scaler_d.scale(d_loss).backward()
                    self.scaler_d.step(self.optimizer_d)
                    self.scaler_d.update()
                    
                    d_loss_epoch += d_loss.item()
                    g_loss_epoch += g_loss.item()
                else:
                    d_loss = torch.tensor(0.0)
                
                mse_loss_epoch += mse_loss.item()
                batch_count += 1
                
                if self.config.use_gan:
                    pbar.set_postfix({
                        'G_loss': g_loss.item(), 
                        'D_loss': d_loss.item(),
                        'MSE': mse_loss.item()
                    })
                else:
                    pbar.set_postfix({'MSE': mse_loss.item()})
            
            self.scheduler_g.step()
            if self.config.use_gan:
                self.scheduler_d.step()
            
            avg_g_loss = g_loss_epoch / batch_count if self.config.use_gan else 0
            avg_d_loss = d_loss_epoch / batch_count if self.config.use_gan else 0
            avg_mse_loss = mse_loss_epoch / batch_count
            
            g_losses.append(avg_g_loss)
            d_losses.append(avg_d_loss)
            mse_losses.append(avg_mse_loss)
            
            print(f"[Epoch {epoch+1}/{num_epochs}] "
                  f"G_loss: {avg_g_loss:.4f}, D_loss: {avg_d_loss:.4f}, MSE: {avg_mse_loss:.4f}, "
                  f"LR: {self.scheduler_g.get_last_lr()[0]:.6f}")
            
            if (epoch+1) % 5 == 0 or epoch == 0 or epoch == num_epochs-1:
                clear_output(wait=True)
                
                img = self.visualize_generations(epoch+1)
                img_list.append(img)
                
                self.visualize_frequency_analysis(epoch+1)
                self.visualize_final_output(epoch+1)
                
                self.plot_losses(g_losses, d_losses, mse_losses)
        
        return g_losses, d_losses, mse_losses, img_list
    
    def visualize_generations(self, epoch, show=True):
        self.generator.eval()
        with torch.no_grad():
            fake_images = self.generator(self.fixed_noise, self.fixed_labels).detach().cpu()
            fake_images = fake_images.reshape(80, 1, 28, 28)
            grid = vutils.make_grid(fake_images, padding=2, normalize=True, nrow=8)
            
        plt.figure(figsize=(10, 10))
        plt.axis("off")
        plt.title(f"Generated Images - Epoch {epoch}")
        plt.imshow(np.transpose(grid, (1, 2, 0)), cmap='gray')
        if show:
            plt.show()
        else:
            plt.close()
        
        return grid
    
    def visualize_frequency_analysis(self, epoch):
        self.generator.eval()
        with torch.no_grad():
            intermediate_outputs = []
            for i in range(5):  # 5 разных классов
                label = torch.tensor([i], device=self.device)
                outputs = self.generator.get_intermediate_outputs(self.fixed_noise[:1], label)
                intermediate_outputs.append(outputs)
        
        fig, axes = plt.subplots(5, 5, figsize=(15, 15))
        
        for i in range(5):  # Для каждого класса
            for j, output in enumerate(intermediate_outputs[i]):
                activation = output[0, :self.config.hidden_dim].detach().cpu().numpy()
                
                axes[i, j].plot(activation[:100])  # Построить первые 100 элементов
                if i == 0:
                    axes[i, j].set_title(f"Layer {j+1}")
                if j == 0:
                    axes[i, j].set_ylabel(f"Class {i}")
        
        plt.tight_layout()
        plt.suptitle(f"Class-Conditional Activations - Epoch {epoch}", y=1.02)
        plt.show()
    
    def visualize_final_output(self, epoch):
        self.generator.eval()
        with torch.no_grad():
            samples = []
            for i in range(10):
                label = torch.tensor([i], device=self.device)
                img = self.generator(self.fixed_noise[:1], label).detach().cpu()
                samples.append(img.reshape(1, 28, 28))
        
        fig, axes = plt.subplots(2, 5, figsize=(12, 5))
        axes = axes.flatten()
        
        for i in range(10):
            img = samples[i][0]
            axes[i].imshow(img, cmap='gray')
            axes[i].set_title(f"Class {i}")
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.suptitle(f"Generated Digits (0-9) - Epoch {epoch}", y=1.02)
        plt.show()
    
    def plot_losses(self, g_losses, d_losses, mse_losses):
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.plot(mse_losses, label='MSE Loss')
        plt.title('MSE Loss')
        plt.xlabel('Epoch')
        plt.legend()
        
        if self.config.use_gan:
            plt.subplot(1, 2, 2)
            plt.plot(g_losses, label='Generator Loss')
            plt.plot(d_losses, label='Discriminator Loss')
            plt.title('GAN Losses')
            plt.xlabel('Epoch')
            plt.legend()
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, path='conditional_wavegen_model.pth'):
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict() if self.config.use_gan else None,
            'g_optimizer_state_dict': self.optimizer_g.state_dict(),
            'd_optimizer_state_dict': self.optimizer_d.state_dict() if self.config.use_gan else None,
            'hyperparameters': {
                'latent_dim': self.config.latent_dim,
                'hidden_dim': self.config.hidden_dim,
                'omega': self.config.omega,
                'dropout_rate': self.config.dropout_rate,
                'learning_rate': self.config.learning_rate,
                'use_gan': self.config.use_gan,
                'num_classes': self.config.num_classes
            }
        }, path)
    
    def load_model(self, path='conditional_wavegen_model.pth'):
        checkpoint = torch.load(path)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        
        if self.config.use_gan and checkpoint['discriminator_state_dict']:
            self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
            
        return checkpoint