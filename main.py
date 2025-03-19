from config import Config, set_seed
from models import ConditionalWaveGenerator, ConditionalDiscriminator
from data import load_mnist
from trainer import WaveGeneratorTrainer
from utils import generate_specific_digits, class_interpolation

def main():
    set_seed(42)
    config = Config()
    print(f"Using device: {config.device}")

    train_dataset, train_loader = load_mnist(config.batch_size)
    
    generator = ConditionalWaveGenerator(
        config.latent_dim, 
        config.num_classes, 
        output_dim=28*28, 
        hidden_dim=config.hidden_dim, 
        omega=config.omega, 
        dropout_rate=config.dropout_rate
    ).to(config.device)
    
    discriminator = ConditionalDiscriminator(
        input_dim=28*28, 
        num_classes=config.num_classes,
        hidden_dim=config.hidden_dim, 
        dropout_rate=config.dropout_rate
    ).to(config.device)
    
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    trainer = WaveGeneratorTrainer(generator, discriminator, config)
    
    g_losses, d_losses, mse_losses, img_list = trainer.train(train_loader)
    
    trainer.save_model()
    
    generate_specific_digits(generator, config)
    
    class_interpolation(generator, config)

if __name__ == "__main__":
    main()