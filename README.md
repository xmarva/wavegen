# WaveGen with Sinusoidal Activations

[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/qmarva/experimental-wavegen?scriptVersionId=228557935)

WaveGen is an experimental generative model that uses neural representations with sinusoidal activations (similar to SIREN) to generate images through a sequence of "wave phases".

## Overview

WaveGen employs an intonation approach to image generation, where each network layer corresponds to a specific level of detail. Lower frequency components determine the overall shape of the digit, while higher frequencies add finer details. This wave-based generation provides several advantages:

Speed: Direct forward pass without iterations (unlike diffusion models).
Simplicity: Minimalist architecture based on MLP.
Intonation approach: Wave functions create natural transitions between generation stages.

This model is highly experimental and requires further development. There are indications of mode collapse or other instabilities during training.

To run the model:

```
python main.py
```

This will train the model on MNIST and generate sample images.

## Configuration

Hyperparameters are in the `Config` class inside `config.py`:

- `batch_size`: Batch size for training
- `latent_dim`: Dimension of the latent space
- `hidden_dim`: Hidden layer dimension
- `omega`: Frequency of sinusoidal activations
- `dropout_rate`: Dropout probability
- `learning_rate`: Learning rate for optimization
- `num_epochs`: Number of training epochs
- `use_gan`: Whether to use GAN training (True) or just MSE (False)

## Next Steps

Further experimentation is needed to address instabilities and improve generation quality.