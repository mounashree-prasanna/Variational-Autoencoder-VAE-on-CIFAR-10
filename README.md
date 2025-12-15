# Variational-Autoencoder-VAE-on-CIFAR-10

This notebook implements a Variational Autoencoder (VAE) using PyTorch to learn latent representations and reconstruct CIFAR-10 images.

## Overview
- Builds an Encoder and Decoder using Conv2D / ConvTranspose2D layers  
- Uses the reparameterization trick to sample latent vectors  
- Trains with VAE loss: reconstruction loss + β * KL divergence  
- Includes gradient clipping and learning-rate scheduling  
- Trains for 200 epochs on CIFAR-10

## Outputs
- Reconstruction visuals at multiple epochs  
- Logged reconstruction and KL losses  
- Comparison of original vs reconstructed images

## Technologies
PyTorch • torchvision • NumPy • Matplotlib
