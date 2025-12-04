# Autoencoder with t-SNE Analysis (Fashion MNIST & CIFAR-100)

This project implements an Autoencoder to reconstruct images and analyze their latent space representation using t-SNE. It explores feature clustering and hybrid image generation by interpolating between class centroids in the latent space.

The project is implemented in Python using PyTorch and scikit-learn.

## Features

1.  **Dataset Preparation**: 
    - Loads and preprocesses **Fashion MNIST** (grayscale) and **CIFAR-100** (RGB) datasets.
    - Applies normalization and resizing transformations.

2.  **Autoencoder Architecture**:
    - Implements convolutional encoders and transpose convolutional decoders.
    - Supports both single-channel (grayscale) and 3-channel (RGB) images.

3.  **Training Pipeline**:
    - Trains the autoencoder using Mean Squared Error (MSE) loss.
    - Uses the Adam optimizer for efficient convergence.

4.  **Latent Space Analysis**:
    - Extracts latent vectors from the trained encoder.
    - Computes class centroids (average feature vector per class).
    - Visualizes the latent space dimensionality using **t-SNE**.

5.  **Hybrid Image Generation**:
    - Generates new "hybrid" images by linearly interpolating between the centroids of two different classes (e.g., T-shirt to Sneaker).

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Sebls/ESMI_MES-artificial-learning-project.git
   cd ESMI_MES-artificial-learning-project
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

3. Activate the virtual environment:
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

You can run the main script directly. It will automatically download the datasets, train the models, and generate visualizations.

### What to Expect
- The script first trains an Autoencoder on **Fashion MNIST** for 10 epochs.
- It displays reconstruction examples and t-SNE plots for the Fashion MNIST latent space.
- It generates and plots hybrid images between selected Fashion MNIST classes.
- It then repeats the process (training, visualization, interpolation) for the **CIFAR-100** dataset.

## Project Structure

- `Autoencoder_Tsne_Fashionmnist.ipynb`: (Optional) Jupyter Notebook version of the project.

## Acknowledgments
This project demonstrates concepts in unsupervised learning, dimensionality reduction, and generative modeling using autoencoders.

