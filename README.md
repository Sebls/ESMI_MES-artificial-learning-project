# Autoencoder + t-SNE + Similarity Search (Fashion-MNIST & CIFAR-100)

This repository contains a complete pipeline based on **convolutional autoencoders** for:
- image reconstruction,
- latent-space analysis with **t-SNE**,
- **nearest-neighbor retrieval** (k-NN and radius) in latent space,
- **hybrid image** generation by interpolating between class centroids in latent space.

The `.ipynb` version contains exactly the same content as the main `.py` script.

## What the script does

The main script is `Autoencoder_Tsne_Fashionmnist.py` and it runs the following steps in order:

### 1) Fashion-MNIST (grayscale, 28×28)
- **Training** an autoencoder (MSE loss, Adam optimizer).
- Periodic **reconstruction** visualizations during training.
- **Latent embedding extraction** (encoder output) and **per-class centroid** computation.
- **Centroid decoding** to visualize “average images” per class (average in latent space).
- **t-SNE** on a validation subset (1000 samples) to visualize clusters.
- **Similarity search**:
  - k-NN in latent space (via `NearestNeighbors` indexed on the training set).
  - neighbors within a **radius** (automatically derived from k-NN distances for a stable demo).
- Cluster sanity-check: local neighbors in the 2D t-SNE plane.
- **Hybrids** via interpolation between centroids (e.g. *T-shirt → Sneaker*, *Trouser → Bag*).

> Note: for Fashion-MNIST, the number of epochs is defined at the top of that block (default `EPOCHS = 10`).

### 2) CIFAR-100 (RGB, 32×32)
- Repeats the pipeline with an architecture for **3 channels**.
- **Trains 50 epochs** by default (`EPOCHS = 50` in the CIFAR block).
- Produces:
  - reconstructions,
  - centroids for classes 0–99,
  - multiple rows of hybrids (random class pairs),
  - t-SNE for:
    - first 10 classes (up to 1000 samples),
    - all classes (up to 2000 samples).

### 3) Additional experiment (CIFAR-100 “Large”)
- Trains a deeper model with **latent_dim=512**.
- Produces reconstructions, t-SNE, and new hybrids.

## Outputs (plots)

- **All figures are saved to `./plots/`** (created automatically).
- Filenames include a **timestamp prefix** (`RUN_ID`) to avoid overwriting runs:
  - example: `20251219_120301_fashion_tsne_subset.png`

If you also want figures to be displayed interactively, control these flags inside the script:
- `SAVE_PLOTS = True` (always saves to `./plots`)
- `SHOW_PLOTS = True` (shows figures via `plt.show()`)

## Installation

1. Clone the repository:

```bash
git clone https://github.com/Sebls/ESMI_MES-artificial-learning-project.git
cd ESMI_MES-artificial-learning-project
```

2. (Optional) Create a virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Main dependencies: `torch`, `torchvision`, `numpy`, `matplotlib`, `scikit-learn`.

## Run

Run the script:

```bash
python Autoencoder_Tsne_Fashionmnist.py
```

The script will automatically download the datasets into `./data/` (if missing), train the models, and generate plots in `./plots/`.

## Practical notes

- **Device**: it automatically selects `cuda` if available, otherwise `mps` (macOS), otherwise `cpu`.
- **Runtime**: the CIFAR-100 section with `EPOCHS = 50` can take a long time on CPU. For a quick run, reduce `EPOCHS` in both the Fashion and CIFAR blocks.

## Project structure (relevant files)

- `Autoencoder_Tsne_Fashionmnist.py`: main script.
- `Autoencoder_Tsne_Fashionmnist.ipynb`: notebook version (same content).
- `requirements.txt`: dependencies.
- `latex/`: LaTeX report and related assets.

