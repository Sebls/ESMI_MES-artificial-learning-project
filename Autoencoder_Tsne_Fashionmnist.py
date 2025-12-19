# %% [markdown]
# # Autoencoder for Fashion MNIST and CIFAR-100
# 
# ## Project Overview
# 
# In this project, you will implement an Autoencoder to reconstruct images of clothing. That reconstruction task will create a feature space that is sorted based on visual similarity. Your task is to find clothing that is similar to each other. For this, you will create a t-SNE from the feature space to visualize it. Then, you take the t-SNE representation and select neighbors in the feature space in a radius around some test examples that you choose. Your task is to show the original ground truth images which are close in the feature space. If everything works perfectly, you should be able to find clusters of similar shapes of t-shirts, similar pants, similar shoes.
# 
# This notebook will use the **Fashion MNIST** dataset which contains very simple shapes of clothing.
# 
# continue here
# 
# **Tasks:**
# 1. Dataset Preparation and Filtering
# 2. Autoencoder Implementation
# 3. Training the Autoencoder
# 4. Class Feature Centroid Calculation
# 5. Average Image Creation
# 6. Hybrid Image Generation
# 7. CIFAR-100 Challenge Exercise
# 
# Final Goal. Create hybrid objects. E.g. First a hybrid between a sneaker and a t-shirt and later a hybrid between a car and a plane.
# 
# **Important**: At the end you should write a report of adequate size, which will probably mean at least half a page. In the report you should describe how you approached the task. You should describe:
# - Encountered difficulties (due to the method, e.g. "not enough training samples to converge", not technical like "I could not install a package over pip")
# - Steps taken to alleviate difficulties
# - General description of what you did, explain how you understood the task and what you did to solve it in general language, no code.
# - Potential limitations of your approach, what could be issues, how could this be hard on different data or with slightly different conditions
# - If you have an idea how this could be extended in an interesting way, describe it.

# %% [markdown]
# 
# ## Step 1: Dataset Preparation
# 
# We will work with the **Fashion MNIST** dataset, which contains 10 classes of grayscale images representing items of clothing.
# 
# ### Your Tasks:
# 1. Load the Fashion MNIST dataset using `torchvision.datasets`.
# 2. Apply necessary transformations, including:
#    - Normalization to scale pixel values.
#    - Resizing if needed.
# 3. Create training and validation DataLoaders for efficient data loading.
# 
# ### Hints:
# - Use `torchvision.transforms` for preprocessing.
# - Normalize images to have mean `0.5` and standard deviation `0.5`.
# 
# Start by writing your code to load and preprocess the dataset.
# 

# %% [markdown]
# ### Implementation

# %% [markdown]
# #### Imports

# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import random
from pathlib import Path
from datetime import datetime
import re
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

# %% [markdown]
# #### Configuration

# %%
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# %%
# Plot configuration (all plots go into ./plots, and are shown by default)
SAVE_PLOTS = True  # always save to ./plots
SHOW_PLOTS = True  # show figures by default (notebook/interactive)

_BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PLOTS_DIR = _BASE_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")


def _slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^a-z0-9._-]+", "", text)
    return text[:200] if text else "plot"


def save_fig(name: str, fig=None, dpi: int = 200) -> Path | None:
    if not SAVE_PLOTS:
        return None
    if fig is None:
        fig = plt.gcf()
    filename = f"{RUN_ID}_{_slugify(name)}.png"
    out_path = PLOTS_DIR / filename
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    print(f"Saved plot: {out_path}")
    return out_path


# %% [markdown]
# #### 1.1 Transformations

# %%
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) # Normalize to [-1, 1]
])

# %% [markdown]
# #### 1.2. Load Datasets

# %%
train_dataset = datasets.FashionMNIST(root='./data', train=True, transform=transform, download=True)
val_dataset = datasets.FashionMNIST(root='./data', train=False, transform=transform, download=True)

# %% [markdown]
# #### 1.3. DataLoaders

# %%
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# %% [markdown]
# #### Check dimensions

# %%
examples = next(iter(train_loader))
images, labels = examples
print(f"Image batch shape: {images.shape}")
print(f"Label batch shape: {labels.shape}")

# %% [markdown]
# 
# ## Step 2: Autoencoder Implementation
# 
# Define the architecture of your Autoencoder. It should consist of:
# 1. **Encoder**: A series of convolutional layers to reduce the spatial dimensions of the input image.
# 2. **Decoder**: A series of transpose convolutional layers to reconstruct the image from its latent representation.
# 
# ### Your Tasks:
# 1. Implement the encoder and decoder parts of the Autoencoder.
# 2. Ensure the model takes grayscale images (1 input channel) and outputs images of the same shape.
# 
# ### Hints:
# - Use `nn.Conv2d` and `nn.ConvTranspose2d`.
# - Add non-linear activations like `ReLU` between layers.
# - Use `Tanh` or `Sigmoid` for the final activation in the decoder.
# 
# Write your Autoencoder model below.
# 

# %%

class Autoencoder(nn.Module):
    def __init__(self, latent_dim=64):
        super(Autoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), # -> (16, 14, 14)
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), # -> (32, 7, 7)
            nn.ReLU(),
            nn.Conv2d(32, latent_dim, 7) # -> (latent_dim, 1, 1)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 32, 7), # -> (32, 7, 7)
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), # -> (16, 14, 14)
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1), # -> (1, 28, 28)
            nn.Tanh() # Output in [-1, 1] matching normalization
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

model = Autoencoder().to(DEVICE)
print(model)

# %% [markdown]
# 
# ## Step 3: Training the Autoencoder
# 
# Train your Autoencoder to reconstruct images from the Fashion MNIST dataset.
# 
# ### Your Tasks:
# 1. Define a suitable loss function (e.g., Mean Squared Error).
# 2. Set up an optimizer like Adam.
# 3. Write a training loop to:
#    - Pass inputs through the Autoencoder.
#    - Compute the reconstruction loss.
#    - Backpropagate and update weights.
# 
# 4. Visualize the reconstructed images periodically during training.
# 
# ### Hints:
# - Use GPU acceleration if available (`.cuda()`).
# - Visualize outputs using `matplotlib`.
# 
# Write your training loop below.
# 

# %%

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LR)



# %%
def train_epoch(model, dataloader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    for data in dataloader:
        img, _ = data
        img = img.to(DEVICE)
        
        # Forward pass
        output = model(img)
        loss = criterion(output, img)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * img.size(0)
    
    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss

def visualize_reconstruction(model, dataloader, n=8, save_name: str | None = None):
    model.eval()
    with torch.no_grad():
        data = next(iter(dataloader))
        img, _ = data
        img = img.to(DEVICE)
        output = model(img)
        
        img = img.cpu().numpy()
        output = output.cpu().numpy()
        
        # Denormalize
        img = (img * 0.5) + 0.5
        output = (output * 0.5) + 0.5
        
        plt.figure(figsize=(20, 4))
        for i in range(n):
            # Original
            plt.subplot(2, n, i + 1)
            plt.imshow(img[i].transpose(1, 2, 0).squeeze(), cmap='gray')
            plt.title("Original")
            plt.axis("off")
            
            # Reconstruction
            plt.subplot(2, n, i + 1 + n)
            plt.imshow(output[i].transpose(1, 2, 0).squeeze(), cmap='gray')
            plt.title("Reconstructed")
            plt.axis("off")
        fig = plt.gcf()
        save_fig(save_name or "fashion_reconstruction", fig=fig)
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

# %%
# Training Loop
for epoch in range(EPOCHS):
    train_loss = train_epoch(model, train_loader, criterion, optimizer)
    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {train_loss:.4f}")
    
    if (epoch + 1) % 5 == 0:
        visualize_reconstruction(model, val_loader, save_name=f"fashion_reconstruction_epoch_{epoch+1}")

print("Training Complete")

# %% [markdown]
# 
# ## Step 4: Latent Space Analysis
# 
# Once the Autoencoder is trained, explore the latent space.
# 
# ### Your Tasks:
# 1. Pass a batch of images through the encoder and store vectors at the bottleneck (the vectors coming out of the encoder). You need to make sure they are not still on the GPU or used for gradient calculation or you will have memory issues.
# 2. Compute the **centroids** (average latent vectors) for each Fashion MNIST class.
# 3. Visualize the latent space using dimensionality reduction techniques like PCA or t-SNE.
# 
# ### Hints:
# - Use `sklearn.decomposition.PCA` or `sklearn.manifold.TSNE` for visualization.
# - Compute centroids by averaging latent vectors of images from the same class.
# 
# Write your code to analyze the latent space below.
# 

# %%
def get_latent_vectors(model, dataloader):
    model.eval()
    latent_vectors = []
    labels_list = []
    with torch.no_grad():
        for img, label in dataloader:
            img = img.to(DEVICE)
            # Get latent representation (output of encoder)
            # Encoder outputs (Batch, latent_dim, 1, 1), so view/flatten it
            latent = model.encoder(img).view(img.size(0), -1) 
            latent_vectors.append(latent.cpu())
            labels_list.append(label)
    
    latent_vectors = torch.cat(latent_vectors, dim=0).numpy()
    labels_list = torch.cat(labels_list, dim=0).numpy()
    return latent_vectors, labels_list

print("Extracting latent vectors...")
train_loader_embed = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=False)
val_loader_embed = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False)

latent_train, labels_train = get_latent_vectors(model, train_loader_embed)
latent_val, labels_val = get_latent_vectors(model, val_loader_embed)

print(f"Latent vectors (train) shape: {latent_train.shape}")
print(f"Latent vectors (val) shape:   {latent_val.shape}")


# %% [markdown]
# #### Compute Centroids

# %%
classes = range(10)
centroids = []
for c in classes:
    class_indices = np.where(labels_train == c)[0]
    class_vectors = latent_train[class_indices]
    centroid = np.mean(class_vectors, axis=0)
    centroids.append(centroid)
centroids = np.array(centroids)
print(f"Centroids shape: {centroids.shape}")

# %% [markdown]
# #### Average Image Creation
# 
#  Decode the **class centroids** back into image space. These decoded centroid images are the
#  "average class images" (average in **latent** space).

# %%
FASHION_CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# %%

def denormalize_01(x: np.ndarray) -> np.ndarray:
    # data normalized with (x-0.5)/0.5 => [-1,1]; invert to [0,1]
    x = (x * 0.5) + 0.5
    return np.clip(x, 0.0, 1.0)

def decode_latents(model, latents_np: np.ndarray) -> np.ndarray:
    model.eval()
    z = torch.tensor(latents_np, dtype=torch.float32, device=DEVICE).view(latents_np.shape[0], -1, 1, 1)
    with torch.no_grad():
        x_hat = model.decoder(z).detach().cpu().numpy()
    return denormalize_01(x_hat)

# %%
print("Decoding class centroids into average images...")
avg_images = decode_latents(model, centroids)  # (10, 1, 28, 28)

plt.figure(figsize=(14, 3))
for c in range(10):
    plt.subplot(1, 10, c + 1)
    plt.imshow(avg_images[c].transpose(1, 2, 0).squeeze(), cmap="gray")
    plt.title(FASHION_CLASS_NAMES[c], fontsize=8)
    plt.axis("off")
plt.suptitle("Average images (decoded class centroids in latent space)", y=1.05)
plt.tight_layout()
fig = plt.gcf()
save_fig("fashion_average_images_decoded_centroids", fig=fig)
if SHOW_PLOTS:
    plt.show()
plt.close(fig)

# %%
print("Computing t-SNE...")
# Using a subset for faster t-SNE computation
subset_indices = np.random.choice(len(latent_val), 1000, replace=False)
latent_subset = latent_val[subset_indices]
labels_subset = labels_val[subset_indices]

tsne = TSNE(n_components=2, random_state=42)
latent_tsne = tsne.fit_transform(latent_subset)

plt.figure(figsize=(10, 8))
scatter = plt.scatter(latent_tsne[:, 0], latent_tsne[:, 1], c=labels_subset, cmap='tab10', alpha=0.6)
plt.colorbar(scatter, ticks=range(10), label='Class Label')
plt.title("t-SNE of Latent Space (Subset)")
plt.xlabel("t-SNE Component 1")
plt.ylabel("t-SNE Component 2")
fig = plt.gcf()
save_fig("fashion_tsne_subset", fig=fig)
if SHOW_PLOTS:
    plt.show()
plt.close(fig)

# %% [markdown]
# #### Neighbor-based similarity search (k-NN and radius)

# %%
def get_dataset_image_and_label(dataset, idx: int):
    # Returns normalized tensor image and label
    x, y = dataset[idx]
    return x, int(y)

def tensor_img_to_numpy01(x_tensor: torch.Tensor) -> np.ndarray:
    # x_tensor: (1,28,28) in [-1,1]
    x = x_tensor.detach().cpu().numpy()
    return denormalize_01(x)

def plot_query_and_neighbors(
    query_img01: np.ndarray,
    query_label: int,
    neighbor_imgs01: list[np.ndarray],
    neighbor_labels: list[int],
    neighbor_distances: list[float] | None = None,
    title: str = "",
    save_name: str | None = None,
    max_cols: int = 8,
):
    items = [(query_img01, f"QUERY\n{FASHION_CLASS_NAMES[query_label]} ({query_label})")]
    for i, (img, lab) in enumerate(zip(neighbor_imgs01, neighbor_labels)):
        if neighbor_distances is None:
            t = f"{i+1}\n{FASHION_CLASS_NAMES[lab]} ({lab})"
        else:
            t = f"{i+1}\n{FASHION_CLASS_NAMES[lab]} ({lab})\nd={neighbor_distances[i]:.3f}"
        items.append((img, t))

    n = len(items)
    cols = min(max_cols, n)
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(2.2 * cols, 2.4 * rows))
    for i, (img, t) in enumerate(items):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img.transpose(1, 2, 0).squeeze(), cmap="gray")
        plt.title(t, fontsize=8)
        plt.axis("off")
    if title:
        plt.suptitle(title, y=1.02)
    plt.tight_layout()
    fig = plt.gcf()
    save_fig(save_name or title or "neighbors", fig=fig)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

# %%
# Build k-NN index on TRAIN latent space (feature space)
knn = NearestNeighbors(n_neighbors=30, metric="euclidean")
knn.fit(latent_train)

# Pick a few test examples (val indices) to demonstrate retrieval
np.random.seed(42)
query_val_indices = np.random.choice(len(val_dataset), size=3, replace=False).tolist()

for q_idx in query_val_indices:
    q_img_t, q_label = get_dataset_image_and_label(val_dataset, q_idx)
    q_z = latent_val[q_idx].reshape(1, -1)

    # k-NN retrieval (in latent space)
    k = 12
    dists, nbrs = knn.kneighbors(q_z, n_neighbors=k, return_distance=True)
    nbrs = nbrs[0].tolist()
    dists = dists[0].tolist()

    nbr_imgs = []
    nbr_labels = []
    for train_idx in nbrs:
        img_t, lab = get_dataset_image_and_label(train_dataset, train_idx)
        nbr_imgs.append(tensor_img_to_numpy01(img_t))
        nbr_labels.append(lab)

    plot_query_and_neighbors(
        query_img01=tensor_img_to_numpy01(q_img_t),
        query_label=q_label,
        neighbor_imgs01=nbr_imgs,
        neighbor_labels=nbr_labels,
        neighbor_distances=dists,
        title=f"Latent-space k-NN (k={k}) for val idx {q_idx}",
        save_name=f"fashion_knn_validx_{q_idx}_k_{k}",
    )

    # Radius neighbors (choose radius based on k-th neighbor distance for a stable demo)
    # This makes the "radius" meaningful across different trained models.
    radius = float(dists[min(9, len(dists) - 1)])  # around the 10th neighbor distance
    r_dists, r_nbrs = knn.radius_neighbors(q_z, radius=radius, return_distance=True)
    r_nbrs = r_nbrs[0].tolist()
    r_dists = r_dists[0].tolist()

    # Sort radius neighbors by distance and cap visualization
    order = np.argsort(r_dists)
    r_nbrs = [r_nbrs[i] for i in order][:16]
    r_dists = [r_dists[i] for i in order][:16]

    r_imgs = []
    r_labels = []
    for train_idx in r_nbrs:
        img_t, lab = get_dataset_image_and_label(train_dataset, train_idx)
        r_imgs.append(tensor_img_to_numpy01(img_t))
        r_labels.append(lab)

    plot_query_and_neighbors(
        query_img01=tensor_img_to_numpy01(q_img_t),
        query_label=q_label,
        neighbor_imgs01=r_imgs,
        neighbor_labels=r_labels,
        neighbor_distances=r_dists,
        title=f"Latent-space radius neighbors (r={radius:.3f}, found={len(r_nbrs)}) for val idx {q_idx}",
        save_name=f"fashion_radius_validx_{q_idx}_r_{radius:.4f}_found_{len(r_nbrs)}",
    )

# %% [markdown]
# #### Cluster sanity-check (show images from local neighborhoods in t-SNE)

# %%
tsne_knn = NearestNeighbors(n_neighbors=16, metric="euclidean")
tsne_knn.fit(latent_tsne)

# choose a few anchors from the t-SNE subset
anchors = np.random.choice(len(subset_indices), size=3, replace=False).tolist()
for a in anchors:
    # a is an index into latent_subset / latent_tsne; map back to original val_dataset index
    val_idx = int(subset_indices[a])
    q_img_t, q_label = get_dataset_image_and_label(val_dataset, val_idx)
    q_xy = latent_tsne[a].reshape(1, -1)

    d2, nn2 = tsne_knn.kneighbors(q_xy, n_neighbors=12, return_distance=True)
    nn2 = nn2[0].tolist()
    d2 = d2[0].tolist()

    imgs = []
    labs = []
    for j in nn2:
        vj = int(subset_indices[j])
        img_t, lab = get_dataset_image_and_label(val_dataset, vj)
        imgs.append(tensor_img_to_numpy01(img_t))
        labs.append(lab)

    plot_query_and_neighbors(
        query_img01=tensor_img_to_numpy01(q_img_t),
        query_label=q_label,
        neighbor_imgs01=imgs,
        neighbor_labels=labs,
        neighbor_distances=d2,
        title=f"t-SNE neighborhood (k=12) around val idx {val_idx}",
        save_name=f"fashion_tsne_neighborhood_validx_{val_idx}_k_12",
    )

# %% [markdown]
# 
# ## Step 5: Hybrid Image Generation
# 
# Using the latent space centroids, you can create hybrid images by interpolating between centroids of two classes.
# 
# ### Your Tasks:
# 1. Select two class centroids (e.g., "T-shirt" and "Sneaker").
# 2. Linearly interpolate between the centroids with a parameter `alpha` in [0, 1].
# 3. Decode the interpolated latent representations back into image space.
# 
# ### Hints:
# - Alternatively, if the images created from centroids look bad, you can take individual instances as a starting point from one class and go towards the instance embedding from other classes
# - Use a simple linear interpolation formula: `(1 - alpha) * centroid1 + alpha * centroid2`.
# - Visualize the hybrid images for different values of `alpha`.
# 
# Write your code to generate hybrid images below.
# 

# %%

def generate_hybrid_images(centroid1, centroid2, model, steps=15, save_name: str | None = None):
    model.eval()
    alphas = np.linspace(0, 1, steps)
    interpolated_vectors = []
    
    for alpha in alphas:
        # Interpolate
        vector = (1 - alpha) * centroid1 + alpha * centroid2
        interpolated_vectors.append(vector)
    
    interpolated_vectors = np.array(interpolated_vectors)
    # Convert to tensor
    interpolated_tensor = torch.tensor(interpolated_vectors, dtype=torch.float32).to(DEVICE)
    # Reshape for decoder: (Batch, latent_dim, 1, 1)
    interpolated_tensor = interpolated_tensor.view(interpolated_tensor.size(0), -1, 1, 1)
    
    with torch.no_grad():
        decoded_images = model.decoder(interpolated_tensor)
        decoded_images = decoded_images.cpu().numpy()
        
    # Denormalize
    decoded_images = (decoded_images * 0.5) + 0.5
    
    # Plot
    plt.figure(figsize=(20, 2))
    for i in range(steps):
        plt.subplot(1, steps, i + 1)
        plt.imshow(decoded_images[i].transpose(1, 2, 0).squeeze(), cmap='gray')
        plt.title(f"a={alphas[i]:.1f}")
        plt.axis("off")
    fig = plt.gcf()
    save_fig(save_name or "fashion_hybrid_interpolation", fig=fig)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

# Example: Interpolate between T-shirt (0) and Sneaker (7)
print("Generating hybrid images (T-shirt to Sneaker)...")
generate_hybrid_images(
    centroids[0],
    centroids[7],
    model,
    save_name=f"fashion_hybrid_{FASHION_CLASS_NAMES[0]}_to_{FASHION_CLASS_NAMES[7]}",
)

# Example: Interpolate between Trouser (1) and Bag (8)
print("Generating hybrid images (Trouser to Bag)...")
generate_hybrid_images(
    centroids[1],
    centroids[8],
    model,
    save_name=f"fashion_hybrid_{FASHION_CLASS_NAMES[1]}_to_{FASHION_CLASS_NAMES[8]}",
)

# %% [markdown]
# 
# ## Step 7: Challenge Exercise: Reimplement with CIFAR-100
# 
# Now that you've successfully implemented the Autoencoder for Fashion MNIST, your next challenge is to apply the same pipeline to the **CIFAR-100 dataset**. This dataset contains 100 classes of images, each with diverse objects, making it more challenging than Fashion MNIST.
# 
# ### Your Tasks:
# 1. Preprocess the CIFAR-100 dataset, ensuring the images are appropriately normalized and resized if needed.
# 2. Redefine the Autoencoder architecture to accommodate CIFAR-100's RGB images (3 channels).
# 3. Train the Autoencoder on CIFAR-100 and visualize the reconstructed images.
# 4. Compute class centroids in the latent space for selected CIFAR-100 classes (choose a manageable subset, such as 10 classes).
# 5. Generate hybrid images by interpolating between class centroids in the latent space.
# 6. Visualize the latent space clustering for the selected CIFAR-100 classes using PCA or t-SNE.
# 
# This exercise will test your understanding of the Autoencoder pipeline and challenge you to work with a more complex dataset.
# 

# %%
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# %% [markdown]
# #### 7.1. Dataset Preparation

# %%

transform_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset_cifar = datasets.CIFAR100(root='./data', train=True, transform=transform_cifar, download=True)
val_dataset_cifar = datasets.CIFAR100(root='./data', train=False, transform=transform_cifar, download=True)

train_loader_cifar = DataLoader(train_dataset_cifar, batch_size=BATCH_SIZE, shuffle=True)
val_loader_cifar = DataLoader(val_dataset_cifar, batch_size=BATCH_SIZE, shuffle=False)

# %% [markdown]
# #### 7.2. Autoencoder Architecture for CIFAR-100

# %%

class AutoencoderCIFAR(nn.Module):
    def __init__(self, latent_dim=128):
        super(AutoencoderCIFAR, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), # -> (32, 16, 16)
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # -> (64, 8, 8)
            nn.ReLU(),
            nn.Conv2d(64, latent_dim, 8) # -> (latent_dim, 1, 1)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 64, 8), # -> (64, 8, 8)
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), # -> (32, 16, 16)
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1), # -> (3, 32, 32)
            nn.Tanh()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

model_cifar = AutoencoderCIFAR().to(DEVICE)
optimizer_cifar = optim.Adam(model_cifar.parameters(), lr=LR)

# %% [markdown]
# #### 7.3. Train

# %%
print("\nTraining Autoencoder on CIFAR-100...")
for epoch in range(EPOCHS):
    train_loss = train_epoch(model_cifar, train_loader_cifar, criterion, optimizer_cifar)
    print(f"CIFAR Epoch [{epoch+1}/{EPOCHS}], Loss: {train_loss:.4f}")

# %%
# Visualize Reconstruction
def visualize_reconstruction_cifar(model, dataloader, n=8, save_name: str | None = None):
    model.eval()
    with torch.no_grad():
        data = next(iter(dataloader))
        img, _ = data
        img = img.to(DEVICE)
        output = model(img)
        
        img = img.cpu().numpy()
        output = output.cpu().numpy()
        
        # Denormalize
        img = (img * 0.5) + 0.5
        output = (output * 0.5) + 0.5
        
        plt.figure(figsize=(20, 4))
        for i in range(n):
            # Original
            plt.subplot(2, n, i + 1)
            plt.imshow(np.transpose(img[i], (1, 2, 0)))
            plt.title("Original")
            plt.axis("off")
            
            # Reconstruction
            plt.subplot(2, n, i + 1 + n)
            plt.imshow(np.transpose(output[i], (1, 2, 0)))
            plt.title("Reconstructed")
            plt.axis("off")
        fig = plt.gcf()
        save_fig(save_name or "cifar_reconstruction", fig=fig)
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

# %%

print("Visualizing CIFAR-100 Reconstruction...")
visualize_reconstruction_cifar(model_cifar, val_loader_cifar, save_name="cifar_reconstruction_baseline")


# %% [markdown]
# #### 7.4. Latent Space & Centroids

# %%

print("Extracting CIFAR-100 latent vectors...")
latent_vectors_c, labels_c = get_latent_vectors(model_cifar, val_loader_cifar)

# Compute Centroids for all classes (0-99)
all_classes_range = range(100)
centroids_c = []
for c in all_classes_range:
    class_indices = np.where(labels_c == c)[0]
    if len(class_indices) > 0:
        class_vectors = latent_vectors_c[class_indices]
        centroid = np.mean(class_vectors, axis=0)
        centroids_c.append(centroid)
    else:
        # Append zeros if class missing
        centroids_c.append(np.zeros(latent_vectors_c.shape[1]))
centroids_c = np.array(centroids_c)
print(f"Computed {len(centroids_c)} centroids.")

# %% [markdown]
# #### 7.5. Hybrid Images

# %%
print("Generating Hybrid Images CIFAR-100 (Random Pairs)...")
if len(centroids_c) >= 2:
    def generate_hybrid_images_cifar(centroid1, centroid2, model, steps=10, save_name: str | None = None):
        model.eval()
        alphas = np.linspace(0, 1, steps)
        interpolated_vectors = []
        
        for alpha in alphas:
            vector = (1 - alpha) * centroid1 + alpha * centroid2
            interpolated_vectors.append(vector)
        
        interpolated_vectors = np.array(interpolated_vectors)
        interpolated_tensor = torch.tensor(interpolated_vectors, dtype=torch.float32).to(DEVICE)
        interpolated_tensor = interpolated_tensor.view(interpolated_tensor.size(0), -1, 1, 1)
        
        with torch.no_grad():
            decoded_images = model.decoder(interpolated_tensor)
            decoded_images = decoded_images.cpu().numpy()
            
        decoded_images = (decoded_images * 0.5) + 0.5
        
        plt.figure(figsize=(20, 2))
        for i in range(steps):
            plt.subplot(1, steps, i + 1)
            plt.imshow(np.transpose(decoded_images[i], (1, 2, 0)))
            plt.title(f"a={alphas[i]:.1f}")
            plt.axis("off")
        fig = plt.gcf()
        save_fig(save_name or "cifar_hybrid_interpolation", fig=fig)
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

# Generate 5 random rows
    for row_i in range(5):
        idx1, idx2 = random.sample(range(len(centroids_c)), 2)
        print(f"Hybrid: Class {idx1} -> Class {idx2}")
        generate_hybrid_images_cifar(
            centroids_c[idx1],
            centroids_c[idx2],
            model_cifar,
            save_name=f"cifar_hybrid_row_{row_i+1}_class_{idx1}_to_{idx2}",
        )


# %%
print("Computing t-SNE for CIFAR-100 (First 10 Classes)...")
vis_classes = range(10)
subset_indices_c = np.where(np.isin(labels_c, vis_classes))[0]
if len(subset_indices_c) > 1000:
    subset_indices_c = np.random.choice(subset_indices_c, 1000, replace=False)

latent_subset_c = latent_vectors_c[subset_indices_c]
labels_subset_c = labels_c[subset_indices_c]

tsne_c = TSNE(n_components=2, random_state=42)
latent_tsne_c = tsne_c.fit_transform(latent_subset_c)

plt.figure(figsize=(10, 8))
scatter = plt.scatter(latent_tsne_c[:, 0], latent_tsne_c[:, 1], c=labels_subset_c, cmap='tab10', alpha=0.6)
plt.colorbar(scatter, label='Class ID')
plt.title("t-SNE of CIFAR-100 Latent Space (First 10 Classes)")
fig = plt.gcf()
save_fig("cifar_tsne_first_10_classes", fig=fig)
if SHOW_PLOTS:
    plt.show()
plt.close(fig)


# %%
print("Computing t-SNE for CIFAR-100 (All Classes)...")
if len(latent_vectors_c) > 2000:
    indices_all = np.random.choice(len(latent_vectors_c), 2000, replace=False)
else:
    indices_all = np.arange(len(latent_vectors_c))

latent_subset_all = latent_vectors_c[indices_all]
labels_subset_all = labels_c[indices_all]

tsne_all = TSNE(n_components=2, random_state=42)
latent_tsne_all = tsne_all.fit_transform(latent_subset_all)

plt.figure(figsize=(12, 10))
# Use 'nipy_spectral' or 'jet' to distinguish many classes
scatter_all = plt.scatter(latent_tsne_all[:, 0], latent_tsne_all[:, 1], c=labels_subset_all, cmap='nipy_spectral', alpha=0.6, s=10)
plt.colorbar(scatter_all, label='Class ID')
plt.title("t-SNE of CIFAR-100 Latent Space (All Classes)")
fig = plt.gcf()
save_fig("cifar_tsne_all_classes", fig=fig)
if SHOW_PLOTS:
    plt.show()
plt.close(fig)


# %% [markdown]
# ## Experiment - Larger Latent Space

# %% [markdown]
# We will now experiment with a larger latent space (latent_dim=512) and a slightly deeper architecture to see if it improves reconstruction quality.

# %%
class AutoencoderCIFAR_Large(nn.Module):
    def __init__(self, latent_dim=512):
        super(AutoencoderCIFAR_Large, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), # -> (32, 16, 16)
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # -> (64, 8, 8)
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # -> (128, 4, 4)
            nn.ReLU(),
            nn.Conv2d(128, latent_dim, 4) # -> (latent_dim, 1, 1)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, 4), # -> (128, 4, 4)
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), # -> (64, 8, 8)
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), # -> (32, 16, 16)
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1), # -> (3, 32, 32)
            nn.Tanh()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

model_large = AutoencoderCIFAR_Large(latent_dim=512).to(DEVICE)
optimizer_large = optim.Adam(model_large.parameters(), lr=LR)

print("Training Large Autoencoder on CIFAR-100 (Latent Dim: 512)...")
print(model_large)


# %%
for epoch in range(EPOCHS):
    train_loss = train_epoch(model_large, train_loader_cifar, criterion, optimizer_large)
    print(f"Large Model Epoch [{epoch+1}/{EPOCHS}], Loss: {train_loss:.4f}")

print("Visualizing Large Model Reconstruction...")
visualize_reconstruction_cifar(model_large, val_loader_cifar, save_name="cifar_reconstruction_large_512")

# %% [markdown]
# #### Latent Space Analysis for Large Model

# %%
print("Extracting Large Model latent vectors...")
latent_vectors_l, labels_l = get_latent_vectors(model_large, val_loader_cifar)

print("Computing t-SNE for Large Model (All Classes)...")
if len(latent_vectors_l) > 2000:
    indices_l = np.random.choice(len(latent_vectors_l), 2000, replace=False)
else:
    indices_l = np.arange(len(latent_vectors_l))

latent_subset_l = latent_vectors_l[indices_l]
labels_subset_l = labels_l[indices_l]

tsne_l = TSNE(n_components=2, random_state=42)
latent_tsne_l = tsne_l.fit_transform(latent_subset_l)

plt.figure(figsize=(12, 10))
scatter_l = plt.scatter(latent_tsne_l[:, 0], latent_tsne_l[:, 1], c=labels_subset_l, cmap='nipy_spectral', alpha=0.6, s=10)
plt.colorbar(scatter_l, label='Class ID')
plt.title("t-SNE of Large Latent Space (512-dim)")
fig = plt.gcf()
save_fig("cifar_large_tsne_all_classes_512dim", fig=fig)
if SHOW_PLOTS:
    plt.show()
plt.close(fig)


# %% [markdown]
# #### Hybrid Images with Large Model

# %%
print("Generating Hybrid Images with Large Model (Random Pairs)...")

# Compute Centroids for Large Model
centroids_l = []
for c in range(100):
    class_indices = np.where(labels_l == c)[0]
    if len(class_indices) > 0:
        class_vectors = latent_vectors_l[class_indices]
        centroid = np.mean(class_vectors, axis=0)
        centroids_l.append(centroid)
    else:
        centroids_l.append(np.zeros(latent_vectors_l.shape[1]))
centroids_l = np.array(centroids_l)

if len(centroids_l) >= 2:
    def generate_hybrid_images_large(centroid1, centroid2, model, steps=10, save_name: str | None = None):
        model.eval()
        alphas = np.linspace(0, 1, steps)
        interpolated_vectors = []
        
        for alpha in alphas:
            vector = (1 - alpha) * centroid1 + alpha * centroid2
            interpolated_vectors.append(vector)
        
        interpolated_vectors = np.array(interpolated_vectors)
        interpolated_tensor = torch.tensor(interpolated_vectors, dtype=torch.float32).to(DEVICE)
        interpolated_tensor = interpolated_tensor.view(interpolated_tensor.size(0), -1, 1, 1)
        
        with torch.no_grad():
            decoded_images = model.decoder(interpolated_tensor)
            decoded_images = decoded_images.cpu().numpy()
            
        decoded_images = (decoded_images * 0.5) + 0.5
        
        plt.figure(figsize=(20, 2))
        for i in range(steps):
            plt.subplot(1, steps, i + 1)
            plt.imshow(np.transpose(decoded_images[i], (1, 2, 0)))
            plt.title(f"a={alphas[i]:.1f}")
            plt.axis("off")
        fig = plt.gcf()
        save_fig(save_name or "cifar_large_hybrid_interpolation_512dim", fig=fig)
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)
    # Generate 5 random rows
    for row_i in range(5):
        idx1, idx2 = random.sample(range(len(centroids_l)), 2)
        print(f"Large Model Hybrid: Class {idx1} -> Class {idx2}")
        generate_hybrid_images_large(
            centroids_l[idx1],
            centroids_l[idx2],
            model_large,
            save_name=f"cifar_large_hybrid_row_{row_i+1}_class_{idx1}_to_{idx2}",
        )



