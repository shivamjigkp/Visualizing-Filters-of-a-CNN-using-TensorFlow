"""
Visualizing Filters of a CNN using TensorFlow
------------------------------------------------
This project visualizes what a Convolutional Neural Network "sees" by:

1. Plotting the RAW FILTER WEIGHTS of the first convolutional layer
   (only meaningful for the first layer, since deeper filters operate
   on feature maps, not raw pixels).

2. Using GRADIENT ASCENT to generate synthetic input images that
   MAXIMALLY ACTIVATE each filter in a chosen convolutional layer.
   This works for any layer, including deep ones, and reveals the
   visual pattern each filter has learned to detect (edges, textures,
   colors, shapes, etc.).

Model used: VGG16 pretrained on ImageNet (tf.keras.applications).

Install dependencies first:
    pip install tensorflow matplotlib numpy pillow
"""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# =====================================================================
# 1. LOAD PRETRAINED MODEL
# =====================================================================
print("Loading VGG16 (pretrained on ImageNet)...")
model = tf.keras.applications.VGG16(weights="imagenet", include_top=False)
model.summary()

# List all convolutional layer names available for visualization
CONV_LAYER_NAMES = [layer.name for layer in model.layers if "conv" in layer.name]
print("\nAvailable conv layers:")
print(CONV_LAYER_NAMES)


# =====================================================================
# 2. VISUALIZE RAW FILTER WEIGHTS (FIRST CONV LAYER ONLY)
# =====================================================================
def visualize_raw_filters(model, layer_name="block1_conv1", n_filters=32, save_path="raw_filters.png"):
    """
    Plots the raw learned weights of a convolutional layer as small
    RGB images. Only interpretable for the very first conv layer,
    since it operates directly on the 3-channel input image.
    """
    layer = model.get_layer(layer_name)
    filters, biases = layer.get_weights()  # filters shape: (h, w, in_channels, out_channels)

    # Normalize filter values to 0-1 for display
    f_min, f_max = filters.min(), filters.max()
    filters = (filters - f_min) / (f_max - f_min)

    n_filters = min(n_filters, filters.shape[-1])
    grid_size = int(np.ceil(np.sqrt(n_filters)))

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n_filters:
            f = filters[:, :, :, i]
            ax.imshow(f)
    fig.suptitle(f"Raw Filter Weights — Layer: {layer_name}", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved raw filter visualization to {save_path}")


# =====================================================================
# 3. GRADIENT ASCENT: VISUALIZE WHAT EACH FILTER "WANTS TO SEE"
# =====================================================================
IMG_WIDTH, IMG_HEIGHT = 180, 180


def get_feature_extractor(model, layer_name):
    """Builds a model that outputs the activations of a target layer."""
    layer = model.get_layer(layer_name)
    return tf.keras.Model(inputs=model.inputs, outputs=layer.output)


def compute_filter_loss(activation, filter_index):
    """
    Loss = mean activation of a single filter (channel), ignoring
    border pixels to avoid edge-artifact bias.
    """
    filter_activation = activation[:, 2:-2, 2:-2, filter_index]
    return tf.reduce_mean(filter_activation)


@tf.function
def gradient_ascent_step(feature_extractor, img, filter_index, learning_rate):
    with tf.GradientTape() as tape:
        tape.watch(img)
        activation = feature_extractor(img)
        loss = compute_filter_loss(activation, filter_index)
    grads = tape.gradient(loss, img)
    grads = tf.math.l2_normalize(grads)  # normalize gradients for stable steps
    img += learning_rate * grads
    return loss, img


def initialize_image():
    """Start from random noise centered around gray, slightly randomized."""
    img = tf.random.uniform((1, IMG_WIDTH, IMG_HEIGHT, 3), dtype=tf.float32)
    return (img - 0.5) * 0.25


def visualize_filter(feature_extractor, filter_index, iterations=30, learning_rate=10.0):
    """Runs gradient ascent to find the pattern that maximizes one filter."""
    img = initialize_image()
    for _ in range(iterations):
        loss, img = gradient_ascent_step(feature_extractor, img, filter_index, learning_rate)
    return deprocess_image(img[0].numpy()), loss.numpy()


def deprocess_image(img):
    """Converts a raw gradient-ascent tensor back into a viewable RGB image."""
    img -= img.mean()
    img /= img.std() + 1e-5
    img *= 0.15

    img = img[25:-25, 25:-25, :]  # crop border artifacts

    img += 0.5
    img = np.clip(img, 0, 1)
    img *= 255
    return np.clip(img, 0, 255).astype("uint8")


def visualize_layer_filters(model, layer_name="block3_conv1", n_filters=16, save_path="filter_patterns.png"):
    """
    Generates and plots the maximizing input pattern for the first
    n_filters filters of the given layer.
    """
    feature_extractor = get_feature_extractor(model, layer_name)
    print(f"\nRunning gradient ascent for layer '{layer_name}' ({n_filters} filters)...")

    results = []
    for filter_index in range(n_filters):
        img, loss = visualize_filter(feature_extractor, filter_index)
        results.append(img)
        print(f"  Filter {filter_index:>3}: loss = {loss:.4f}")

    grid_size = int(np.ceil(np.sqrt(n_filters)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n_filters:
            ax.imshow(results[i])
            ax.set_title(f"Filter {i}", fontsize=8)
    fig.suptitle(f"Filter Activation Patterns — Layer: {layer_name}", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved filter pattern visualization to {save_path}")


# =====================================================================
# 4. RUN THE VISUALIZATIONS
# =====================================================================
if __name__ == "__main__":
    # A) Raw filter weights (shallow, interpretable layer only)
    visualize_raw_filters(model, layer_name="block1_conv1", n_filters=32)

    # B) Gradient-ascent-generated patterns for a shallow layer (edges/colors)
    visualize_layer_filters(model, layer_name="block1_conv1", n_filters=16,
                             save_path="filter_patterns_block1.png")

    # C) Gradient-ascent-generated patterns for a deeper layer (textures/shapes)
    visualize_layer_filters(model, layer_name="block3_conv1", n_filters=16,
                             save_path="filter_patterns_block3.png")

    # D) Gradient-ascent-generated patterns for a very deep layer (complex patterns)
    visualize_layer_filters(model, layer_name="block5_conv1", n_filters=16,
                             save_path="filter_patterns_block5.png")

    print("\nDone. Compare block1 (simple edges/colors) vs block5 "
          "(complex textures/shapes) to see how filters grow more abstract with depth.")
