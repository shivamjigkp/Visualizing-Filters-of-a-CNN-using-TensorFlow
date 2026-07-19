# Visualizing Filters of a CNN using TensorFlow

Visualizes what a Convolutional Neural Network "sees" by inspecting a pretrained VGG16 (ImageNet) model in two ways:

1. **Raw filter weights** — plots the actual learned weight kernels of the first conv layer directly as small RGB images.
2. **Gradient ascent (activation maximization)** — generates synthetic input images that maximally activate each filter in a chosen layer, revealing the pattern that filter has learned to detect. Works for any layer, shallow or deep.

Comparing shallow layers (`block1_conv1`) to deep layers (`block5_conv1`) shows how filters evolve from simple edges/colors to complex textures and shapes.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python cnn_filter_visualization.py
```

## Output

- `raw_filters.png` — raw weight kernels of the first conv layer
- `filter_patterns_block1.png` — activation-maximizing patterns, shallow layer
- `filter_patterns_block3.png` — activation-maximizing patterns, mid layer
- `filter_patterns_block5.png` — activation-maximizing patterns, deep layer

## Configuration

Edit the `__main__` block in `cnn_filter_visualization.py` to:
- Change `layer_name` to any layer listed in the printed `CONV_LAYER_NAMES`
- Change `n_filters` to visualize more/fewer filters per layer
- Adjust `iterations` / `learning_rate` in `visualize_filter()` for sharper or faster results
