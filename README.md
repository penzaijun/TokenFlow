# Discrete Token Flow Matching (DFM)

A lightweight research codebase exploring discrete flow matching on tokens. It includes:

- MNIST toy setup (unconditional and class-conditional) trained directly on 10-level quantized pixels.
- Human motion pipeline on HumanML3D using a VQ-VAE tokenizer and a conditional TokenFlow model driven by CLIP text embeddings.
- Sampling, visualization helpers, and simple preprocessing utilities.

> Note: Parts of the motion pipeline are research/experimental. Some scripts expect data prepared in a specific layout (documented below).

## Contents

- `train.py` — Train TokenFlow on MNIST tokens (optional class conditioning).
- `sample_mnist.py` — Sample MNIST images from a trained checkpoint and export a grid.
- `src/` — Core modules (TokenFlow models, VQ-VAE, datasets, motion utilities).
- `train_vqvae.py` — Train a VQ-VAE on HumanML3D 263-D joint features.
- `train_motion.py` — Train a conditional TokenFlow on VQ tokens with CLIP text conditioning.
- `sample_motion.py` — Sample motion tokens with TokenFlow and decode to joints via VQ-VAE.
- `preprocess.py` — Utilities to prepare data.
- `animation.py` — Turn decoded joint sequences (`.npy`) into simple stick-figure mp4s.
- `compose_animation_strip.py` — Compose a horizontal strip of frames from an mp4 (with optional caption).

## MNIST: Train and Sample

Train on 10-level quantized MNIST pixels (flattened tokens of length `image_size * image_size`):

```
# Unconditional
python train.py --name mnist_u --conditional 0 --epochs 20 --batch-size 64

# Class-conditional
python train.py --name mnist_c --conditional 1 --epochs 20 --batch-size 64
```

Sample from a trained checkpoint and save a grid image:

```
# Replace the ckpt path with your best checkpoint
python sample_mnist.py --ckpt checkpoints/mnist_u/best.pt --num-samples 6 --steps 200 --out samples/mnist_grid.png

# If the checkpoint is conditional, you can fix a class label
python sample_mnist.py --ckpt checkpoints/mnist_c/best.pt --num-samples 6 --steps 200 --class-id 3 --out samples/mnist_c3.png
```

## Human Motion (HumanML3D) Pipeline

The motion pipeline tokenizes HumanML3D joint sequences with a VQ-VAE and trains a conditional TokenFlow model guided by text (CLIP embeddings).

### Expected data layout

Place files under `./data/HumanML3D` with the following structure (paths can be changed via flags):

```
./data/HumanML3D/
  all.txt                # list of sequence names (e.g., 000001, 000002, ...)
  train.txt, val.txt, test.txt
  new_joint_vecs/        # per-sequence .npy arrays shaped (T, 263)
  texts/                 # per-sequence .txt; each line like: raw#tagged#0.0#0.0
```

### 1) Preprocess joint features (pad/truncate to fixed T) [optional]

The function `preprocess.preprocess_humanml3d` builds a single compressed NPZ (default `preprocessed_joints.npz`) containing each sequence padded to `max_frame` (default 200). 

### 2) Train VQ-VAE on joint features

```
python train_vqvae.py \
  --name vqvae \
  --data-root ./data/HumanML3D \
  --batch-size 64 \
  --segment-len 200 \
  --epochs 500
```

### 3) Tokenize sequences with VQ-VAE encodings

After VQ-VAE training, produce a token NPZ mapping each sequence name -> `(T,)` integer codes and store `code_num` metadata. 

### 4) Precompute CLIP text embeddings

```
from preprocess import preprocess_humanml3d_texts_to_clip
preprocess_humanml3d_texts_to_clip(
    texts_dir='./data/HumanML3D/texts',
    all_list_path='./data/HumanML3D/all.txt',
    out_npz_path='./data/HumanML3D/clip_text_embeddings.npz',
    model_name='openai/clip-vit-base-patch16',
    batch_size=8,
    normalize=False,
)
```

### 5) Train conditional TokenFlow on tokens + CLIP

```
python train_motion.py \
  --name motion_tokenflow \
  --data-root ./data/HumanML3D \
  --tokens-npz vq_tokens.npz \
  --clip-npz clip_text_embeddings.npz \
  --batch-size 8 \
  --epochs 100
```

### 6) Sample motions and visualize

Sample with the trained flow, decode with VQ-VAE, and save joint arrays:

```
python sample_motion.py \
  --ckpt checkpoints/motion_tokenflow/best.pt \
  --vqvae-ckpt checkpoints/vqvae/best.pt \
  --data-root ./data/HumanML3D \
  --out-dir ./samples/motion_joints \
  --split test \
  --steps 200
```

Turn joint arrays into videos (simple stick figure renderer):

```
python animation.py --src-dir ./samples/motion_joints --out-dir ./data/HumanML3D/animation --fps 20
```
