import os
from os.path import join as pjoin
from typing import List, Optional, Tuple, Dict, Any
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

# Optional heavy deps are imported lazily in the text->CLIP function


def pad_to_length(arr: np.ndarray, target_len: int, pad_value: float = 0.0) -> np.ndarray:
    t = int(arr.shape[0])
    if t <= target_len:
        return np.pad(arr, ((0, target_len - t), (0, 0)), mode='constant', constant_values=pad_value)
    else:
        return arr[:target_len, :]


def _try_plot_hist(data: np.ndarray, title: str, xlabel: str, out_path: str, bins: int = 80) -> Optional[str]:
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.hist(data, bins=bins, edgecolor='k', linewidth=0.3)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path



def preprocess_humanml3d(
    source_path: str = './data/HumanML3D/new_joint_vecs',
    all_list_path: str = './data/HumanML3D/all.txt',
    out_npz_path: str = './data/HumanML3D/preprocessed_joints.npz',
    max_frame: int = 200,
    reshape_dim: int = 263,
    visualize: bool = True,
    visualize_dir: str = './data/HumanML3D/analysis'
) -> Dict[str, Any]:
    """
    Load HumanML3D 263-D joint feature vectors ("new joint vec") listed in `all_list_path`,
    pad to a common length, and save a single compressed NPZ where each sequence is stored
    under its `name` key for direct indexing:
      np.load(file)[name] -> (T_pad, 263) float32.
    Also stores original length for each sequence under the key `<name>_len`.

    Additionally, saves simple histograms for frame lengths and joint values if visualize=True.

    Truncation/padding policy: All sequences are truncated/padded to exactly 200 frames.

    Returns a summary dict with basic stats and output paths.
    """

    with open(all_list_path, 'r', encoding='utf-8') as f:
        names = [ln.strip() for ln in f if ln.strip()]
    n = len(names)
    if n == 0:
        raise ValueError(f'Empty list: {all_list_path}')

    viz_paths: Dict[str, Optional[str]] = {'frame_lengths_hist': None, 'joint_values_hist': None}

    lengths: List[int] = []
    missing: List[str] = []

    # Pass 1: probe lengths and (optional) max_frame
    max_found = -1
    for name in tqdm(names, desc='Pass 1: scan lengths'):
        npy_path = pjoin(source_path, f'{name}.npy')
        if not os.path.exists(npy_path):
            missing.append(name)
            lengths.append(0)
            continue
        dat = np.load(npy_path)
        dat = dat.reshape(-1, reshape_dim)
        t = int(dat.shape[0])
        lengths.append(t)
        if t > max_found:
            max_found = t

    if missing:
        print(f'[preprocess] Warning: {len(missing)} files listed but not found. They will be zero-length.')

    if max_found <= 0:
        raise ValueError('Unable to determine valid max frame length from data.')

    # After scanning lengths, plot frame length distribution first (if requested)
    out_lengths = np.array(lengths, dtype=np.int32)
    if visualize:
        viz_paths['frame_lengths_hist'] = _try_plot_hist(
            data=out_lengths[out_lengths > 0],
            title='Frame Length Distribution',
            xlabel='Frames per sequence',
            out_path=pjoin(visualize_dir, 'frame_lengths_hist.png'),
            bins=80,
        )

    # Enforce fixed truncation/padding
    pad_len = max_frame

    # Pass 2: build dictionary entries per sequence
    d = reshape_dim
    out_names = np.array(names, dtype='<U64')
    out_dict: Dict[str, np.ndarray] = {}

    # For joint value visualization, collect all values for histogram
    sample_values: List[np.ndarray] = []

    for i, name in enumerate(tqdm(names, desc='Pass 2: load+pad')):
        npy_path = pjoin(source_path, f'{name}.npy')
        if not os.path.exists(npy_path) or out_lengths[i] == 0:
            continue
        dat = np.load(npy_path).reshape(-1, d).astype(np.float32)
        dat_padded = pad_to_length(dat, pad_len)
        out_dict[name] = dat_padded
        out_dict[f"{name}_len"] = np.array(dat.shape[0], dtype=np.int32)

        if visualize:
            # Collect all joint values (flattened) for histogram
            sample_values.append(dat.reshape(-1))

    os.makedirs(os.path.dirname(out_npz_path) or '.', exist_ok=True)
    meta = dict(
        names=out_names,
        pad_len=np.array(pad_len, dtype=np.int32),
        reshape_dim=np.array(d, dtype=np.int32),
        source_path=np.array(source_path)
    )
    np.savez_compressed(out_npz_path, **out_dict, **meta)

    if visualize:
        # Joint values distribution
        if sample_values:
            sampled = np.concatenate(sample_values)
            viz_paths['joint_values_hist'] = _try_plot_hist(
                data=sampled,
                title='Joint Values Distribution',
                xlabel='Joint value',
                out_path=pjoin(visualize_dir, 'joint_values_hist.png'),
                bins=120,
            )

    summary = {
        'out_npz_path': out_npz_path,
        'num_sequences': int(n),
        'max_frame_used': int(pad_len),
        'max_frame_found': int(max_found),
        'num_missing': int(len(missing)),
        'visualizations': viz_paths,
    }
    print('[preprocess] Done:', summary)
    return summary


def preprocess_humanml3d_texts_to_clip(
    texts_dir: str = './data/HumanML3D/texts',
    all_list_path: str = './data/HumanML3D/all.txt',
    out_npz_path: str = './data/HumanML3D/clip_text_embeddings.npz',
    model_name: str = 'openai/clip-vit-base-patch16',
    batch_size: int = 1,
    normalize: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:

    try:
        import torch
        from transformers import CLIPTokenizer, CLIPModel
    except Exception as e:
        raise RuntimeError(
            'transformers/torch are required for text->CLIP preprocessing. '
            'Please install: pip install transformers torch --upgrade'
        ) from e

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with open(all_list_path, 'r', encoding='utf-8') as f:
        names = [ln.strip() for ln in f if ln.strip()]
    if not names:
        raise ValueError(f'Empty list: {all_list_path}')

    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    def _read_raw_sentences(txt_path: str) -> List[str]:
        # raw_sent#tagged#0.0#0.0
        sents: List[str] = []
        with open(txt_path, 'r', encoding='utf-8') as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                raw = ln.split('#', 1)[0].strip()
                if raw:
                    sents.append(raw)
        return sents

    def _encode_batch(text_batch: List[str]) -> np.ndarray:
        with torch.no_grad():
            tok = tokenizer(
                text_batch,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors='pt',
            )
            tok = {k: v.to(device) for k, v in tok.items()}
            feats = model.get_text_features(**tok)  # [B, 512]
            if normalize:
                feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
            return feats.detach().cpu().to(torch.float32).numpy()

    out_dict: Dict[str, np.ndarray] = {}
    missing: List[str] = []
    dims_guess: Optional[int] = None

    for name in tqdm(names, desc='CLIP text embeddings'):
        path = pjoin(texts_dir, f'{name}.txt')
        if not os.path.exists(path):
            missing.append(name)
            continue
        sents = _read_raw_sentences(path)
        if not sents:
            missing.append(name)
            continue

        feats_list: List[np.ndarray] = []
        for i in range(0, len(sents), batch_size):
            batch = sents[i:i + batch_size]
            feats_np = _encode_batch(batch)  # [b, d]
            feats_list.append(feats_np)
        feats_all = np.concatenate(feats_list, axis=0)  # [N, d]
        feats_all = feats_all.astype(np.float32)

        out_dict[name] = feats_all
        if dims_guess is None:
            dims_guess = int(feats_all.shape[1])

    meta = dict(
        names=np.array(list(out_dict.keys()), dtype='<U64'),
        model=np.array(model_name),
        normalized=np.array(bool(normalize)),
        dim=np.array(int(dims_guess or 0), dtype=np.int32),
        source_texts_dir=np.array(texts_dir),
    )

    os.makedirs(os.path.dirname(out_npz_path) or '.', exist_ok=True)
    np.savez_compressed(out_npz_path, **out_dict, **meta)

    summary = {
        'out_npz_path': out_npz_path,
        'num_sequences': int(len(out_dict)),
        'num_listed': int(len(names)),
        'num_missing_or_empty': int(len(missing)),
        'embedding_dim': int(dims_guess or 0),
        'model': model_name,
        'normalized': bool(normalize),
    }
    print('[preprocess] Text->CLIP done:', summary)
    return summary

def preprocess_humanml3d_to_vq_tokens(
    vqvae_ckpt_path: str,
    source_path: str = './data/HumanML3D/new_joint_vecs',
    all_list_path: str = './data/HumanML3D/all.txt',
    out_npz_path: str = './data/HumanML3D/vq_tokens.npz',
    max_tokens: int = 50,
    reshape_dim: int = 263,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Use a specified VQ-VAE checkpoint to encode HumanML3D joint sequences into
    discrete token sequences and save as a compressed NPZ file mapping
    `name -> tokens (max_tokens,) int64`.

    Pipeline changes:
      - No batching; uses batch size = 1.
      - After loading each sequence, normalize using Mean.npy/Std.npy under the
        HumanML3D root directory.
      - Encode to VQ tokens, then pad/truncate tokens to `max_tokens` using
        pad id 512 as the blank class.
      - Also run VQ-VAE forward pass to compute L1 loss on normalized features.

    The VQ-VAE architecture is inferred from the checkpoint's saved args.
    """

    try:
        import torch
        from src.vqvae import VQVae
    except Exception as e:
        raise RuntimeError(
            'PyTorch and project modules are required to run VQ-VAE encoding.'
        ) from e

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dev = torch.device(device)

    # Load names
    with open(all_list_path, 'r', encoding='utf-8') as f:
        names_all = [ln.strip() for ln in f if ln.strip()]
    if not names_all:
        raise ValueError(f'Empty list: {all_list_path}')

    # Build model from checkpoint args
    ckpt = torch.load(vqvae_ckpt_path, map_location='cpu')
    ckpt_args = ckpt.get('args', {})
    code_num = int(ckpt_args.get('code_num', 512))
    code_dim = int(ckpt_args.get('code_dim', 512))
    width = int(ckpt_args.get('width', 512))
    depth = int(ckpt_args.get('depth', 3))
    down_t = int(ckpt_args.get('down_t', 3))
    stride_t = int(ckpt_args.get('stride_t', 2))
    dilation_growth_rate = int(ckpt_args.get('dilation_growth_rate', 3))
    quantizer = ckpt_args.get('quantizer', 'ema_reset')
    norm = ckpt_args.get('norm', None)
    activation = ckpt_args.get('activation', 'relu')

    model = VQVae(
        nfeats=reshape_dim,
        quantizer=quantizer,
        code_num=code_num,
        code_dim=code_dim,
        output_emb_width=code_dim,
        down_t=down_t,
        stride_t=stride_t,
        width=width,
        depth=depth,
        dilation_growth_rate=dilation_growth_rate,
        norm=norm,
        activation=activation,
    )
    sd = ckpt.get('model', ckpt)
    model.load_state_dict(sd, strict=True)
    model.to(dev)
    model.eval()

    # Locate and load normalization stats
    data_root = os.path.dirname(os.path.abspath(source_path))
    mean_path = pjoin(data_root, 'Mean.npy')
    std_path = pjoin(data_root, 'Std.npy')
    if not os.path.isfile(mean_path) or not os.path.isfile(std_path):
        raise FileNotFoundError(f'Mean/Std files not found under {data_root}. Expected Mean.npy and Std.npy')
    mean_np = np.load(mean_path).astype(np.float32).reshape(-1)
    std_np = np.load(std_path).astype(np.float32).reshape(-1)
    mean_t = torch.from_numpy(mean_np).to(dev)
    std_t = torch.from_numpy(std_np).to(dev)

    # Iterate and encode (batch size = 1)
    out_dict: Dict[str, np.ndarray] = {}
    missing: List[str] = []
    used_names: List[str] = []
    l1_losses: List[float] = []

    for name in tqdm(names_all, desc='VQ-VAE encode'):
        npy_path = pjoin(source_path, f'{name}.npy')
        if not os.path.exists(npy_path):
            missing.append(name)
            continue
        dat = np.load(npy_path)
        dat = dat.reshape(-1, reshape_dim).astype(np.float32)

        # Normalize: (T, D) using per-feature mean/std
        x_np = (dat - mean_np) / std_np

        # Encode with batch size 1
        with torch.no_grad():
            xt = torch.from_numpy(x_np).to(dev).unsqueeze(0)  # (1, T, D)
            if xt.shape[1]<=4:
                print(name)
                continue
            # VQ encode to tokens
            tokens_t, _ = model.encode(xt)  # (1, T_latent)
            tokens_1d = tokens_t[0].detach().cpu().to(torch.long).numpy()  # (T_latent,)

            # Forward for L1 loss in normalized space
            x_rec, _, _ = model(xt)  # (1, T, D)
            # Align lengths if any discrepancy (should match, but be safe)
            T_in = xt.shape[1]
            T_rec = x_rec.shape[1]
            T_min = int(min(T_in, T_rec))
            l1 = torch.nn.functional.l1_loss(x_rec[:, :T_min], xt[:, :T_min], reduction='mean').item()
            l1_losses.append(float(l1))

        # Post-process tokens: pad/truncate to max_tokens with pad id 512
        pad_id = 512
        if tokens_1d.shape[0] < max_tokens:
            pad_len = max_tokens - int(tokens_1d.shape[0])
            tokens_proc = np.pad(tokens_1d, (0, pad_len), mode='constant', constant_values=pad_id)
        else:
            tokens_proc = tokens_1d[:max_tokens]

        out_dict[name] = tokens_proc.astype(np.int64)
        used_names.append(name)

    # Save
    os.makedirs(os.path.dirname(out_npz_path) or '.', exist_ok=True)
    meta = dict(
        names=np.array(used_names, dtype='<U64'),
        reshape_dim=np.array(int(reshape_dim), dtype=np.int32),
        max_tokens=np.array(int(max_tokens), dtype=np.int32),
        pad_token_id=np.array(512, dtype=np.int32),
        code_num=np.array(int(code_num), dtype=np.int32),
        down_t=np.array(int(down_t), dtype=np.int32),
        stride_t=np.array(int(stride_t), dtype=np.int32),
        source_path=np.array(source_path),
        checkpoint_path=np.array(vqvae_ckpt_path),
        avg_l1_loss=np.array(float(np.mean(l1_losses) if l1_losses else 0.0), dtype=np.float32),
    )
    np.savez_compressed(out_npz_path, **out_dict, **meta)

    summary = {
        'out_npz_path': out_npz_path,
        'num_encoded': int(len(used_names)),
        'num_listed': int(len(names_all)),
        'num_missing': int(len(missing)),
        'max_tokens': int(max_tokens),
        'code_num': int(code_num),
        'avg_l1_loss': float(np.mean(l1_losses) if l1_losses else 0.0),
    }
    print('[preprocess] VQ tokens done:', summary)
    return summary
if __name__ == '__main__':
    #preprocess_humanml3d()
    #preprocess_humanml3d_texts_to_clip()
    preprocess_humanml3d_to_vq_tokens('./checkpoints/vqvae/vqvae.pt')
