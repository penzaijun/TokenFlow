from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    """Positional encoding."""

    def __init__(self, num_hiddens, dropout=0., max_len=1000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        # Create a long enough P
        self.P = torch.zeros((1, max_len, num_hiddens))
        X = torch.arange(max_len, dtype=torch.float32).reshape(
            -1, 1) / torch.pow(10000, torch.arange(
            0, num_hiddens, 2, dtype=torch.float32) / num_hiddens)
        self.P[:, :, 0::2] = torch.sin(X)
        self.P[:, :, 1::2] = torch.cos(X)

    def forward(self, X):
        X = X + self.P[:, :X.shape[1], :].to(X.device)
        return self.dropout(X)

class TimeEmb(nn.Module):
    """
    https://github.com/huggingface/diffusers/blob/v0.11.0/src/diffusers/models/embeddings.py
    """

    def __init__(self, embed_dim, max_positions=2056):
        super().__init__()
        self.embedding_dim = embed_dim
        self.max_positions = max_positions

    def forward(self, timesteps, seq_len):
        # t: [B], mask: B,L
        # emb: B,L,D
        timesteps = timesteps * self.max_positions  # can be fractional
        half_dim = self.embedding_dim // 2
        emb = math.log(self.max_positions) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
        emb = timesteps.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.embedding_dim % 2 == 1:  # zero pad
            emb = F.pad(emb, (0, 1), mode='constant')
        return emb[:, None, :].repeat(1, seq_len, 1)

class TokenFlowModel(nn.Module):

    def __init__(
        self,
        num_tokens: int = 784,
        vocab_size: int = 11,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 256,
        time_embed_dim: int = 128,
        dropout: float = 0,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.time_embed_dim=time_embed_dim
        self.pos_encoder = PositionalEncoding(d_model)
        self.time_encoder = TimeEmb(d_model)
        self.feat_mixer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

        self.token_emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_emb = None  # created on first forward to match device

        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, vocab_size)
        )

    def forward(self, x_in: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x_in: (B, N) token indices sampled at time t
        t: (B,) in [0,1]
        returns v: (B, N, C)
        """
        B, N = x_in.shape
        assert N == self.num_tokens

        h = self.token_emb(x_in)  # (B, N, d)
        
        h = self.pos_encoder(h)
        emb_t=self.time_encoder(t, x_in.size(1))
        h = self.feat_mixer(torch.cat([h, emb_t], dim=-1))

        h = self.encoder(h)
        v = self.out_proj(h)
        return v

class ConditionalTokenFlowModel(nn.Module):

    def __init__(
        self,
        num_tokens: int = 784,         
        vocab_size: int = 11,          
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 256,
        time_embed_dim: int = 128,
        dropout: float = 0,

        cond_vocab_size: int = 10,    
        cond_len: int = 4,             
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.cond_len = cond_len
        self.time_embed_dim=time_embed_dim
        
        self.pos_encoder = PositionalEncoding(d_model)
        self.time_encoder = TimeEmb(d_model)
        self.feat_mixer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

        self.token_emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.label_emb = nn.Embedding(num_embeddings=cond_vocab_size, embedding_dim=d_model)
        self.cond_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * cond_len),
            nn.SiLU(),
            nn.Linear(d_model * cond_len, d_model * cond_len),
        )

        self.cond_pos_emb = nn.Parameter(torch.zeros(cond_len, d_model))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.pos_emb = None

        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, vocab_size)
        )

    def forward(self, x_in: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        x_in: (B, N)   tokens
        t:    (B,)    time
        y:    (B,)    condition
        return: v (B, N, K)
        """
        B, N = x_in.shape
        assert N == self.num_tokens

        h = self.token_emb(x_in)  # (B, N, d)

        h = self.pos_encoder(h)
        emb_t=self.time_encoder(t, x_in.size(1))
        h = self.feat_mixer(torch.cat([h, emb_t], dim=-1))
        # t_emb = sinusoidal_time_embedding(t, dim=self.time_embed_dim)  # (B, d)
        # t_emb = self.time_mlp(t_emb)                                   # (B, d)
        # h = h + t_emb[:, None, :]                                      # (B, N, d)

        # if (self.pos_emb is None) or (self.pos_emb.device != h.device):
        #     self.pos_emb = sinusoidal_position_embedding(self.num_tokens, self.d_model, h.device)  # (N, d)
        # h = h + self.pos_emb[None, :, :]                         # (B, N, d)

        # label
        y_emb = self.label_emb(y)                                # (B, d)
        mem = self.cond_mlp(y_emb)                               # (B, cond_len*d)
        mem = mem.view(B, self.cond_len, self.d_model)           # (B, cond_len, d)
        mem = mem + self.cond_pos_emb[None, :, :]                # (B, cond_len, d)

        h_dec = self.decoder(tgt=h, memory=mem)                  # (B, N, d)

        v = self.out_proj(h_dec)                                 # (B, N, K)
        return v


class ConditionalTokenFlowVecCond(nn.Module):
    """
    Conditional TokenFlow with continuous vector condition (e.g., CLIP text embeddings).

    Args:
        num_tokens: sequence length N
        vocab_size: number of classes including the special 0 class (K+1)
        d_model, nhead, num_layers, dim_feedforward, time_embed_dim, dropout: transformer hyperparams
        cond_dim: dimension of the conditioning vector
        cond_len: number of conditioning memory tokens
    """

    def __init__(
        self,
        num_tokens: int,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 512,
        time_embed_dim: int = 256,
        dropout: float = 0.0,
        cond_dim: int = 512,
        cond_len: int = 4,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.cond_len = cond_len

        self.pos_encoder = PositionalEncoding(d_model)
        self.time_encoder = TimeEmb(d_model)
        self.feat_mixer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        self.token_emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

        # Project continuous condition to d_model, then expand to cond_len memory tokens
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cond_expander = nn.Sequential(
            nn.Linear(d_model, d_model * cond_len),
            nn.SiLU(),
            nn.Linear(d_model * cond_len, d_model * cond_len),
        )
        self.cond_pos_emb = nn.Parameter(torch.zeros(cond_len, d_model))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, vocab_size),
        )

    def forward(self, x_in: torch.Tensor, t: torch.Tensor, y_vec: torch.Tensor) -> torch.Tensor:
        """
        x_in: (B, N) token indices at time t
        t:    (B,)   time scalar in [0,1]
        y_vec:(B, D) continuous condition vector (e.g., CLIP)
        returns: logits (B, N, K)
        """
        B, N = x_in.shape
        assert N == self.num_tokens

        h = self.token_emb(x_in)  # (B, N, d)
        h = self.pos_encoder(h)
        emb_t = self.time_encoder(t, x_in.size(1))
        h = self.feat_mixer(torch.cat([h, emb_t], dim=-1))

        # condition memory
        y_proj = self.cond_proj(y_vec)                  # (B, d)
        mem = self.cond_expander(y_proj)                # (B, d*cond_len)
        mem = mem.view(B, self.cond_len, self.d_model)  # (B, Lc, d)
        mem = mem + self.cond_pos_emb[None, :, :]

        h_dec = self.decoder(tgt=h, memory=mem)
        v = self.out_proj(h_dec)
        return v
