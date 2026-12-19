"""
=============================================================================
Lightweight BERT Classifier (Fed-CALiBER Architecture)
Paper Reference : Fed-CALiBER: Federated Lightweight BERT Intrusion Detection
                  on CAN Bus Protocol in Autonomous Vehicle (IEEE Access 2025)
Project         : Federated Continual Learning for IDS in IoV
=============================================================================

Architecture Specifications (Fed-CALiBER Section IV-A, Pages 6-7):
  - Number of Transformer Encoder Layers: L = 4
  - Hidden Dimension (d_model)          : 256
  - Number of Attention Heads (H)       : 4 (d_k = 256 / 4 = 64)
  - Feed-Forward Intermediate Size (d_ff): 1024
  - Activation Function                 : GELU
  - Pooling Mechanism                   : [CLS] token representation
  - Latent Representation Dimension     : d = 128 (Canonical Benchmark Interface)
  - Output Interface                    : tuple(logits, z) for seamless FL compatibility
=============================================================================
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightBERT(nn.Module):
    """
    Lightweight BERT Transformer Encoder for IoV Intrusion Detection.
    Strictly adheres to the Fed-CALiBER architectural specifications:
      4 Transformer encoder layers, d_model=256, 4 heads, d_ff=1024, GELU activations.
    Standardized to interface with DACN canonical benchmark (latent_dim=128).
    """

    def __init__(
        self,
        window_size: int = 16,
        n_features: int = 8,
        n_classes: int = 6,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 1024,
        n_layers: int = 4,
        latent_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window_size = window_size
        self.n_features = n_features
        self.n_classes = n_classes
        self.d_model = d_model
        self.latent_dim = latent_dim

        # 1. Continuous Input Frame Projection to d_model embedding space
        self.input_projection = nn.Linear(n_features, d_model)

        # 2. Learnable [CLS] Token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # 3. Learnable Positional Embeddings for (window_size + 1) positions
        self.pos_embedding = nn.Parameter(torch.zeros(1, window_size + 1, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        self.emb_dropout = nn.Dropout(dropout)

        # 4. 4-Layer Transformer Encoder Stack
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )

        # 5. Projection to Canonical Latent Space (d = 128)
        self.encoder = nn.Sequential(
            nn.Linear(d_model, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 6. Classification Head (128 -> n_classes)
        self.head = nn.Linear(latent_dim, n_classes)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts both intermediate Transformer encoder output (cls_rep) and projected latent (z).
        Required for multi-level feature distillation (e.g., FedCD).
        Input : (B, window_size, n_features)
        Output: tuple(cls_rep, z) where cls_rep is (B, d_model=256) and z is (B, latent_dim=128)
        """
        B, W, D = x.shape

        # Linear projection of input temporal frames: (B, W, d_model)
        x_proj = self.input_projection(x)

        # Prepend [CLS] token: (B, W + 1, d_model)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_seq = torch.cat([cls_tokens, x_proj], dim=1)

        # Add positional embeddings
        x_seq = x_seq + self.pos_embedding[:, : W + 1, :]
        x_seq = self.emb_dropout(x_seq)

        # Transformer Encoder pass
        enc_out = self.transformer_encoder(x_seq)

        # Extract [CLS] representation at index 0: (B, d_model)
        cls_rep = enc_out[:, 0, :]

        # Project to standardized latent dimension: (B, latent_dim=128)
        z = self.encoder(cls_rep)
        return cls_rep, z

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts the standardized 128-dimensional latent embedding vector z.
        Input : (B, window_size, n_features)
        Output: (B, latent_dim=128)
        """
        _, z = self.forward_features(x)
        return z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both classification logits and latent representation.
        Input : (B, window_size, n_features)
        Output: (logits, z) where logits is (B, n_classes) and z is (B, latent_dim)
        """
        _, z = self.forward_features(x)
        logits = self.head(z)
        return logits, z


# Standard Alias for benchmark consistency
StandardLightweightBERT = LightweightBERT
