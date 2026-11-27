
import torch.nn as nn

from model.attention import CausalSelfAttention


class FeedForward(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                config.embedding_dim,
                4 * config.embedding_dim
            ),
            nn.GELU(),
            nn.Linear(
                4 * config.embedding_dim,
                config.embedding_dim
            ),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.layer_norm_1 = nn.LayerNorm(
            config.embedding_dim
        )

        self.attention = CausalSelfAttention(config)

        self.layer_norm_2 = nn.LayerNorm(
            config.embedding_dim
        )

        self.feed_forward = FeedForward(config)

    def forward(self, x):

        # Attention with residual connection
        x = x + self.attention(
            self.layer_norm_1(x)
        )

        # Feed-forward with residual connection
        x = x + self.feed_forward(
            self.layer_norm_2(x)
        )

        return x
