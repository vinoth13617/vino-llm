
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()

        assert config.embedding_dim % config.num_heads == 0

        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads
        self.embedding_dim = config.embedding_dim

        self.qkv = nn.Linear(
            config.embedding_dim,
            3 * config.embedding_dim
        )

        self.projection = nn.Linear(
            config.embedding_dim,
            config.embedding_dim
        )

        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)

        causal_mask = torch.tril(
            torch.ones(
                config.context_length,
                config.context_length,
                dtype=torch.bool
            )
        )

        self.register_buffer(
            "causal_mask",
            causal_mask.view(
                1, 1,
                config.context_length,
                config.context_length
            ),
            persistent=False
        )

    def forward(self, x):

        batch_size, sequence_length, channels = x.shape

        qkv = self.qkv(x)

        query, key, value = qkv.split(
            self.embedding_dim,
            dim=2
        )

        query = query.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        key = key.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        value = value.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        scores = (
            query @ key.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        mask = self.causal_mask[
            :, :, :sequence_length, :sequence_length
        ]

        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min
        )

        attention_weights = F.softmax(
            scores,
            dim=-1
        )

        attention_weights = self.attention_dropout(
            attention_weights
        )

        output = attention_weights @ value

        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            sequence_length,
            self.embedding_dim
        )

        output = self.projection(output)

        return self.residual_dropout(output)
