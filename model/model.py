
import torch
import torch.nn as nn

from model.transformer import TransformerBlock


class VinoLLM(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim
        )

        self.position_embedding = nn.Embedding(
            config.context_length,
            config.embedding_dim
        )

        self.embedding_dropout = nn.Dropout(
            config.dropout
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        self.final_layer_norm = nn.LayerNorm(
            config.embedding_dim
        )

        self.language_model_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

        # Share input embedding and output projection weights
        self.language_model_head.weight = (
            self.token_embedding.weight
        )

        self.apply(self._initialize_weights)

    def _initialize_weights(self, module):

        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, input_ids):

        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.config.context_length:
            raise ValueError(
                "Input exceeds maximum context length"
            )

        positions = torch.arange(
            sequence_length,
            device=input_ids.device
        )

        token_embeddings = self.token_embedding(input_ids)

        position_embeddings = self.position_embedding(positions)

        x = token_embeddings + position_embeddings

        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_layer_norm(x)

        logits = self.language_model_head(x)

        return logits
