
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class VinoConfig:
    vocab_size: int = 256
    context_length: int = 512
    embedding_dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1

    @classmethod
    def from_json(cls, config_path):
        path = Path(config_path)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        fields = cls.__dataclass_fields__.keys()

        config_values = {
            key: data[key]
            for key in fields
            if key in data
        }

        config = cls(**config_values)

        if config.embedding_dim % config.num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by attention heads"
            )

        return config
