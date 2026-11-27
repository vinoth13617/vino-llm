
import torch

from model.config import VinoConfig
from model.model import VinoLLM


def main():

    print("Starting VinoLLM Transformer test...")

    config = VinoConfig.from_json(
        "configs/base_config.json"
    )

    model = VinoLLM(config)

    # Create a dummy batch of token IDs
    batch_size = 2
    sequence_length = 16

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (batch_size, sequence_length)
    )

    # Forward pass
    logits = model(input_ids)

    print("\nModel configuration:")
    print(config)

    print("\nInput shape:")
    print(input_ids.shape)

    print("\nOutput logits shape:")
    print(logits.shape)

    # Verify next-token prediction loss
    targets = torch.randint(
        0,
        config.vocab_size,
        (batch_size, sequence_length)
    )

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, config.vocab_size),
        targets.reshape(-1)
    )

    print("\nTest loss:")
    print(loss.item())

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nTotal model parameters:")
    print(f"{total_parameters:,}")

    print("\nVinoLLM Transformer test completed!")


if __name__ == "__main__":
    main()
