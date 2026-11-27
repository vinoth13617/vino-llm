
from pathlib import Path
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "dataset" / "vino_tokenizer_sample.txt"
OUTPUT_PREFIX = ROOT / "tokenizer" / "vino_tokenizer"

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Training corpus not found: {INPUT_FILE}")

print("Starting VinoLLM tokenizer training...")

spm.SentencePieceTrainer.train(
    input=str(INPUT_FILE),
    model_prefix=str(OUTPUT_PREFIX),
    model_type="bpe",
    vocab_size=256,
    character_coverage=1.0,
    pad_id=3,
    unk_id=0,
    bos_id=1,
    eos_id=2,
    pad_piece="[PAD]",
    unk_piece="[UNK]",
    bos_piece="[BOS]",
    eos_piece="[EOS]",
    normalization_rule_name="identity",
    remove_extra_whitespaces=False,
    add_dummy_prefix=False,
    hard_vocab_limit=False
)

print("Tokenizer training completed!")
print("Model:", OUTPUT_PREFIX.with_suffix(".model"))
print("Vocabulary:", OUTPUT_PREFIX.with_suffix(".vocab"))

tokenizer = spm.SentencePieceProcessor(
    model_file=str(OUTPUT_PREFIX.with_suffix(".model"))
)

sample = 'function greet(name) { return "Hello " + name; }'

tokens = tokenizer.encode(sample, out_type=str)
token_ids = tokenizer.encode(sample, out_type=int)
decoded = tokenizer.decode(token_ids)

print("\nOriginal text:")
print(sample)

print("\nTokens:")
print(tokens)

print("\nToken IDs:")
print(token_ids)

print("\nDecoded text:")
print(decoded)
