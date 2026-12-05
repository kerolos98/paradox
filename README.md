# PARADOX

PARADOX is a from-scratch, approximately 3B-parameter causal language model
reference implementation. It interleaves grouped-query Transformer attention, a
Mamba-2-inspired selective state-space mixer, and a recurrent Gated DeltaNet
mixer. The code is standalone PyTorch, following the educational spirit of the
linked Qwen3 notebook without copying its implementation.

## Architecture

The default configuration has 18 layers, hidden size 3072, 48 attention heads,
12 key/value heads, SwiGLU width 12288, vocabulary size 128256, and tied input /
output embeddings. Its repeating
`("attention", "mamba2", "gated_delta_net")` pattern gives 6 layers of each
type. `PARADOXConfig.estimated_parameter_count` reports about 3.06B parameters
including the scratch vision encoder. This is a custom hybrid architecture,
not a Llama checkpoint-compatible model.

The design is a research-informed hypothesis, not a proven best architecture:

- [Mamba-2 / Structured State Space Duality](https://arxiv.org/abs/2405.21060)
  motivates the selective SSM mixer and reports competitive language modeling;
  its speedups rely on SSD algorithms and kernels that this reference code does
  not implement.
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464) reports gains over
  Mamba-2 and DeltaNet in its evaluated settings, and studies hybrid stacks.
- [Jamba](https://arxiv.org/abs/2403.19887) is evidence that Transformer/Mamba
  hybrids can work at scale, but uses a different, MoE-based design.

These papers do not establish that this exact 1:1:1 layer pattern is optimal,
nor guarantee intelligence. That requires controlled comparisons at matched
compute/data budgets and downstream evaluations. The reference recurrences
here are not identical to the papers' optimized parallel implementations.

Mamba-2 and Gated DeltaNet use explicit, token-by-token reference recurrences
to keep their state updates understandable and portable. They do not use
parallel scans, fused operators, or specialized GPU kernels, so they are not
intended for high-throughput training. The repository includes a tokenizer
trainer and a resumable script for the reduced Kaggle profile, but no
pretrained checkpoint, padding-mask support, general-purpose generation loop,
or production-scale training implementation.

## Long context

The configured maximum is **265,000 total sequence positions**, including any
image patches. Transformer blocks use a **4,096-token causal sliding window**;
Mamba-2 and Gated DeltaNet carry recurrent state across streamed chunks. This
is not full global attention: distant content must be retained through the
recurrent layers, and long-context recall has not been validated.

For inference, `model.prefill(input_ids)` processes a long prompt in chunks and
returns the final-token logits plus a `PARADOXCache`. Continue with
`model.forward_stream(next_tokens, cache=cache)`; each stream chunk is limited
to `attention_chunk_size` (128 by default). This avoids retaining all prompt
logits, but the Python reference recurrences remain very slow at 265K. Use
optimized kernels and train/evaluate at the intended context length before
relying on it.

## Vision input

Pass one RGB image per sample as `pixel_values` with shape
`(batch, 3, 224, 224)` to `model(input_ids, pixel_values=pixel_values)`. The
scratch ViT-style encoder converts it to 256 image tokens that are prepended to
the text. Image normalization and resizing must be done by the caller and
match the preprocessing used during training. This encoder has no pretrained
visual knowledge until trained on image-text data.

## Tool calls

`ToolRegistry` exposes registered tool definitions for a host application and
dispatches structured calls such as
`{"name":"lookup","arguments":{"query":"..."}}`. Only explicitly registered
Python functions can run; model output is never executed as code. The host
must serialize tool definitions into its prompt, decode the model's call,
decide when dispatch is allowed, and format the result back into the
conversation. PARADOX has no inference tokenizer or chat-generation loop, so
it must be trained on the chosen tool-call format before it can reliably
produce calls.
The published parameter schema is descriptive; each tool callback must
validate its arguments and authorization before causing side effects.

## Training scale

A 3B parameter model is not a practical from-scratch run on a typical single
Kaggle GPU. The weights alone occupy about 6.1 GB in FP16/BF16; gradients,
optimizer states, and activations require substantially more. The sequential
reference mixers also make long-sequence training slow. The
[Chinchilla scaling study](https://arxiv.org/abs/2203.15556) highlights that
model size must be matched with a large token budget; its compute-optimal
results are often summarized as roughly 20 training tokens per parameter, or
around 60B tokens for a 3B model. Treat that as a rough planning heuristic, not
a universal law.

## Usage

Install PyTorch 2.0 or later, then create a smaller configuration for
experimentation:

```python
import torch

from paradox import PARADOX, PARADOXConfig

config = PARADOXConfig(
    vocab_size=256,
    hidden_size=96,
    intermediate_size=256,
    num_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    block_types=("attention", "mamba2", "gated_delta_net"),
)
model = PARADOX(config)
tokens = torch.randint(0, config.vocab_size, (2, 32))
logits, loss = model(tokens, labels=tokens)
loss.backward()
```

Calling `model(input_ids)` returns logits with shape
`(batch, sequence, vocab_size)`. Passing same-shaped `labels` also returns the
next-token cross-entropy loss. `block_types` is a nonempty repeating pattern;
each entry must be `"attention"`, `"mamba2"`, or `"gated_delta_net"`.

## Kaggle free-GPU training

The default 3B model is a research target, not a practical free-tier training
run. `PARADOXConfig.kaggle_free()` provides a separate roughly 42M-parameter
profile with a 32K vocabulary: 8 layers, 512 hidden units, 2,048 maximum
positions, and a 512-token attention window. This text-only training pipeline
is intended for experiments and short educational runs; it does not train the
vision encoder or make a small model broadly capable.

The trainer supports one GPU directly or multiple GPUs with PyTorch
DistributedDataParallel. A TPU still requires a separate PyTorch/XLA or JAX
port; GPUs and TPUs cannot be combined in one training process.

Enable Kaggle notebook Internet to stream a 50,000-story TinyStories subset
directly; no manually attached dataset is needed. Alternatively, pass a local
`.txt`, `.jsonl`, or `.csv` text dataset to `train_tokenizer.py` and
`prepare_data.py`. In a Kaggle notebook:

```bash
git clone --branch main https://github.com/kerolos98/paradox.git /kaggle/working/paradox
cd /kaggle/working/paradox
pip install "datasets>=2.0" "tokenizers>=0.15,<1" "huggingface-hub<2"
python download_tinystories.py --output /kaggle/working/tinystories.txt --max-stories 50000
python train_tokenizer.py --input /kaggle/working/tinystories.txt --output /kaggle/working/tokenizer.json --vocab-size 32000
python prepare_data.py --input /kaggle/working/tinystories.txt --tokenizer /kaggle/working/tokenizer.json --output /kaggle/working/train.bin
torchrun --standalone --nproc_per_node=2 train.py --tokens /kaggle/working/train.bin --tokenizer /kaggle/working/tokenizer.json --output-dir /kaggle/working/paradox-run --steps 1000 --run-steps 100 --sequence-length 256 --checkpoint-every 10
```

Use the `torchrun` command when Kaggle provides two T4 GPUs; it launches one
worker per GPU. `--batch-size` is per GPU, so the default batch and gradient
accumulation process twice as many sequences per step on two GPUs. To keep the
same effective batch size as one GPU, add `--gradient-accumulation 4` (the
default is 8). Keep the GPU worker count unchanged when resuming a checkpoint.
For one GPU, run the same command with `python train.py` instead.

TinyStories is for validating the end-to-end pipeline and produces a
story-focused model, not a general-purpose assistant. Review the dataset's
terms before redistributing its data or a trained checkpoint.

`train.py` checkpoints model, optimizer, scheduler, gradient-scaler and RNG
state, plus the token cursor and hashes of the token data and tokenizer. It
writes the checkpoint atomically every 10 steps by default. To continue next
month, save `checkpoint.pt`, `train.bin` with its `.json` manifest, and
`tokenizer.json` as a Kaggle output dataset; attach that same dataset in the
next session and pass `--resume /kaggle/input/previous-run/checkpoint.pt`.
Keep the tokenizer/data identical and use the same training arguments,
including the final `--steps` target; `--run-steps` can change each session.
The trainer always checkpoints at the end of a requested session segment.
Tune `--checkpoint-every` so an unplanned Kaggle interruption does not lose
too much work.

Register tools explicitly in the host:

```python
from paradox import ToolRegistry

tools = ToolRegistry()
tools.register(
    "lookup",
    lookup_function,
    "Look up a record by query.",
    {"type": "object", "properties": {"query": {"type": "string"}}},
)
tool_definitions_for_prompt = tools.definitions
result = tools.dispatch('{"name":"lookup","arguments":{"query":"example"}}')
```

The default 3B-scale configuration is intentionally large; use the reduced
profile for free-tier experiments. Run the tests with `python -m pytest`.
