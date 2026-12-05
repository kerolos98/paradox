"""PARADOX: a Llama-scale hybrid language model reference implementation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


BlockType = Literal["attention", "mamba2", "gated_delta_net"]
ToolCallable = Callable[..., Any]


@dataclass
class AttentionCache:
    key: Tensor
    value: Tensor


@dataclass
class Mamba2Cache:
    conv_buffer: Tensor
    ssm_state: Tensor


@dataclass
class GatedDeltaNetCache:
    state: Tensor


MixerCache = AttentionCache | Mamba2Cache | GatedDeltaNetCache | None


@dataclass
class PARADOXCache:
    layer_states: list[MixerCache]
    position: int
    batch_size: int


class ToolRegistry:
    """Dispatch structured tool calls only to explicitly registered functions."""

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolCallable, str, dict[str, Any]]] = {}

    def register(
        self,
        name: str,
        function: ToolCallable,
        description: str,
        parameters: dict[str, Any],
    ) -> None:
        if not name or not all(char.isalnum() or char in "_-" for char in name):
            raise ValueError("tool names may contain only letters, digits, '_' and '-'")
        if name in self._tools:
            raise ValueError(f"tool {name!r} is already registered")
        if not callable(function):
            raise TypeError("registered tool must be callable")
        if not isinstance(parameters, dict):
            raise TypeError("tool parameters must be a JSON-schema object")
        self._tools[name] = (function, description, parameters)

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [
            {"name": name, "description": description, "parameters": parameters}
            for name, (_, description, parameters) in self._tools.items()
        ]

    def dispatch(self, call: str | Mapping[str, Any]) -> Any:
        if isinstance(call, str):
            call = json.loads(call)
        if not isinstance(call, Mapping):
            raise TypeError("tool call must be a JSON object or JSON string")
        name = call.get("name")
        arguments = call.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, Mapping):
            raise ValueError("tool call requires a string name and object arguments")
        if name not in self._tools:
            raise KeyError(f"tool {name!r} is not registered")
        function = self._tools[name][0]
        return function(**dict(arguments))


@dataclass
class PARADOXConfig:
    """Model dimensions and cyclic mixer pattern for PARADOX."""

    vocab_size: int = 128_256
    hidden_size: int = 3_072
    intermediate_size: int = 12_288
    num_layers: int = 18
    num_attention_heads: int = 48
    num_key_value_heads: int = 12
    max_position_embeddings: int = 265_000
    attention_window_size: int = 4_096
    attention_chunk_size: int = 128
    block_types: tuple[BlockType, ...] = (
        "attention",
        "mamba2",
        "gated_delta_net",
    )
    mamba_state_size: int = 64
    mamba_conv_kernel: int = 4
    tie_word_embeddings: bool = True
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    vision_image_size: int = 224
    vision_patch_size: int = 14
    vision_hidden_size: int = 768
    vision_num_layers: int = 4
    vision_num_heads: int = 12

    @classmethod
    def kaggle_free(cls, vocab_size: int = 32_000) -> PARADOXConfig:
        """A reduced text-training profile for free-tier accelerator experiments."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=512,
            intermediate_size=1_376,
            num_layers=8,
            num_attention_heads=8,
            num_key_value_heads=2,
            max_position_embeddings=2_048,
            attention_window_size=512,
            attention_chunk_size=32,
            mamba_state_size=32,
            vision_hidden_size=256,
            vision_num_layers=2,
            vision_num_heads=4,
        )

    def __post_init__(self) -> None:
        self.block_types = tuple(self.block_types)
        if self.vocab_size <= 0 or self.hidden_size <= 0:
            raise ValueError("vocab_size and hidden_size must be positive")
        if self.intermediate_size <= 0 or self.num_layers <= 0:
            raise ValueError("intermediate_size and num_layers must be positive")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("attention head counts must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.max_position_embeddings <= 0 or self.attention_window_size <= 0:
            raise ValueError("context and attention window sizes must be positive")
        if self.attention_chunk_size <= 0:
            raise ValueError("attention_chunk_size must be positive")
        if self.mamba_state_size <= 0 or self.mamba_conv_kernel <= 0:
            raise ValueError("Mamba state size and convolution kernel must be positive")
        if not self.block_types:
            raise ValueError("block_types cannot be empty")
        allowed = {"attention", "mamba2", "gated_delta_net"}
        invalid = set(self.block_types) - allowed
        if invalid:
            raise ValueError(f"unsupported block type(s): {', '.join(sorted(invalid))}")
        if self.rope_theta <= 0 or self.rms_norm_eps <= 0:
            raise ValueError("rope_theta and rms_norm_eps must be positive")
        if (
            self.vision_image_size <= 0
            or self.vision_patch_size <= 0
            or self.vision_image_size % self.vision_patch_size
        ):
            raise ValueError("vision_image_size must be divisible by vision_patch_size")
        if (
            self.vision_hidden_size <= 0
            or self.vision_num_layers <= 0
            or self.vision_num_heads <= 0
            or self.vision_hidden_size % self.vision_num_heads
        ):
            raise ValueError("invalid vision encoder dimensions")

    def layer_type(self, layer_index: int) -> BlockType:
        """Return the mixer type assigned by repeating ``block_types``."""
        return self.block_types[layer_index % len(self.block_types)]

    @property
    def estimated_parameter_count(self) -> int:
        """Return the exact parameter count implied by this model configuration."""
        hidden_size = self.hidden_size
        head_dim = hidden_size // self.num_attention_heads
        key_value_size = self.num_key_value_heads * head_dim
        norm_and_mlp = 2 * hidden_size + 3 * hidden_size * self.intermediate_size
        attention = 2 * hidden_size * hidden_size + 2 * hidden_size * key_value_size
        mamba2 = (
            hidden_size * (2 * hidden_size + 2 * self.mamba_state_size + self.num_attention_heads)
            + hidden_size * self.mamba_conv_kernel
            + hidden_size
            + 3 * self.num_attention_heads
            + hidden_size * hidden_size
        )
        gated_delta_net = (
            hidden_size * (4 * hidden_size + 2 * self.num_attention_heads)
            + self.num_attention_heads
            + hidden_size * hidden_size
        )
        mixer_parameters = {
            "attention": attention,
            "mamba2": mamba2,
            "gated_delta_net": gated_delta_net,
        }
        total = hidden_size + self.vocab_size * hidden_size
        if not self.tie_word_embeddings:
            total += self.vocab_size * hidden_size
        total += self.num_layers * norm_and_mlp
        total += sum(
            mixer_parameters[self.layer_type(index)]
            for index in range(self.num_layers)
        )
        vision_dim = self.vision_hidden_size
        patch_count = (self.vision_image_size // self.vision_patch_size) ** 2
        total += (
            3 * vision_dim * self.vision_patch_size**2
            + vision_dim
            + patch_count * vision_dim
            + self.vision_num_layers * (12 * vision_dim**2 + 13 * vision_dim)
            + 2 * vision_dim
            + vision_dim * hidden_size
            + hidden_size
        )
        return total


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(input_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("rotary attention head dimension must be even")
        inv_freq = 1.0 / (
            theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: Tensor, position_offset: int = 0) -> Tensor:
        seq_len = x.size(-2)
        positions = torch.arange(
            position_offset,
            position_offset + seq_len,
            device=x.device,
            dtype=torch.float32,
        )
        angles = torch.outer(positions, self.inv_freq.to(device=x.device))
        angles = torch.cat((angles, angles), dim=-1)
        cos = angles.cos().to(dtype=x.dtype)[None, None, :, :]
        sin = angles.sin().to(dtype=x.dtype)[None, None, :, :]
        first, second = x.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        return x * cos + rotated * sin


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: PARADOXConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )
        self.rotary = RotaryEmbedding(self.head_dim, config.rope_theta)
        self.window_size = config.attention_window_size
        self.query_chunk_size = config.attention_chunk_size

    def forward_stream(
        self,
        x: Tensor,
        cache: AttentionCache | None,
        position: int,
    ) -> tuple[Tensor, AttentionCache]:
        batch, seq_len, _ = x.shape
        query = self.q_proj(x).view(
            batch, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key = self.k_proj(x).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value = self.v_proj(x).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        query = self.rotary(query, position)
        key = self.rotary(key, position)
        groups = self.num_heads // self.num_key_value_heads
        if cache is None:
            past_key = key[:, :, :0]
            past_value = value[:, :, :0]
            past_length = 0
        else:
            past_key = cache.key
            past_value = cache.value
            past_length = past_key.size(2)
        all_key = torch.cat((past_key, key), dim=2)
        all_value = torch.cat((past_value, value), dim=2)
        all_key = all_key.repeat_interleave(groups, dim=1)
        all_value = all_value.repeat_interleave(groups, dim=1)
        key_positions = torch.arange(
            position - past_length,
            position + seq_len,
            device=x.device,
        )
        outputs = []
        for start in range(0, seq_len, self.query_chunk_size):
            end = min(start + self.query_chunk_size, seq_len)
            query_positions = torch.arange(
                position + start, position + end, device=x.device
            )
            allowed = (
                (key_positions[None, :] <= query_positions[:, None])
                & (key_positions[None, :] > query_positions[:, None] - self.window_size)
            )
            attended_chunk = F.scaled_dot_product_attention(
                query[:, :, start:end],
                all_key,
                all_value,
                attn_mask=allowed[None, None, :, :],
            )
            outputs.append(attended_chunk)
        attended = torch.cat(outputs, dim=2)
        attended = attended.transpose(1, 2).contiguous().view(
            batch, seq_len, self.num_heads * self.head_dim
        )
        keep = max(0, self.window_size - 1)
        next_cache = AttentionCache(
            key[:, :, -keep:] if keep else key[:, :, :0],
            value[:, :, -keep:] if keep else value[:, :, :0],
        )
        if past_length:
            combined_key = torch.cat((past_key, key), dim=2)
            combined_value = torch.cat((past_value, value), dim=2)
            next_cache = AttentionCache(
                combined_key[:, :, -keep:] if keep else combined_key[:, :, :0],
                combined_value[:, :, -keep:] if keep else combined_value[:, :, :0],
            )
        return self.o_proj(attended), next_cache

    def forward(self, x: Tensor) -> Tensor:
        output, _ = self.forward_stream(x, None, 0)
        return output


class SwiGLU(nn.Module):
    def __init__(self, config: PARADOXConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Mamba2Mixer(nn.Module):
    """A transparent, token-by-token selective state-space reference mixer."""

    def __init__(self, config: PARADOXConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.state_size = config.mamba_state_size
        self.conv_kernel = config.mamba_conv_kernel
        projected_size = (
            2 * self.hidden_size + 2 * self.state_size + self.num_heads
        )
        self.in_proj = nn.Linear(config.hidden_size, projected_size, bias=False)
        self.conv_weight = nn.Parameter(
            torch.ones(self.hidden_size, 1, self.conv_kernel) / self.conv_kernel
        )
        self.conv_bias = nn.Parameter(torch.zeros(self.hidden_size))
        self.dt_bias = nn.Parameter(torch.full((self.num_heads,), -2.0))
        self.A_log = nn.Parameter(torch.zeros(self.num_heads))
        self.D = nn.Parameter(torch.ones(self.num_heads))
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward_stream(
        self, x: Tensor, cache: Mamba2Cache | None
    ) -> tuple[Tensor, Mamba2Cache]:
        batch, seq_len, _ = x.shape
        x_part, gate, b_vector, c_vector, dt = torch.split(
            self.in_proj(x),
            (
                self.hidden_size,
                self.hidden_size,
                self.state_size,
                self.state_size,
                self.num_heads,
            ),
            dim=-1,
        )

        x_channels = x_part.transpose(1, 2)
        if cache is None:
            conv_buffer = x_channels.new_zeros(
                batch, self.hidden_size, self.conv_kernel - 1
            )
            state = x.new_zeros(
                batch,
                self.num_heads,
                self.head_dim,
                self.state_size,
                dtype=(
                    torch.float32
                    if x.dtype in (torch.float16, torch.bfloat16)
                    else x.dtype
                ),
            )
        else:
            conv_buffer = cache.conv_buffer
            state = cache.ssm_state
        conv_input = torch.cat((conv_buffer, x_channels), dim=-1)
        x_channels = F.conv1d(
            conv_input,
            self.conv_weight,
            self.conv_bias,
            groups=self.hidden_size,
        )
        if self.conv_kernel > 1:
            conv_buffer = conv_input[:, :, -(self.conv_kernel - 1) :]
        x_part = F.silu(x_channels.transpose(1, 2))
        x_heads = x_part.view(batch, seq_len, self.num_heads, self.head_dim)

        work_dtype = (
            torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        )
        x_heads = x_heads.to(work_dtype)
        b_vector = b_vector.to(work_dtype)
        c_vector = c_vector.to(work_dtype)
        dt = F.softplus(dt.to(work_dtype) + self.dt_bias.to(work_dtype))
        decay_rate = -torch.exp(self.A_log.to(work_dtype))
        skip = self.D.to(work_dtype)
        outputs = []
        for index in range(seq_len):
            dt_t = dt[:, index]
            decay = torch.exp(
                dt_t[:, :, None, None] * decay_rate[None, :, None, None]
            )
            b_t = b_vector[:, index]
            c_t = c_vector[:, index]
            x_t = x_heads[:, index]
            state = (
                state * decay
                + x_t.unsqueeze(-1)
                * (dt_t.unsqueeze(-1) * b_t.unsqueeze(1)).unsqueeze(-2)
            )
            y_t = (state * c_t[:, None, None, :]).sum(dim=-1)
            outputs.append(y_t + skip[None, :, None] * x_t)

        mixed = torch.stack(outputs, dim=1).reshape(batch, seq_len, self.hidden_size)
        mixed = mixed.to(x.dtype) * F.silu(gate)
        return self.out_proj(mixed), Mamba2Cache(conv_buffer, state)

    def forward(self, x: Tensor) -> Tensor:
        output, _ = self.forward_stream(x, None)
        return output


class GatedDeltaNetMixer(nn.Module):
    """A readable recurrent gated-delta-rule sequence mixer."""

    def __init__(self, config: PARADOXConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        projected_size = 4 * self.hidden_size + 2 * self.num_heads
        self.in_proj = nn.Linear(config.hidden_size, projected_size, bias=False)
        self.decay_log = nn.Parameter(torch.full((self.num_heads,), -4.0))
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward_stream(
        self, x: Tensor, cache: GatedDeltaNetCache | None
    ) -> tuple[Tensor, GatedDeltaNetCache]:
        batch, seq_len, _ = x.shape
        q, k, v, gate, beta, decay_input = torch.split(
            self.in_proj(x),
            (
                self.hidden_size,
                self.hidden_size,
                self.hidden_size,
                self.hidden_size,
                self.num_heads,
                self.num_heads,
            ),
            dim=-1,
        )

        def as_heads(tensor: Tensor) -> Tensor:
            return tensor.view(
                batch, seq_len, self.num_heads, self.head_dim
            ).transpose(1, 2)

        q = F.normalize(as_heads(q).float(), dim=-1, eps=1e-6)
        k = F.normalize(as_heads(k).float(), dim=-1, eps=1e-6)
        v = as_heads(v).float()
        beta = beta.float().sigmoid().transpose(1, 2)
        decay_rate = self.decay_log.float().exp()[None, :, None]
        decay_input = F.softplus(decay_input.float().transpose(1, 2))
        gate = as_heads(gate).transpose(1, 2).reshape(
            batch, seq_len, self.hidden_size
        )
        state = (
            x.new_zeros(
                batch,
                self.num_heads,
                self.head_dim,
                self.head_dim,
                dtype=torch.float32,
            )
            if cache is None
            else cache.state
        )
        outputs = []
        for index in range(seq_len):
            q_t = q[:, :, index]
            k_t = k[:, :, index]
            v_t = v[:, :, index]
            decay = torch.exp(-decay_rate * decay_input[:, :, index, None])
            state = state * decay.unsqueeze(-1)
            prediction = torch.einsum("bhij,bhj->bhi", state, k_t)
            delta = beta[:, :, index, None] * (v_t - prediction)
            state = state + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
            outputs.append(torch.einsum("bhij,bhj->bhi", state, q_t))

        mixed = torch.stack(outputs, dim=2).transpose(1, 2).reshape(
            batch, seq_len, self.hidden_size
        )
        mixed = mixed.to(x.dtype) * F.silu(gate)
        return self.out_proj(mixed), GatedDeltaNetCache(state)

    def forward(self, x: Tensor) -> Tensor:
        output, _ = self.forward_stream(x, None)
        return output


class VisionEncoder(nn.Module):
    """Train-from-scratch ViT-style image encoder that emits language-width tokens."""

    def __init__(self, config: PARADOXConfig) -> None:
        super().__init__()
        vision_dim = config.vision_hidden_size
        grid_size = config.vision_image_size // config.vision_patch_size
        self.image_size = config.vision_image_size
        self.patch_embed = nn.Conv2d(
            3,
            vision_dim,
            kernel_size=config.vision_patch_size,
            stride=config.vision_patch_size,
        )
        self.position_embedding = nn.Parameter(
            torch.randn(1, grid_size * grid_size, vision_dim) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=vision_dim,
            nhead=config.vision_num_heads,
            dim_feedforward=4 * vision_dim,
            batch_first=True,
            norm_first=True,
            activation="gelu",
            dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.vision_num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(vision_dim)
        self.projection = nn.Linear(vision_dim, config.hidden_size)

    @property
    def num_patches(self) -> int:
        return self.position_embedding.size(1)

    def forward(self, pixel_values: Tensor) -> Tensor:
        if pixel_values.ndim != 4 or pixel_values.size(1) != 3:
            raise ValueError("pixel_values must have shape (batch, 3, height, width)")
        if pixel_values.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"pixel_values must be resized to {self.image_size} x {self.image_size}"
            )
        if not pixel_values.is_floating_point():
            raise TypeError("pixel_values must be a floating-point tensor")
        patches = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        patches = patches + self.position_embedding.to(dtype=patches.dtype)
        return self.projection(self.norm(self.encoder(patches)))


class PARADOXBlock(nn.Module):
    def __init__(self, config: PARADOXConfig, block_type: BlockType) -> None:
        super().__init__()
        mixers: dict[str, type[nn.Module]] = {
            "attention": GroupedQueryAttention,
            "mamba2": Mamba2Mixer,
            "gated_delta_net": GatedDeltaNetMixer,
        }
        self.block_type = block_type
        self.input_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mixer = mixers[block_type](config)
        self.post_attention_norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.mlp = SwiGLU(config)

    def forward_stream(
        self, x: Tensor, cache: MixerCache, position: int
    ) -> tuple[Tensor, MixerCache]:
        normalized = self.input_norm(x)
        if self.block_type == "attention":
            mixed, next_cache = self.mixer.forward_stream(
                normalized, cache, position
            )
        else:
            mixed, next_cache = self.mixer.forward_stream(normalized, cache)
        x = x + mixed
        return x + self.mlp(self.post_attention_norm(x)), next_cache

    def forward(self, x: Tensor) -> Tensor:
        output, _ = self.forward_stream(x, None, 0)
        return output


class PARADOX(nn.Module):
    """Causal language model with a repeating attention/Mamba-2/DeltaNet stack."""

    def __init__(self, config: PARADOXConfig | None = None) -> None:
        super().__init__()
        self.config = config or PARADOXConfig()
        self.vision_encoder = VisionEncoder(self.config)
        self.embed_tokens = nn.Embedding(
            self.config.vocab_size, self.config.hidden_size
        )
        self.layers = nn.ModuleList(
            PARADOXBlock(self.config, self.config.layer_type(index))
            for index in range(self.config.num_layers)
        )
        self.norm = RMSNorm(
            self.config.hidden_size, self.config.rms_norm_eps
        )
        self.lm_head = nn.Linear(
            self.config.hidden_size, self.config.vocab_size, bias=False
        )
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        initialized_weights: set[int] = set()
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                weight_id = id(module.weight)
                if weight_id not in initialized_weights:
                    self._init_weights(module)
                    initialized_weights.add(weight_id)

    def create_cache(self, batch_size: int) -> PARADOXCache:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        return PARADOXCache(
            layer_states=[None] * self.config.num_layers,
            position=0,
            batch_size=batch_size,
        )

    def forward_stream(
        self,
        input_ids: Tensor,
        cache: PARADOXCache | None = None,
        pixel_values: Tensor | None = None,
    ) -> tuple[Tensor, PARADOXCache]:
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a nonempty (batch, sequence) tensor")
        if input_ids.size(1) > self.config.attention_chunk_size:
            raise ValueError(
                "stream chunks cannot exceed attention_chunk_size "
                f"({self.config.attention_chunk_size})"
            )
        if cache is None:
            cache = self.create_cache(input_ids.size(0))
        if cache.batch_size != input_ids.size(0):
            raise ValueError("stream chunk batch size does not match the cache")
        if len(cache.layer_states) != self.config.num_layers:
            raise ValueError("cache layer count does not match the model")
        if pixel_values is not None and cache.position != 0:
            raise ValueError("pixel_values can only be supplied on the first stream chunk")

        visual_tokens = None
        visual_length = 0
        if pixel_values is not None:
            if pixel_values.size(0) != input_ids.size(0):
                raise ValueError("pixel_values and input_ids batch sizes must match")
            visual_tokens = self.vision_encoder(pixel_values)
            visual_length = visual_tokens.size(1)

        position_length = input_ids.size(1) + visual_length
        if cache.position + position_length > self.config.max_position_embeddings:
            raise ValueError(
                "stream exceeds max_position_embeddings "
                f"({self.config.max_position_embeddings})"
            )
        hidden_states = self.embed_tokens(input_ids)
        if visual_tokens is not None:
            hidden_states = torch.cat((visual_tokens, hidden_states), dim=1)

        next_states = []
        for layer, layer_state in zip(self.layers, cache.layer_states):
            hidden_states, next_state = layer.forward_stream(
                hidden_states, layer_state, cache.position
            )
            next_states.append(next_state)
        logits = self.lm_head(
            self.norm(hidden_states[:, visual_length:, :])
        )
        next_cache = PARADOXCache(
            layer_states=next_states,
            position=cache.position + position_length,
            batch_size=cache.batch_size,
        )
        return logits, next_cache

    @torch.no_grad()
    def prefill(
        self,
        input_ids: Tensor,
        pixel_values: Tensor | None = None,
        chunk_size: int | None = None,
    ) -> tuple[Tensor, PARADOXCache]:
        """Stream an inference prompt; return final-token logits and layer cache."""
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a nonempty (batch, sequence) tensor")
        chunk_size = chunk_size or self.config.attention_chunk_size
        if chunk_size <= 0 or chunk_size > self.config.attention_chunk_size:
            raise ValueError(
                "chunk_size must be between 1 and attention_chunk_size"
            )
        cache = None
        final_logits = None
        for start in range(0, input_ids.size(1), chunk_size):
            end = min(start + chunk_size, input_ids.size(1))
            final_logits, cache = self.forward_stream(
                input_ids[:, start:end],
                cache=cache,
                pixel_values=pixel_values if start == 0 else None,
            )
        return final_logits[:, -1, :], cache

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        pixel_values: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a nonempty (batch, sequence) tensor")
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            if labels.size(1) < 2:
                raise ValueError("labels must contain at least two tokens")
        if input_ids.size(1) > self.config.max_position_embeddings:
            raise ValueError("input sequence exceeds max_position_embeddings")
        if pixel_values is not None and pixel_values.size(0) != input_ids.size(0):
            raise ValueError("pixel_values and input_ids batch sizes must match")

        cache = None
        logits_chunks = []
        for start in range(0, input_ids.size(1), self.config.attention_chunk_size):
            end = min(start + self.config.attention_chunk_size, input_ids.size(1))
            logits, cache = self.forward_stream(
                input_ids[:, start:end],
                cache=cache,
                pixel_values=pixel_values if start == 0 else None,
            )
            logits_chunks.append(logits)
        logits = torch.cat(logits_chunks, dim=1)
        if labels is None:
            return logits
        loss = F.cross_entropy(
            logits[:, :-1].contiguous().view(-1, self.config.vocab_size),
            labels[:, 1:].contiguous().view(-1),
        )
        return logits, loss


__all__ = [
    "GatedDeltaNetMixer",
    "Mamba2Mixer",
    "PARADOX",
    "PARADOXCache",
    "PARADOXBlock",
    "PARADOXConfig",
    "ToolRegistry",
    "VisionEncoder",
]
