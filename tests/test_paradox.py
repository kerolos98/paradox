import pytest
import torch

from paradox import PARADOX, PARADOXConfig


def tiny_config(**overrides):
    settings = {
        "vocab_size": 37,
        "hidden_size": 24,
        "intermediate_size": 40,
        "num_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 32,
        "attention_window_size": 4,
        "attention_chunk_size": 3,
        "mamba_state_size": 5,
        "mamba_conv_kernel": 3,
        "vision_image_size": 32,
        "vision_patch_size": 8,
        "vision_hidden_size": 32,
        "vision_num_layers": 1,
        "vision_num_heads": 4,
    }
    settings.update(overrides)
    return PARADOXConfig(**settings)


def test_default_config_is_3b_scale_and_balanced():
    config = PARADOXConfig()

    assert config.layer_type(0) == "attention"
    assert config.layer_type(1) == "mamba2"
    assert config.layer_type(2) == "gated_delta_net"
    layer_types = [config.layer_type(i) for i in range(config.num_layers)]
    assert layer_types.count("attention") == 6
    assert layer_types.count("mamba2") == 6
    assert layer_types.count("gated_delta_net") == 6
    assert config.hidden_size == 3072
    assert config.num_layers == 18
    assert config.max_position_embeddings == 265_000
    assert config.attention_window_size == 4_096
    assert 3_000_000_000 <= config.estimated_parameter_count < 3_100_000_000


def test_kaggle_free_profile_is_small_and_parameter_count_matches():
    config = PARADOXConfig.kaggle_free()

    assert config.estimated_parameter_count < 100_000_000
    assert config.num_layers == 8
    assert config.max_position_embeddings == 2_048


@pytest.mark.parametrize(
    "overrides",
    [
        {"hidden_size": 23},
        {"num_attention_heads": 0},
        {"num_attention_heads": 6, "num_key_value_heads": 4},
        {"block_types": ()},
        {"block_types": ("unknown",)},
    ],
)
def test_invalid_config_is_rejected(overrides):
    with pytest.raises(ValueError):
        tiny_config(**overrides)


def test_forward_loss_and_gradients_for_all_mixer_types():
    model = PARADOX(tiny_config())
    input_ids = torch.randint(0, model.config.vocab_size, (2, 7))

    assert sum(parameter.numel() for parameter in model.parameters()) == (
        model.config.estimated_parameter_count
    )
    logits, loss = model(input_ids, labels=input_ids)

    assert logits.shape == (2, 7, model.config.vocab_size)
    assert loss.ndim == 0
    loss.backward()
    assert model.embed_tokens.weight.grad is not None
    for layer in model.layers:
        assert any(
            parameter.grad is not None for parameter in layer.mixer.parameters()
        )


def test_future_tokens_do_not_change_prefix_logits():
    torch.manual_seed(7)
    model = PARADOX(tiny_config()).eval()
    input_ids = torch.randint(0, model.config.vocab_size, (1, 7))
    changed_future = input_ids.clone()
    changed_future[:, 5:] = (changed_future[:, 5:] + 1) % model.config.vocab_size

    with torch.no_grad():
        original_logits = model(input_ids)
        changed_logits = model(changed_future)

    torch.testing.assert_close(original_logits[:, :5], changed_logits[:, :5])


def test_streamed_chunks_match_full_forward_and_keep_context_state():
    torch.manual_seed(11)
    model = PARADOX(tiny_config()).eval()
    input_ids = torch.randint(0, model.config.vocab_size, (1, 8))

    with torch.no_grad():
        expected = model(input_ids)
        cache = None
        streamed = []
        for start in range(0, input_ids.size(1), 2):
            logits, cache = model.forward_stream(
                input_ids[:, start : start + 2], cache=cache
            )
            streamed.append(logits)

    torch.testing.assert_close(torch.cat(streamed, dim=1), expected)
    assert cache.position == input_ids.size(1)

    final_logits, prefill_cache = model.prefill(input_ids, chunk_size=2)
    torch.testing.assert_close(final_logits, expected[:, -1])
    assert prefill_cache.position == input_ids.size(1)


def test_vision_input_adds_image_tokens_but_returns_text_logits():
    model = PARADOX(tiny_config())
    input_ids = torch.randint(0, model.config.vocab_size, (1, 4))
    pixel_values = torch.randn(1, 3, 32, 32)

    logits, loss = model(input_ids, labels=input_ids, pixel_values=pixel_values)

    assert logits.shape == (1, 4, model.config.vocab_size)
    assert loss.ndim == 0
    loss.backward()
    assert model.vision_encoder.patch_embed.weight.grad is not None

    with torch.no_grad():
        _, cache = model.forward_stream(
            input_ids[:, :3], pixel_values=pixel_values
        )
    assert cache.position == 3 + model.vision_encoder.num_patches
    with pytest.raises(ValueError, match="only be supplied on the first"):
        model.forward_stream(input_ids[:, 3:], cache, pixel_values=pixel_values)


def test_tool_registry_dispatches_only_registered_tools():
    from paradox import ToolRegistry

    tools = ToolRegistry()
    tools.register(
        "add",
        lambda left, right: left + right,
        "Add two numbers.",
        {"type": "object"},
    )

    assert tools.dispatch('{"name":"add","arguments":{"left":2,"right":3}}') == 5
    assert tools.definitions[0]["name"] == "add"
    with pytest.raises(KeyError, match="not registered"):
        tools.dispatch({"name": "delete_everything", "arguments": {}})


def test_tied_embeddings_share_the_output_weight():
    model = PARADOX(tiny_config())

    assert model.lm_head.weight is model.embed_tokens.weight


def test_input_limits_and_label_shapes_are_reported():
    model = PARADOX(tiny_config(max_position_embeddings=4))
    tokens = torch.ones((1, 5), dtype=torch.long)

    with pytest.raises(ValueError, match="max_position_embeddings"):
        model(tokens)
    with pytest.raises(ValueError, match="same shape"):
        model(torch.ones((1, 3), dtype=torch.long), labels=torch.ones((1, 2), dtype=torch.long))
