"""Model shape / forward / loss / generation tests."""
import torch

from crvm_slm.model import CRVMSmallLM, ModelConfig


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )


def test_forward_shapes():
    cfg = _tiny_cfg()
    model = CRVMSmallLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    logits, loss = model(x)
    # Inference-time fast path: only the last position's logits are returned.
    assert logits.shape == (3, 1, cfg.vocab_size)
    assert loss is None


def test_forward_with_targets_returns_scalar_loss():
    cfg = _tiny_cfg()
    model = CRVMSmallLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    logits, loss = model(x, y)
    assert loss is not None
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_weight_tying_shares_memory():
    cfg = _tiny_cfg()
    model = CRVMSmallLM(cfg)
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_generate_extends_sequence():
    cfg = _tiny_cfg()
    model = CRVMSmallLM(cfg)
    x = torch.tensor([[1, 2, 3]])
    out = model.generate(x, max_new_tokens=5, temperature=1.0, top_k=8)
    assert out.shape[0] == 1
    assert out.shape[1] == 3 + 5
    assert out[0, :3].tolist() == [1, 2, 3]


def test_generate_respects_block_size():
    cfg = _tiny_cfg()
    model = CRVMSmallLM(cfg)
    # Start with a sequence already longer than block_size (after cropping internally).
    x = torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 4))
    out = model.generate(x, max_new_tokens=3)
    assert out.shape[1] == cfg.block_size + 4 + 3


def test_generate_stops_at_eos():
    import torch.nn as nn
    # Untie weights so we can force the head independently of the embeddings.
    cfg = ModelConfig(
        vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32,
        dropout=0.0, tie_weights=False,
    )
    model = CRVMSmallLM(cfg)
    # Replace the head with one that has a bias, then spike bias[0] so logit[0]
    # dominates regardless of the hidden state — guarantees token 0 is sampled.
    new_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=True)
    with torch.no_grad():
        new_head.weight.zero_()
        new_head.bias.zero_()
        new_head.bias[0] = 1e6
    model.lm_head = new_head
    x = torch.tensor([[5, 5, 5]])
    out = model.generate(x, max_new_tokens=20, temperature=1.0, eos_token_id=0)
    # Should stop after emitting the first EOS (token 0), not run the full 20.
    assert out.shape[1] < 3 + 20
    assert out[0, 3].item() == 0


def test_param_count_is_small():
    cfg = _tiny_cfg()
    model = CRVMSmallLM(cfg)
    n = model.num_params()
    assert 0 < n < 100_000  # tiny config should be well under 100k params
