"""Stage 2 gate: the closed-form count equals what PyTorch allocates, for every
config, and reproduces GPT-2 small exactly.  Run: python -m pytest tests/test_accounting.py -q"""
from accounting import GPT2_SMALL, arch_from_config, flops_per_token, params_total
from model import CONFIGS, Config, MiniGPT


def test_matches_numel_for_all_configs():
    for name, cfg in CONFIGS.items():
        assert params_total(arch_from_config(cfg))["total"] == MiniGPT(cfg).n_params(), name


def test_matches_numel_for_gqa_and_untied():
    for cfg in (Config(vocab_size=512, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, context=64),
                Config(vocab_size=512, d_model=32, n_layers=2, n_heads=4, n_kv_heads=4, d_ff=64, context=64,
                       tie_embeddings=False)):
        assert params_total(arch_from_config(cfg))["total"] == MiniGPT(cfg).n_params()


def test_gpt2_small_exact():
    assert params_total(GPT2_SMALL)["total"] == 124_439_808


def test_flops_decomposition_adds_up():
    f = flops_per_token(GPT2_SMALL, 1024)
    assert f["forward"] == f["linear"] + f["head"] + f["attention_scores"]
    assert f["training"] == 3 * f["forward"]
