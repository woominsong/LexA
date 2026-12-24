"""CUDA-only: the no-grad BF16 site paths reuse their inference buffers correctly.

Covers ``fused_site._infer_buffers`` through both no-grad callers: ``site_inference``
(the eval branch: prefill, then decode) and ``fused_bf16_site`` without grad (validation under
autocast). The calls use different token counts so that the buffers are reused, shrunk and grown.
Every output must equal, bitwise, the output of the autograd training node on the same inputs.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused BF16 site is CUDA/Triton only")

RANK, HIDDEN, OUT, ROWS, WIDTH = 16, 256, 384, 1000, 3


def inputs(tokens, seed):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(1, tokens, HIDDEN, generator=g) * 0.5).to(torch.bfloat16)
    y = torch.randn(1, tokens, OUT, generator=g).to(torch.bfloat16)
    routes = torch.randint(0, ROWS, (1, tokens, WIDTH), generator=g)
    routes[:, ::4] = 0
    active = torch.rand(1, tokens, generator=g) > 0.1
    return [t.cuda() for t in (y, x, routes, active)]


@pytest.fixture(scope="module")
def parameters():
    g = torch.Generator().manual_seed(0)
    A = torch.randn(RANK, HIDDEN, generator=g) * HIDDEN ** -.5
    B = torch.randn(OUT, RANK, generator=g) * 0.02
    core = torch.randn(ROWS, RANK, generator=g) * 0.1
    core[0] = 0
    shared = 1 + 0.1 * torch.randn(RANK, generator=g)
    return [t.cuda() for t in (A, B, core, shared)]


def training_reference(fused_site, y, x, routes, active, parameters, silu):
    """Output of the autograd node (the training path), detached."""
    A, B, core, shared = (t.detach().clone().requires_grad_(True) for t in parameters)
    with torch.enable_grad():
        out = fused_site.fused_bf16_site(y, x, A, B, core, shared, routes, active, scale=2.0, silu=silu)
    return out.detach()


@pytest.mark.parametrize("silu", [True, False])
def test_no_grad_site_calls_reuse_buffers_and_match_training(parameters, silu):
    from lexa import fused_site

    fused_site._INFER_BUFFERS.clear()
    fused_site._LAST_BUFFERS[0] = None
    A, B, core, shared = parameters
    cache = {}
    # Eval branch: prefill (64), decode (1), a longer prompt (256: the buffers grow), 64 again.
    for step, tokens in enumerate((64, 1, 256, 64)):
        y, x, routes, active = inputs(tokens, step)
        with torch.no_grad():
            out = fused_site.site_inference(y, x, A, B, core, shared, routes, active, 2.0, silu, cache)
        expected = training_reference(fused_site, y, x, routes, active, parameters, silu)
        assert torch.equal(out, expected), f"site_inference, call {step} ({tokens} tokens)"
    # Validation path (no grad, so fused_bf16_site skips the autograd node): two sites per forward.
    for step, tokens in enumerate((128, 128, 3, 512)):
        y, x, routes, active = inputs(tokens, 10 + step)
        with torch.no_grad():
            out = fused_site.fused_bf16_site(y, x, A, B, core, shared, routes, active, scale=2.0, silu=silu)
        expected = training_reference(fused_site, y, x, routes, active, parameters, silu)
        assert torch.equal(out, expected), f"fused_bf16_site without grad, call {step} ({tokens} tokens)"
