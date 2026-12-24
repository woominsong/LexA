"""Memory-bounded FP32 cross entropy over existing BF16/FP32 Qwen logits.

No full FP32 logits/log-softmax tensor is retained. Original row strides are
preserved; forward stores only a maximum and shifted logsumexp per token.
Backward recomputes probabilities and returns the input logit dtype, like the
reference float() -> cross_entropy chain. This does not fuse the LM head.
"""
import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T", "LB", "YB"])
def _forward(LOGITS, LABELS, LOSS, MAXIMUM, LOGSUM,
             T, V: tl.constexpr, LB, LT: tl.constexpr,
             LC: tl.constexpr, YB, YT: tl.constexpr, BLOCK: tl.constexpr):
    # Padded lengths vary between real batches. Keep layout constants, but do
    # not compile a new kernel for every length and batch stride. Wide offsets
    # also support full-logit tensors exceeding 2**31 elements.
    row = tl.program_id(0)
    batch, token = (row // T).to(tl.int64), (row % T).to(tl.int64)
    target = tl.load(LABELS + batch * YB + token * YT)
    cols = tl.arange(0, BLOCK)
    maximum = tl.full((), -float("inf"), tl.float32)
    total = tl.full((), 0., tl.float32)
    for start in range(tl.cdiv(V, BLOCK)):
        index = start * BLOCK + cols
        value = tl.load(LOGITS + batch * LB + token * LT + index * LC,
                        index < V, other=-float("inf")).to(tl.float32)
        next_max = tl.maximum(maximum, tl.max(value, 0))
        total = total * tl.exp(maximum - next_max) + tl.sum(tl.exp(value - next_max), 0)
        maximum = next_max
    logsum = tl.log(total)
    truth = tl.load(LOGITS + batch * LB + token * LT + target * LC,
                    (target >= 0) & (target < V), other=0).to(tl.float32)
    loss = tl.where(target == -100, 0., (maximum - truth) + logsum)
    tl.store(LOSS + row, loss)
    tl.store(MAXIMUM + row, maximum)
    tl.store(LOGSUM + row, logsum)


@triton.jit(do_not_specialize=["T", "LB", "YB"])
def _backward(LOGITS, LABELS, MAXIMUM, LOGSUM, DLOSS, DLOGITS,
              T, V: tl.constexpr, LB, LT: tl.constexpr,
              LC: tl.constexpr, YB, YT: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    batch, token = (row // T).to(tl.int64), (row % T).to(tl.int64)
    target = tl.load(LABELS + batch * YB + token * YT)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(LOGITS + batch * LB + token * LT + cols * LC,
                    cols < V, other=0).to(tl.float32)
    maximum, logsum = tl.load(MAXIMUM + row), tl.load(LOGSUM + row)
    probability = tl.exp((value - maximum) - logsum)
    grad = (probability - (cols == target).to(tl.float32)) * tl.load(DLOSS + row)
    grad = tl.where(target == -100, 0., grad)
    tl.store(DLOGITS + row.to(tl.int64) * V + cols, grad, cols < V)


class _FusedTokenCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels):
        if logits.ndim != 3 or labels.shape != logits.shape[:2] or labels.dtype != torch.long:
            raise ValueError("Fused CE requires [batch,time,vocab] logits and aligned int64 labels")
        if logits.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError("Fused CE supports FP32, BF16 and FP16 logits")
        if not logits.is_cuda or labels.device != logits.device:
            raise ValueError("Fused CE requires tensors on one CUDA device")
        batch, time, vocab = logits.shape
        if min(batch, time, vocab) < 1:
            raise ValueError("Fused CE requires nonempty dimensions")
        invalid = labels.ne(-100) & (labels.lt(0) | labels.ge(vocab))
        if invalid.any():
            raise ValueError("Fused CE target outside vocabulary")
        loss = torch.empty(labels.shape, device=logits.device, dtype=torch.float32)
        maximum, logsum = torch.empty_like(loss), torch.empty_like(loss)
        _forward[(batch*time,)](logits, labels, loss, maximum, logsum,
            time, vocab, *logits.stride(), *labels.stride(), 4096,
            num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(logits, labels, maximum, logsum)
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        logits, labels, maximum, logsum = ctx.saved_tensors
        batch, time, vocab = logits.shape
        grad = torch.empty(logits.shape, dtype=logits.dtype, device=logits.device)
        _backward[(batch*time, triton.cdiv(vocab, 4096))](
            logits, labels, maximum, logsum, gradient.contiguous(), grad,
            time, vocab, *logits.stride(), *labels.stride(), 4096,
            num_warps=4, enable_fp_fusion=False)
        return grad, None


def token_cross_entropy(logits, labels):
    return _FusedTokenCrossEntropy.apply(logits, labels)
