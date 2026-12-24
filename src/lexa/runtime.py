"""Model construction and the teacher-forced response loss."""
from contextlib import AbstractContextManager, nullcontext
from functools import partial

import torch
from transformers import AutoModelForCausalLM

from .adapters import attach_adapter
from .attention import validate_attention_implementation
from .data import response_loss, response_losses
from .special_tokens import attach_special_token_delta


def build(config, vocabulary, device):
    """The frozen backbone with its adapter attached, in eval mode (no pretrained dropout).

    ``torch.manual_seed(seed)`` runs before the backbone is loaded and the adapter attached.
    """
    implementation = config["attention_implementation"]
    validate_attention_implementation(implementation, device)
    torch.manual_seed(config["seed"])
    backbone = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config.get("revision"), trust_remote_code=False,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation=implementation)
    if backbone.config._attn_implementation != implementation:
        raise RuntimeError("Transformers did not retain the requested attention implementation")
    _require_selected_logits_backbone(backbone)
    backbone.to(device)
    model = attach_adapter(backbone, vocabulary, config)
    if config.get("special_token_ids"):
        model.special_tokens = attach_special_token_delta(backbone, config["special_token_ids"])
    configure_activation_checkpointing(model, config["activation_checkpointing"])
    model.eval()
    return model


# Everything ``AdapterModel.forward`` installs on a site for one microbatch.
# A recompute must restore all of it because these values are read together.
_ROUTE_STATE = ("routes", "route_active", "offload_packet")


def _route_state(module):
    return tuple(getattr(module, name, None) for name in _ROUTE_STATE)


def _install_routes(module, state):
    for name, value in zip(_ROUTE_STATE, state):
        if hasattr(module, name):
            setattr(module, name, value)


class _RestoreRoutes(AbstractContextManager):
    def __init__(self, routed_modules, captured, status):
        self.routed_modules, self.captured, self.status = routed_modules, captured, status

    def __enter__(self):
        self.current = [_route_state(module) for module in self.routed_modules]
        for module, state in zip(self.routed_modules, self.captured):
            _install_routes(module, state)
        self.status["recomputations"] += 1
        return self

    def __exit__(self, *_):
        for module, state in zip(self.routed_modules, self.current):
            _install_routes(module, state)


def configure_activation_checkpointing(model, enabled=False):
    """Enable official non-reentrant decoder checkpointing with route-safe recompute."""
    if not isinstance(enabled, bool):
        raise ValueError("activation_checkpointing must be boolean")
    status = {"enabled": False, "recomputations": 0}
    model.activation_checkpointing_status = status
    if not enabled:
        return status

    backbone = model.backbone
    try:
        from peft import PeftModel
        if isinstance(backbone, PeftModel):
            backbone = backbone.get_base_model()
    except ImportError:
        pass
    decoder_type, family = _checkpoint_decoder_type(backbone)
    # First let the pinned Transformers model install its official checkpoint
    # switches.  We then replace each *decoder instance* checkpoint callable
    # with a closure that owns only its routed descendants, so a layer recompute
    # restores the state of that layer's projections only.  The closure
    # captures no mutable "current layer" state, so interleaved autograd graphs
    # remain route-safe.
    backbone.gradient_checkpointing_enable({"use_reentrant": False})
    decoder_layers = [layer for layer in backbone.modules()
                      if type(layer) is decoder_type]
    if not decoder_layers:
        raise RuntimeError(f"Requested activation checkpointing found no {family} decoder layers")

    def local_contexts(routed_modules):
        # Capture at checkpoint-forward call time, after AdapterModel has
        # installed this request's routes.  The recompute context restores them
        # only while this particular decoder is re-executed.
        def context_fn():
            captured = [_route_state(module) for module in routed_modules]
            return nullcontext(), _RestoreRoutes(routed_modules, captured, status)
        return context_fn

    for decoder in decoder_layers:
        routed_modules = tuple(module for module in decoder.modules()
                               if hasattr(module, "routes"))
        decoder._gradient_checkpointing_func = partial(
            torch.utils.checkpoint.checkpoint, use_reentrant=False,
            context_fn=local_contexts(routed_modules))
    checkpoint_layers = [module for module in backbone.modules()
                         if getattr(module, "gradient_checkpointing", False)]
    if not checkpoint_layers or not backbone.is_gradient_checkpointing:
        raise RuntimeError("Requested activation checkpointing was not enabled")

    # Adapter wrappers deliberately keep the frozen backbone in eval mode.  HF gates
    # checkpoint execution on the boundary layer's own training bit, so set only that
    # bit before a training forward; child dropout modules retain their chosen modes.
    def set_checkpoint_layer_mode(*_):
        for layer in checkpoint_layers:
            layer.training = model.training

    model.register_forward_pre_hook(set_checkpoint_layer_mode)
    status["enabled"] = True
    return status



def _require_selected_logits_backbone(backbone):
    """Admit only backbones whose pinned forward honours ``logits_to_keep``."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
    if type(backbone) not in (Qwen3ForCausalLM, Qwen2ForCausalLM):
        raise ValueError("Supervised logits require Qwen3ForCausalLM or Qwen2ForCausalLM")


def _checkpoint_decoder_type(backbone):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM
    if type(backbone) is Qwen3ForCausalLM:
        return Qwen3DecoderLayer, "qwen3"
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2ForCausalLM
    if type(backbone) is Qwen2ForCausalLM:
        return Qwen2DecoderLayer, "qwen2"
    raise ValueError("Activation checkpointing requires Qwen3 or Qwen2")


def supervised_positions(labels):
    """Sorted union of hidden positions predicting a supervised next token."""
    if (not torch.is_tensor(labels) or labels.ndim != 2 or labels.dtype != torch.long
            or labels.shape[0] == 0 or labels.shape[1] < 2):
        raise ValueError("Malformed supervised-logits labels")
    valid = labels[:, 1:] != -100
    if (valid.sum(1) == 0).any():
        raise ValueError("Example has no supervised next token")
    return valid.any(dim=0).nonzero(as_tuple=True)[0]


def _supervised_logits(model, inputs, labels):
    """Logits at the supervised positions only (``logits_to_keep``) and their aligned targets.

    BF16 autocast on CUDA, FP32 on CPU.
    """
    ids = inputs.get("input_ids")
    if ids is None:
        raise ValueError("Malformed supervised-logits input/labels")
    backbone = model.backbone
    try:
        from peft import PeftModel
        if isinstance(backbone, PeftModel):
            backbone = backbone.get_base_model()
    except ImportError:
        pass
    _require_selected_logits_backbone(backbone)
    if "labels" in inputs or "logits_to_keep" in inputs:
        raise ValueError("Supervised logits helper owns labels and logits_to_keep")
    if (not torch.is_tensor(labels) or labels.ndim != 2 or labels.dtype != torch.long
            or labels.shape != ids.shape or labels.device != ids.device):
        raise ValueError("Malformed supervised-logits input/labels")
    positions = supervised_positions(labels)
    with torch.autocast(device_type=ids.device.type,
                        dtype=torch.bfloat16 if ids.device.type == "cuda" else None,
                        enabled=ids.device.type == "cuda"):
        logits = model(**inputs, logits_to_keep=positions).logits
    if logits.shape[:2] != (ids.shape[0], positions.numel()):
        raise ValueError("Selected logits shape differs from requested positions")
    return logits, labels[:, positions + 1]


def forward_response_loss(model, inputs, labels):
    """Token-mean response NLL of one microbatch from one teacher-forced forward."""
    logits, targets = _supervised_logits(model, inputs, labels)
    return response_loss(logits, targets, aligned=True)


def forward_response_loss_per_example(model, inputs, labels):
    """Each example's token-mean response NLL (validation)."""
    logits, targets = _supervised_logits(model, inputs, labels)
    return response_losses(logits, targets, aligned=True)
