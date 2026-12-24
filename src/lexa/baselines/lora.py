"""LoRA: unmodified HF PEFT 0.18.1 LoRA on the seven projections (A Kaiming-uniform, B = 0,
alpha = 2r, no bias). Config: ``rank``, ``lora_dropout`` (default 0)."""
import importlib.metadata

from . import TARGETS, BaselineModel, check_state, target_sites


class LoRAModel(BaselineModel):
    def __init__(self, backbone, config):
        super().__init__()
        from peft import LoraConfig, get_peft_model

        if importlib.metadata.version("peft") != "0.18.1":
            raise RuntimeError("Use pinned peft==0.18.1")
        self.config = dict(config)
        rank = config["rank"]
        self.sites = [name for name, _ in target_sites(backbone)]
        self.backbone = get_peft_model(backbone, LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=config.get("lora_dropout", 0.0),
            target_modules=sorted(TARGETS), bias="none", task_type="CAUSAL_LM",
            init_lora_weights=True, use_rslora=False, use_dora=False))

    def train(self, mode=True):
        super().train(mode)
        # The backbone (pretrained dropout) stays in eval mode; the adapter dropout follows ``mode``.
        from peft.tuners.lora import LoraLayer
        for module in self.backbone.modules():
            if isinstance(module, LoraLayer):
                module.lora_dropout.train(mode)
        return self

    def adapter_state(self):
        from peft import get_peft_model_state_dict
        return {name: value.detach().cpu().clone()
                for name, value in get_peft_model_state_dict(self.backbone).items()}

    def load_adapter_state(self, state):
        from peft import set_peft_model_state_dict
        check_state(state, self.adapter_state(), dtype=False)
        set_peft_model_state_dict(self.backbone, state)
