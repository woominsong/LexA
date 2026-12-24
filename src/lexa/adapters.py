"""Method dispatch: ``attach_adapter(backbone, vocabulary, config)`` wraps the backbone.

``method: "lexa"`` builds :class:`lexa.model.AdapterModel`. Every other method is a
baseline registered in ``BASELINES`` below.
"""
from .model import AdapterModel


def _baselines():
    # ---- Baseline registration (owned by lexa.baselines) ------------------------------
    # Maps a config ``method`` to a factory ``factory(backbone, vocabulary, config)`` that
    # returns a baseline model (see lexa.baselines.BaselineModel for the interface).
    from .baselines import BASELINES
    return BASELINES
    # ---- end of baseline registration ----------------------------------------------------


def attach_baseline(backbone, vocabulary, config):
    try:
        factory = _baselines()[config["method"]]
    except KeyError:
        raise ValueError(f"Unsupported method: {config['method']}") from None
    return factory(backbone, vocabulary, config)


def attach_adapter(backbone, vocabulary, config):
    if config["method"] == "lexa":
        return AdapterModel(backbone, vocabulary, config)
    return attach_baseline(backbone, vocabulary, config)
