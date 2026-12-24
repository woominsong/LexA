"""Answer normalization shared by the Bio scorers."""
import string


def normalize_answer(text: str) -> str:
    """Lower-case, drop ASCII punctuation, collapse whitespace."""
    return " ".join("".join(c for c in text.lower() if c not in string.punctuation).split())


def exact_match(prediction: str, references) -> bool:
    return any(normalize_answer(prediction) == normalize_answer(reference) for reference in references)
