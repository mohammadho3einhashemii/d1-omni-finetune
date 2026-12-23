from .registry import register_adapter


@register_adapter("identity")
def identity(rec: dict) -> dict:
    """Data is already in {state, questions, gold} format."""
    return rec