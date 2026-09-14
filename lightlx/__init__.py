__all__ = ["StreamingGLM", "StreamingWeights"]


def __getattr__(name):
    if name == "StreamingGLM":
        from .model import StreamingGLM
        return StreamingGLM
    if name == "StreamingWeights":
        from .weights import StreamingWeights
        return StreamingWeights
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
