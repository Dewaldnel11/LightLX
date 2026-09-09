class GenerationCancelled(Exception):
    """Raised when cooperative generation/download cancel is requested."""


# Plan/spec alias — prefer GenerationCancelled in new code.
CancelledError = GenerationCancelled


class CancelToken:
    def __init__(self):
        self._set = False

    def set(self):
        self._set = True

    def is_set(self) -> bool:
        return self._set

    def raise_if_cancelled(self):
        if self._set:
            raise GenerationCancelled()

    def check(self):
        """Alias for raise_if_cancelled (plan naming)."""
        self.raise_if_cancelled()
