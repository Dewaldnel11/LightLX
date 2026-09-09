class GenerationCancelled(Exception):
    """Raised when cooperative generation/download cancel is requested."""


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
