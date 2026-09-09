"""Hub download facade with structured progress callbacks (no prompts)."""

from ..hub import acquire


def start_download(
    repo_or_path,
    *,
    on_progress,
    cancel=None,
    dest_root=None,
    ram_bytes=None,
    is_model_dir=None,
    api=None,
):
    """Download/convert a Hub model. Returns the local model path.

    ``on_progress(phase, *, bytes_done=0, bytes_total=0, message="")`` receives
    phases ``resolve | download | convert | verify``. No interactive prompts.
    """
    return acquire(
        repo_or_path,
        ram_bytes=ram_bytes,
        dest_root=dest_root,
        is_model_dir=is_model_dir,
        on_progress=on_progress,
        cancel=cancel,
        api=api,
        progress=None,
    )
