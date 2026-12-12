"""Resolve a selected, visible companion when the native overlay only rendered its bar."""
import os
from pathlib import Path
import tomllib


def selected_companion():
    home = Path(os.environ.get('CODEX_HOME', Path.home()/'.codex'))
    path = home/'config.toml'
    if not path.is_file():
        return None
    settings = tomllib.loads(path.read_text('utf-8-sig')).get('desktop', {})
    if settings.get('avatar-overlay-pet-visible') is False:
        return None
    selected = settings.get('selected-avatar-id')
    if selected and selected != 'default':
        return selected
