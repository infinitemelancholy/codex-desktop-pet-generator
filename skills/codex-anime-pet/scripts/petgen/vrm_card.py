"""Render a separate local Codex companion package from a frozen VRM outfit."""
from base64 import b64decode
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .project import SKILL_ROOT, sha256
from .vrm_library import verify
from .vrm_part_review import OPEN_PLAYER, _review_page


def build_card(library, revision, outfit, output, pet_id, name, description, *, layout='codex'):
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', pet_id):
        raise ValueError('Choose a lowercase pet ID using letters, digits, hyphens or underscores')
    if not name.strip() or not description.strip():
        raise ValueError('A display name and description are required')
    root = Path(output).resolve()
    target = root / pet_id
    if target.exists():
        raise FileExistsError(f'Keep the existing companion or choose a different ID: {target}')
    base, manifest = verify(Path(library), revision)
    if outfit not in manifest['outfits']:
        raise ValueError(f'Unknown outfit: {outfit}')
    render = (SKILL_ROOT / 'assets/audit/vrm_card.js').read_text('utf8')
    with _review_page(base) as page:
        page.evaluate(OPEN_PLAYER, outfit)
        atlas = b64decode(page.evaluate(render, layout), validate=True)
    card = dict(id=pet_id, displayName=name, description=description,
                spriteVersionNumber=2, spritesheetPath='spritesheet.png')
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / pet_id
        stage.mkdir()
        (stage / card['spritesheetPath']).write_bytes(atlas)
        (stage / 'pet.json').write_text(json.dumps(card, ensure_ascii=False, indent=2) + '\n', 'utf8')
        stage.rename(target)
    return dict(directory=str(target), revision=revision, outfit=outfit, layout=layout,
                spriteSha256=sha256(target / card['spritesheetPath']), **card)
