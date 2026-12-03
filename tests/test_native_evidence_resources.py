from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.runtime_bridge import RuntimeBridge


def test_native_scene_serves_each_registered_evidence_texture(tmp_path):
    bridge = RuntimeBridge.__new__(RuntimeBridge)
    bridge.package_root = tmp_path
    bridge.texture_paths = {}
    outfit = tmp_path / 'outfits' / 'raincoat'
    outfit.mkdir(parents=True)
    source = {'materialEvidence': {}}
    for side in ('front', 'back'):
        file = outfit / (side + '.png')
        file.write_bytes(side.encode())
        source['materialEvidence'][side] = {'textureURL': file.name, 'sha256': side}
    materials, paints = bridge._register_materials(source, 'costume', outfit.relative_to(tmp_path))
    mapped = bridge._mapped_scene(source, 'main', materials, paints, 'https://localhost/assets/')
    for side in ('front', 'back'):
        record = mapped['materialEvidence'][side]
        asset = record['textureURL'].removeprefix('https://localhost/assets/')
        assert bridge.texture_paths[asset].read_bytes() == side.encode()
        assert record['sha256'] == side
        assert source['materialEvidence'][side]['textureURL'] == side + '.png'
