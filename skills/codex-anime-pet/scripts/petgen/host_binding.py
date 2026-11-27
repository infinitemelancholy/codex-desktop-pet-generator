"""Local character selection, independent of Codex's native pet catalogue.

This module never registers sprites, changes Codex settings, or uploads assets.
The caller supplies an already selected native host and an explicit local registry.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class HostBinding:
    host_id: str
    character_id: str
    package_version: str
    native_fallback_policy: str = "restore-host"

    def __post_init__(self):
        if not all(isinstance(item, str) and item.strip() for item in
                   (self.host_id, self.character_id, self.package_version)):
            raise ValueError("Host, character and package version must be nonempty strings")
        if self.native_fallback_policy != "restore-host":
            raise ValueError("Local character bindings must restore the original host")

    def matches(self, native_host_id):
        return native_host_id == self.host_id

    def payload(self):
        return {"hostId": self.host_id, "characterId": self.character_id,
                "packageVersion": self.package_version,
                "nativeFallbackPolicy": self.native_fallback_policy}


@dataclass(frozen=True)
class CharacterSelection:
    binding: HostBinding
    package_root: Path
    manifest_path: Path
    state_path: Path


class LocalRegistry:
    """Read an explicit registry; persist only its local selectedCharacterId.

    Schema: {version: 1, selectedCharacterId: str|null,
      characters: {id: {packageRoot: str, packageVersion: str,
                        allowedHostIds: [str], manifest: "manifest.json"}}}.
    Package content validation remains the package loader's responsibility.
    """

    def __init__(self, registry_path, state_root):
        self.path = Path(registry_path).resolve()
        self.state_root = Path(state_root).resolve()
        self.document = json.loads(self.path.read_text("utf8"))
        if self.document.get("version") != 1 or not isinstance(self.document.get("characters"), dict):
            raise ValueError("Expected a version 1 local character registry")

    def resolve(self, native_host_id, character_id=None):
        character_id = character_id or self.document.get("selectedCharacterId")
        record = self.document["characters"].get(character_id)
        if record is None:
            return None
        host_ids = record.get("allowedHostIds")
        if not isinstance(host_ids, list) or not all(isinstance(item, str) and item for item in host_ids):
            raise ValueError("Character must declare its allowed native host IDs")
        if native_host_id not in host_ids:
            return None  # Never change the native selection to acquire a host.
        binding = HostBinding(native_host_id, character_id, record["packageVersion"])
        package_root = Path(record["packageRoot"])
        package_root = (self.path.parent / package_root).resolve()
        manifest_path = (package_root / record.get("manifest", "manifest.json")).resolve()
        if not manifest_path.is_relative_to(package_root) or not manifest_path.is_file():
            raise ValueError("Character manifest must be an existing file inside its package")
        namespace = hashlib.sha256((character_id + "\0" + binding.package_version).encode()).hexdigest()
        return CharacterSelection(binding, package_root, manifest_path,
                                  self.state_root / namespace / "state.json")

    def select(self, native_host_id, character_id):
        selection = self.resolve(native_host_id, character_id)
        if selection is None:
            raise ValueError("Character is absent or does not allow the current native host")
        document = {**self.document, "selectedCharacterId": character_id}
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2), "utf8")
        temporary.replace(self.path)
        self.document = document
        return selection


def read_native_health(port=49305, timeout=1):
    """Read CDP's HTTP inventory without evaluating scripts or attaching a socket."""
    from urllib.parse import unquote, urlparse
    from urllib.request import build_opener, ProxyHandler
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid debugger port")
    try:
        with build_opener(ProxyHandler({})).open(
                f"http://127.0.0.1:{port}/json/list", timeout=timeout) as response:
            targets = json.load(response)
    except OSError as error:
        return {"port": port, "reachable": False, "petTargetCount": 0, "error": str(error)}
    matches = []
    for target in targets:
        url = urlparse(target.get("url", ""))
        local = url.scheme in ("app", "file", "codex") or (
            url.scheme in ("http", "https") and url.hostname in ("localhost", "127.0.0.1"))
        if target.get("type") == "page" and local and "/avatar-overlay" in unquote(target.get("url", "")):
            matches.append(target["id"])
    return {"port": port, "reachable": True, "petTargetCount": len(matches),
            "petTargetIds": matches, "nativeVisualPassed": False}
