"""Explicit local-model bridge into an already selected Codex host.

Construction and build_script are offline. connect is the only live injection
entry and must be invoked explicitly by the deployment owner.
"""
from __future__ import annotations

import importlib.util
import base64
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from .export import validate_scene_cast
from .host_binding import HostBinding
from .native_resources import NativeResources
from .windows_paths import is_file, native, read_text, resolve


_HOST_STATE = """(() => {
    const button = document.querySelector('[data-testid="avatar-mascot-button"]');
    const sprite = button?.querySelector('[data-codex-pet-state]');
    const bar = document.querySelector('[data-avatar-overlay-material-variant="quick-chat"][data-avatar-overlay-hit-region="notification-composer"]');
    return {hostId: sprite?.dataset.codexPetId ?? null, visible: !document.hidden,
            barOnly: !button && Boolean(bar?.getClientRects().length),
            spriteVisible: Boolean(sprite && !sprite.hidden &&
                getComputedStyle(sprite).visibility === 'visible' &&
                getComputedStyle(sprite).display !== 'none'),
            owner: globalThis.__petVrmSession ? 'vrm' :
                globalThis.__petNativePlayer ? 'local-model' :
                button?.querySelector('canvas') ? 'other-player' : 'native-sprite'};
})()"""


def _read_bytes(path):
    return Path(native(path)).read_bytes()


class NativeHostUnavailable(RuntimeError):
    """The requested desktop host is absent or has not loaded its sprite."""


def _native_transport(dependency_root):
    source = Path(dependency_root).resolve() / "native_transport.py"
    spec = importlib.util.spec_from_file_location("petgen_native_transport", source)
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    return transport


def _single_target(transport, port):
    targets = transport.targets(port)
    if len(targets) != 1:
        raise NativeHostUnavailable(f"Expected one Codex pet target, found {len(targets)}. Show the desktop pet and retry.")
    return targets[0]


def inspect_host(dependency_root, port=49305):
    """Discover the bound host without replacing its active player."""
    transport_module = _native_transport(dependency_root)
    target = _single_target(transport_module, port)
    transport = transport_module.attach(target, port)
    try:
        host = transport.evaluate(_HOST_STATE)
        if host.get('barOnly'):
            from .vrm_dock import selected_companion
            host['hostId'] = selected_companion()
        if not host.get('hostId') or not host['visible']:
            raise RuntimeError("Show the Codex desktop pet before inspecting its host")
        return {**host, "targetId": target["id"], **transport.window_bounds(target["id"])}
    finally:
        transport.close()


class RuntimeBridge:
    def __init__(self, package_root, host_id, character_id, *, runtime_root,
                 package_version="1", port=49305, motion_sha256=None, expand_native_window=False,
                 previous_owner_globals=()):
        self.package_root = resolve(package_root)
        self.runtime_root = resolve(runtime_root)
        self.binding = HostBinding(host_id, character_id, package_version)
        self.expand_native_window = expand_native_window
        if (not isinstance(previous_owner_globals, (list, tuple))
                or any(not isinstance(name, str) or not name for name in previous_owner_globals)):
            raise ValueError('Previous owner globals must be explicit nonempty names')
        self.previous_owner_globals = tuple(previous_owner_globals)
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid debugger port")
        self.port = port
        self.scene = json.loads(read_text(self.package_root / "model-scene.json"))
        manifest_path = self.package_root / "character.json"
        self.character = json.loads(read_text(manifest_path)) if is_file(manifest_path) else {}
        self.motion_sha256 = motion_sha256 or self.scene.get("motionSha256")
        self.default_outfit = (self.character.get("defaultOutfit") or self.scene.get("defaultOutfit")
                               or self.scene.get("outfitId") or next(iter(self.character.get("outfits", {})), "default"))
        self.scenes = {self.default_outfit: self.scene}
        self.scene_paths = {self.default_outfit: self._resource("model-scene.json")}
        outfit_scenes = self.character.get("outfitScenes", self.scene.get("outfitScenes"))
        if outfit_scenes is not None:
            self.scenes = {name: json.loads(read_text(self._resource(relative)))
                           for name, relative in outfit_scenes.items()}
            self.scene_paths = {name: self._resource(relative) for name, relative in outfit_scenes.items()}
            if self.default_outfit not in self.scenes:
                raise ValueError("Default outfit is not declared")
        self.texture_paths = {("model-texture" if name == self.default_outfit else "model-texture-"+str(index)):
                              self._resource(scene["textureURL"])
                              for index, (name, scene) in enumerate(self.scenes.items())}
        self.material_asset_names = {}
        self.paint_asset_names = {}
        for index, (name, scene) in enumerate(self.scenes.items()):
            self.material_asset_names[name], self.paint_asset_names[name] = self._register_materials(
                scene, "model-material-" + str(index))
        self.performances = {}
        self.performance_json_paths = {}
        self.resource_hashes = {row["path"]: row["sha256"] for row in self.character.get("resources", [])}
        self.outfit_json_assets = {}
        if self.character.get("runtimeKind") == "local-model-v1":
            for index, (name, scene) in enumerate(self.scenes.items()):
                paths = {"scene": self.scene_paths[name]}
                if "motionURL" in scene:
                    paths["motion"] = self._resource(scene["motionURL"])
                if scene.get('positionMode') == 'world-stream':
                    stream_path = self._resource(scene['positionStreamURL'])
                    relative = stream_path.relative_to(self.package_root).as_posix()
                    if self.resource_hashes.get(relative) != scene.get('positionStreamSha256'):
                        raise ValueError('Position stream SHA256 differs from declared resources: '+name)
                    paths['positionStream'] = stream_path
                self.outfit_json_assets[name] = {}
                for kind, path in paths.items():
                    asset = "outfit-" + str(index) + "-" + kind
                    self.outfit_json_assets[name][kind] = asset
                    self.texture_paths[asset] = path
                    self.performance_json_paths[asset] = path
        for index, (name, scene) in enumerate(self.scenes.items()):
            validate_scene_cast(scene, character_id, name)
            self.performances[name] = {}
            for performance_index, (action_id, record) in enumerate(scene.get("performances", {}).items()):
                duet = action_id.startswith("duo.")
                if duet and self.character.get('guestPerformances') is not True:
                    raise ValueError('Duet requires explicit inclusion during assembly: '+action_id)
                scene_path = self._resource(record["sceneURL"])
                performance_scene = json.loads(read_text(scene_path))
                validate_scene_cast(performance_scene, character_id, action_id, allow_guest=duet)
                base = Path() if performance_scene.get("sceneResourceBase") == "package-root" else scene_path.parent.relative_to(self.package_root)
                motion_path = self._resource(record["motionURL"]) if "motionURL" in record else self._resource(str(base / performance_scene["motionURL"]))
                prefix = "performance-" + str(index) + "-" + str(performance_index)
                self.texture_paths[prefix] = self._resource(str(base / performance_scene["textureURL"]))
                materials, paints = self._register_materials(performance_scene, prefix + "-material", base)
                self.texture_paths[prefix + "-scene"] = scene_path
                self.texture_paths[prefix + "-motion"] = motion_path
                self.performance_json_paths[prefix + "-scene"] = scene_path
                self.performance_json_paths[prefix + "-motion"] = motion_path
                self.performances[name][action_id] = {"sceneAsset": prefix + "-scene", "textureAsset": prefix,
                    "motionAsset": prefix + "-motion",
                    "materialAssets": materials, "paintAssets": paints, "motionPath": motion_path,
                    "motionSha256": record.get("motionSha256", performance_scene.get("motionSha256"))}
        self.texture_path = self.texture_paths["model-texture"]
        self.transport = None
        self.resource_reader = None

    def _register_materials(self, scene, prefix, base=Path()):
        names = {}
        groups = [scene.get("expressionMaterials", {})] + [group["materials"] for group in scene.get("expressionMaterialGroups", [])]
        for group_index, materials in enumerate(groups):
            for material_name, material in materials.items():
                if "textureURL" in material:
                    asset_name = prefix + "-" + str(len(names))
                    self.texture_paths[asset_name] = self._resource(str(base / material["textureURL"]))
                    names[(group_index, material_name)] = asset_name
        paints = {}
        for key, suffix in (('directionalPaint', '-directional'), ('directionalFlow', '-view-flow'),
                            ('directionalCutout', '-cutout'), ('frontUnderpaint', '-underpaint')):
            if key in scene:
                asset = prefix + suffix
                self.texture_paths[asset] = self._resource(str(base / scene[key]['textureURL']))
                paints[key] = asset
        if 'backTextureURL' in scene:
            asset = prefix + '-back'
            self.texture_paths[asset] = self._resource(str(base / scene['backTextureURL']))
            paints['backTexture'] = asset
        for side, field in (('front', 'materialEvidenceFront'), ('back', 'materialEvidenceBack')):
            if side in scene.get('materialEvidence', {}):
                asset = prefix + '-material-evidence-' + side
                record = scene['materialEvidence'][side]
                self.texture_paths[asset] = self._resource(str(base / record['textureURL']))
                paints[field] = asset
        return names, paints

    @staticmethod
    def _mapped_scene(source, texture_url, materials, paints, asset_base):
        scene = {**source, "textureURL": texture_url}
        if materials:
            scene["expressionMaterials"] = {key: {**value} for key, value in source.get("expressionMaterials", {}).items()}
            if "expressionMaterialGroups" in source:
                scene["expressionMaterialGroups"] = [{**group, "materials": {key: {**value} for key, value in group["materials"].items()}}
                                                    for group in source["expressionMaterialGroups"]]
            groups = [scene["expressionMaterials"]] + [group["materials"] for group in scene.get("expressionMaterialGroups", [])]
            for (group_index, material_name), asset_name in materials.items():
                groups[group_index][material_name]["textureURL"] = asset_base + asset_name
        for key, asset in paints.items():
            if key == 'backTexture':
                scene['backTextureURL'] = asset_base + asset
            elif key in ('materialEvidenceFront', 'materialEvidenceBack'):
                side = 'front' if key == 'materialEvidenceFront' else 'back'
                evidence = scene['materialEvidence']
                scene['materialEvidence'] = {**evidence, side: {**evidence[side], 'textureURL': asset_base + asset}}
            else:
                scene[key] = {**source[key], 'textureURL': asset_base + asset}
        return scene

    def _resource(self, relative):
        if not isinstance(relative, str) or ":" in relative or Path(relative).is_absolute():
            raise ValueError("Scene resource must be a package-relative file")
        path = resolve(self.package_root / relative)
        if not path.is_relative_to(self.package_root) or not is_file(path):
            raise ValueError("Scene resource is absent or outside its local package")
        return path

    def build_script(self, texture_url, *, require_native_sprite=False):
        modules = ["host-binding.js"]
        if any("expressionMorphs" in scene for scene in self.scenes.values()):
            modules.append("expression-runtime.js")
        modules.append("model-renderer.js")
        if any("motionURL" in scene or scene.get("positionMode") == "world-stream" for scene in self.scenes.values()):
            modules.append("motion-runtime.js")
            modules.append("transition-runtime.js")
        if 'action-position-runtime.js' in self.character.get('runtimeModules', {}):
            modules.append('action-position-runtime.js')
        if 'action-picker.js' in self.character.get('runtimeModules', {}):
            modules.append('action-picker.js')
        modules.append("native-player.js")
        module_bytes = {name: _read_bytes(self.runtime_root / name) for name in modules}
        provenance = None
        if self.character.get("runtimeKind") == "local-model-v1":
            expected_modules = self.character.get("runtimeModules")
            actual_modules = {name: hashlib.sha256(content).hexdigest() for name, content in module_bytes.items()}
            if expected_modules != actual_modules:
                raise ValueError("Frozen local-model runtimeModules table is absent or differs from actual loaded module bytes")
            manifest_path = self._resource(self.character["runtimeManifest"])
            manifest_bytes = _read_bytes(manifest_path)
            manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            expected_manifest = {row["path"]: row["sha256"] for row in self.character["resources"]}[self.character["runtimeManifest"]]
            if manifest_sha != expected_manifest:
                raise ValueError("Frozen local-model runtimeManifest SHA256 differs from character resource table")
            provenance = {"runtimeKind": "local-model-v1", "selectedPackageRevision": self.character["revision"],
                          "sourceManifestSha256": manifest_sha, "sourceModuleHashes": actual_modules,
                          "manifestBase64": base64.b64encode(manifest_bytes).decode("ascii")}
        outfits = {}
        for index, (name, source) in enumerate(self.scenes.items()):
            url = texture_url if name == self.default_outfit else texture_url.rsplit('/', 1)[0]+"/model-texture-"+str(index)
            asset_base = texture_url.rsplit('/', 1)[0] + "/"
            paints = self.paint_asset_names[name]
            scene = self._mapped_scene(source, url, self.material_asset_names[name], paints, asset_base)
            entry = {"displayName": self.scene.get("outfitLabels", {}).get(name, name)}
            if provenance is not None:
                for kind, asset in self.outfit_json_assets[name].items():
                    relative = self.performance_json_paths[asset].relative_to(self.package_root).as_posix()
                    entry[kind + "URL"] = asset_base + asset
                    entry[kind + "Path"] = relative
                    entry[kind + "Sha256"] = self.resource_hashes[relative]
                entry["textureURL"] = url
                entry["materialURLs"] = [{"groupIndex": group, "material": material, "url": asset_base + asset}
                                         for (group, material), asset in self.material_asset_names[name].items()]
                entry.update({key + 'URL': asset_base + asset for key, asset in paints.items()})
            else:
                entry["scene"] = scene
            if "motionURL" in scene and provenance is None:
                content = _read_bytes(self._resource(scene["motionURL"]))
                actual_sha = hashlib.sha256(content).hexdigest()
                expected = self.motion_sha256 if name == self.default_outfit else scene.get("motionSha256")
                if expected != actual_sha:
                    raise ValueError("Explicit motion SHA256 is absent or does not match: "+name)
                entry.update(motions=json.loads(content), motionSha256=actual_sha)
            outfits[name] = entry
            performances = {}
            for action_id, performance in self.performances[name].items():
                relative_motion = performance["motionPath"].relative_to(self.package_root).as_posix()
                scene_path = self.performance_json_paths[performance["sceneAsset"]].relative_to(self.package_root).as_posix()
                content = None if provenance is not None else _read_bytes(performance["motionPath"])
                actual_sha = self.resource_hashes[relative_motion] if provenance is not None else hashlib.sha256(content).hexdigest()
                if performance["motionSha256"] != actual_sha:
                    raise ValueError("Performance motion SHA256 does not match: " + name + "/" + action_id)
                performances[action_id] = {"sceneURL": asset_base + performance["sceneAsset"],
                    "motionURL": asset_base + performance["motionAsset"], "motionSha256": actual_sha,
                    "textureURL": asset_base + performance["textureAsset"],
                    "materialURLs": [{"groupIndex": group, "material": material, "url": asset_base + asset}
                                     for (group, material), asset in performance["materialAssets"].items()]}
                performances[action_id].update({key + 'URL': asset_base + asset
                                                for key, asset in performance['paintAssets'].items()})
                if provenance is not None:
                    performances[action_id].update(sceneSha256=self.resource_hashes[scene_path], scenePath=scene_path,
                                                   motionPath=relative_motion)
            if performances:
                entry["performances"] = performances
        config = {"binding": self.binding.payload(), **({} if provenance is not None else outfits[self.default_outfit]),
                  "outfits": outfits, "defaultOutfit": self.default_outfit}
        flags = {}
        if self.expand_native_window:
            flags["expandNativeWindow"] = True
        if any(self.performances.values()):
            flags["showActionMenu"] = True
        if self.previous_owner_globals:
            if provenance is None:
                raise ValueError("Legacy owner release requires a verified frozen local-model package")
            flags["releasePreviousGlobals"] = self.previous_owner_globals
        option_source = json.dumps(flags)
        resource_fetch = ""
        capture_player = ""
        if self.resource_reader is not None:
            reader = "globalThis[" + json.dumps(self.resource_reader.global_name) + "]"
            fetch = self.resource_reader.fetch_expression
            option_source = "{..." + option_source + ",fetchResource:" + fetch
            resource_fetch = "options.fetchResource=" + fetch + ";"
            if require_native_sprite:
                # The frozen player calls this immediately before display activation,
                # even if image decoding kept it pending after the bridge closed.
                check = f"()=>{{if(!{reader})throw Error('Native review setup was cancelled');}}"
                option_source += ",releasePreviousOwner:" + check
                resource_fetch += "options.releasePreviousOwner=" + check + ";"
                option_source += ",reviewCamera:true"
                resource_fetch += "options.reviewCamera=true;"
            option_source += "}"
            capture_player = reader + ".player=globalThis.__petNativePlayer;"
        options = ",globalThis," + option_source if flags or self.resource_reader is not None else ""
        invocation = "PetNativePlayer.install(" + json.dumps(config) + options + ")"
        if provenance is None:
            if capture_player:
                invocation += ".then(result=>{" + capture_player + "return result;})"
            return "\n".join(content.decode("utf8") for content in module_bytes.values()) + "\n" + invocation
        payload = {name: base64.b64encode(content).decode("ascii") for name, content in module_bytes.items()}
        # Hash exactly the bytes later decoded and executed, before touching the old player.
        loader = """(async()=>{
const declared=DECLARED,encoded=ENCODED,verified={};
const bytes=value=>Uint8Array.from(atob(value),c=>c.charCodeAt(0));
const digest=async value=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',value)),x=>x.toString(16).padStart(2,'0')).join('');
for(const [name,value]of Object.entries(encoded)){const actual=await digest(bytes(value));if(actual!==declared.sourceModuleHashes[name])throw Error('Local-model module SHA256 mismatch: '+name);verified[name]=actual;}
const manifestSha=await digest(bytes(declared.manifestBase64));if(manifestSha!==declared.sourceManifestSha256)throw Error('Local-model runtimeManifest SHA256 mismatch');
const provenance=Object.freeze({runtimeKind:declared.runtimeKind,selectedPackageRevision:declared.selectedPackageRevision,sourceManifestSha256:manifestSha,sourceModuleHashes:Object.freeze({...verified}),moduleHashes:Object.freeze({...verified})});
for(const [name,value]of Object.entries(encoded))(0,eval)(new TextDecoder().decode(bytes(value))+'\\n//# sourceURL=pet-local-frozen/'+name);
const options={...FLAGS,runtimeProvenance:provenance};
RESOURCE_FETCH
if(options.releasePreviousGlobals){const names=options.releasePreviousGlobals;delete options.releasePreviousGlobals;options.releasePreviousOwner=()=>{for(const name of names)globalThis[name]?.stop();};}
const installed=await PetNativePlayer.install(CONFIG,globalThis,options);
CAPTURE_PLAYER
if(!Object.hasOwn(installed,'sourceManifestSha256')){
 const player=globalThis.__petNativePlayer,originalStatus=player.status.bind(player);
 player.status=()=>({...originalStatus(),...provenance,provenanceAdapter:'runtime-bridge-browser-sha256-status-v1'});
 return {...installed,...provenance,provenanceAdapter:'runtime-bridge-browser-sha256-status-v1'};
}
return installed;
})()"""
        return (loader.replace("DECLARED", json.dumps(provenance), 1)
                .replace("ENCODED", json.dumps(payload), 1).replace("CONFIG", json.dumps(config), 1)
                .replace("FLAGS", json.dumps(flags), 1).replace("RESOURCE_FETCH", resource_fetch, 1)
                .replace("CAPTURE_PLAYER", capture_player, 1))

    def connect(self, dependency_root, *, native_sprite_target=None):
        """Explicit live entry. Does not launch a client or change native selection."""
        if self.transport is not None:
            raise RuntimeError("This bridge is already connected")
        transport_module = _native_transport(dependency_root)
        target = _single_target(transport_module, self.port)
        if native_sprite_target is not None and target["id"] != native_sprite_target:
            raise NativeHostUnavailable("Codex pet window changed before native review")
        transport = transport_module.attach(target, self.port)
        return self._install_transport(transport, target["id"], close_on_error=True,
                                       require_native_sprite=native_sprite_target is not None)

    def connect_existing(self, transport, target_id, dependency_root):
        """Use the existing helper's already selected/attached native target."""
        if self.transport is not None:
            raise RuntimeError("This bridge is already connected")
        return self._install_transport(transport, target_id, close_on_error=False)

    def _install_transport(self, transport, target_id, *, close_on_error, require_native_sprite=False):
        try:
            if require_native_sprite:
                host = transport.evaluate(_HOST_STATE)
                if host["owner"] != "native-sprite" or not host["visible"] or not host["spriteVisible"]:
                    raise NativeHostUnavailable("Native review requires the original visible Codex sprite")
                actual = host["hostId"]
            else:
                actual = transport.evaluate("document.querySelector('[data-codex-pet-state]')?.dataset.codexPetId||null")
            if not self.binding.matches(actual):
                raise NativeHostUnavailable("Unknown native host; selection retained")
            resource_base = "https://petgen.invalid/local-resource/" + uuid4().hex + "/"
            self.resource_reader = NativeResources({resource_base + name: path
                                                    for name, path in self.texture_paths.items()})
            self.resource_reader.install(transport)
            script = self.build_script(resource_base + "model-texture", require_native_sprite=require_native_sprite)
            previous_timeout = transport.socket.gettimeout()
            try:
                transport.socket.settimeout(15)
                result = transport.evaluate(script, await_promise=True)
            finally:
                transport.socket.settimeout(previous_timeout)
        except (Exception, KeyboardInterrupt) as failure:
            # The caller receives the original deployment failure, after closing
            # its own transport/cache. No native selection is changed.
            if self.resource_reader is not None:
                transport.bindings.pop(self.resource_reader.binding_name, None)
                try:
                    try:
                        transport.evaluate(f"{self._owned_player()}?.stop('bridge setup aborted');true")
                    finally:
                        self.resource_reader.close()
                except Exception as cleanup_error:
                    failure.add_note("Native resource reader cleanup failed: " + str(cleanup_error))
                finally:
                    self.resource_reader = None
            if close_on_error:
                try:
                    transport.close()
                except Exception as cleanup_error:
                    failure.add_note("Native transport cleanup failed: " + str(cleanup_error))
            raise
        self.transport = transport
        self.target_id = target_id
        return result

    def _owned_player(self):
        # A later bridge can replace this one using the same host and revision.
        reader = "globalThis[" + json.dumps(self.resource_reader.global_name) + "]"
        current = "globalThis.__petNativePlayer"
        return f"({reader}?.player==={current}?{current}:null)"

    def native_window_bounds(self):
        """Read the target's actual OS window separately from renderer layout."""
        if self.transport is None:
            raise RuntimeError("Bridge is not connected")
        window = self.transport.window_bounds(self.target_id)
        renderer = self.transport.evaluate(f"({{width:innerWidth,height:innerHeight,envelope:{self._owned_player()}?.status().windowEnvelope??null}})")
        return {"targetId": self.target_id, **window, "renderer": renderer,
                "layoutAcknowledged": renderer["envelope"]["layoutAcknowledged"] if renderer["envelope"] else False,
                "nativeWindowBoundsAcknowledged": False}

    def pulse(self, visible=True):
        if self.transport is None:
            raise RuntimeError("Bridge is not connected")
        return self.transport.evaluate(f"{self._owned_player()}?.pulse({json.dumps(bool(visible))})||null")

    def select_action(self, action_id=None):
        """Local player control only; None returns to native-task/input routing."""
        if self.transport is None:
            raise RuntimeError("Bridge is not connected")
        previous_timeout = self.transport.socket.gettimeout()
        try:
            self.transport.socket.settimeout(15)
            return self.transport.evaluate(f"{self._owned_player()}.selectAction({json.dumps(action_id)})", await_promise=True)
        finally:
            self.transport.socket.settimeout(previous_timeout)

    def select_outfit(self, outfit_id):
        if self.transport is None:
            raise RuntimeError("Bridge is not connected")
        if outfit_id == "default" and len(self.scenes) == 1:
            outfit_id = self.default_outfit
        previous_timeout = self.transport.socket.gettimeout()
        try:
            self.transport.socket.settimeout(15)
            return self.transport.evaluate(f"{self._owned_player()}.selectOutfit({json.dumps(outfit_id)})", await_promise=True)
        finally:
            self.transport.socket.settimeout(previous_timeout)

    def select_review_yaw(self, degrees):
        self.transport.evaluate(
            f"""(()=>{{const player={self._owned_player()};
            if(!player?.selectReviewYaw)throw Error('This frozen revision has no native camera review. Build a new revision with the current runtime.');
            player.selectReviewYaw({json.dumps(degrees)});}})()""")

    def start_review_action(self, action_id, yaw, turn_once):
        if self.transport is None:
            raise RuntimeError("Bridge is not connected")
        options = json.dumps(dict(yaw=yaw, turnOnce=turn_once))
        previous_timeout = self.transport.socket.gettimeout()
        try:
            self.transport.socket.settimeout(15)
            return self.transport.evaluate(
                f"""(()=>{{const player={self._owned_player()};
                if(!player?.startReviewAction)throw Error('This frozen revision has no full native action review. Build a new revision with the current runtime.');
                return player.startReviewAction({json.dumps(action_id)},{options});}})()""", await_promise=True)
        finally:
            self.transport.socket.settimeout(previous_timeout)

    def capture_review_view(self):
        return self.transport.evaluate(f"{self._owned_player()}.captureReviewView()")

    def close(self):
        transport, self.transport = self.transport, None
        if transport is None:
            return
        try:
            transport.evaluate(f"{self._owned_player()}?.stop('bridge closed');true")
        finally:
            try:
                if self.resource_reader is not None:
                    self.resource_reader.close()
                    self.resource_reader = None
            finally:
                transport.close()
