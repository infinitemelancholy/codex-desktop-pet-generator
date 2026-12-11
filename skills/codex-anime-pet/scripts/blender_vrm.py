"""Run inside Blender with the VRM Add-on enabled: --python blender_vrm.py -- input output."""
from pathlib import Path
import sys

import bpy


def main():
    source, output = [Path(arg).resolve() for arg in sys.argv[sys.argv.index('--')+1:]]
    formats = source.suffix.lower(), output.suffix.lower()
    if formats == ('.vrm','.blend'):
        bpy.ops.wm.read_factory_settings(use_empty=True)
    elif formats == ('.blend','.vrm'):
        bpy.ops.wm.open_mainfile(filepath=str(source))
    else:
        raise ValueError('Supply a .vrm and a .blend path, or a .blend and a .vrm path')
    import addon_utils
    addons = [item.__name__ for item in addon_utils.modules() if item.bl_info.get('name') == 'VRM format']
    if len(addons) != 1:
        raise RuntimeError('Install one VRM Add-on for Blender in the current Blender installation')
    addon_utils.enable(addons[0], default_set=True)
    if formats == ('.vrm','.blend'):
        if 'FINISHED' not in bpy.ops.import_scene.vrm(filepath=str(source)):
            raise RuntimeError('VRM import was cancelled')
        if not any(o.type == 'ARMATURE' for o in bpy.context.scene.objects):
            raise RuntimeError('Imported model has no editable armature')
        bpy.ops.file.pack_all()
        if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(output),compress=True):
            raise RuntimeError('Could not save the editable character')
    else:
        if 'FINISHED' not in bpy.ops.export_scene.vrm(filepath=str(output)):
            raise RuntimeError('VRM export was cancelled')


if __name__ == '__main__':
    main()
