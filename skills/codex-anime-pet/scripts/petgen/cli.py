"""Conversation-driven local project CLI; model tools run in Codex itself."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

from . import project
from .project_lock import project_write_lock


NATIVE_WRITERS = {'review-native', 'install', 'rollback'}
PROJECT_WRITERS = {'import', 'prepare', 'attach', 'build', 'assemble', 'record-evidence'} | NATIVE_WRITERS


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest='command', required=True)
    chat = commands.add_parser('from-chat', help='Build a chibi pet from the two conversation attachments')
    chat.add_argument('--image', type=Path, required=True)
    chat.add_argument('--video', type=Path, required=True)
    chat.add_argument('--workspace', type=Path, help='Defaults to a private directory for this attachment pair')
    chat.add_argument('--body', choices=('humanoid', 'compact'), help='Use compact for a single head and torso silhouette')
    chat.add_argument('--sheet', type=Path, help='Reviewed cutouts produced by the image tool')
    chat.add_argument('--expressions', type=Path, help='Reviewed three by two PNG expression sheet')
    chat.add_argument('--face', type=float, nargs=9, metavar='PX',
                      help='Override automatic detection with eye centres, mouth centre, eye radii and mouth half width in the cropped face texture')
    chat.add_argument('--proportions', type=float, nargs=3, metavar=('A', 'B', 'C'),
                      help='Chin, hem, hair tip y or compact shoulder y, body base y, arm length. Fractions of height')
    subject = chat.add_mutually_exclusive_group()
    subject.add_argument('--actor-track-id')
    subject.add_argument('--selection', type=Path, help='Reviewed per-frame subject selection')
    init = commands.add_parser('init', help='Create a private repository-external project')
    init.add_argument('--workspace', required=True, type=Path)
    init.add_argument('--style', default='chibi25d', choices=project.STYLES)
    init.add_argument('--name', default='Anime pet')
    commands.add_parser('inspect-host', help='Read the selected Codex pet host ID and Windows bounds')
    commands.add_parser('vrm-setup', help='Build the player and offline fitter in the installed skill')
    image = commands.add_parser('image-model', help='Build a VRM humanoid from a registered set of image layers')
    image.add_argument('--parts', type=Path, required=True, help='Image parts, landmarks and depth settings JSON')
    image.add_argument('--rig', type=Path, help='Use one registered skeleton for several outfits')
    image.add_argument('--output', type=Path, required=True)
    paint = commands.add_parser('vrm-retexture', help='Apply a PNG to an existing VRM material')
    paint.add_argument('--input', type=Path, required=True)
    paint.add_argument('--material', required=True)
    paint.add_argument('--texture', type=Path, required=True)
    paint.add_argument('--output', type=Path, required=True)
    inspect_parts = commands.add_parser('vrm-review-parts', help='Render each part of a frozen outfit in isolation and in the full character')
    inspect_parts.add_argument('--library', type=Path, required=True)
    inspect_parts.add_argument('--revision', required=True)
    inspect_parts.add_argument('--outfit', required=True)
    inspect_parts.add_argument('--output', type=Path, required=True)
    inspect_parts.add_argument('--action')
    inspect_parts.add_argument('--time', type=float, default=0.)
    solid = commands.add_parser('vrm-review-solid', help='Measure probe vertices inside a closed posed surface')
    solid.add_argument('--library', type=Path, required=True)
    solid.add_argument('--revision', required=True)
    solid.add_argument('--outfit', required=True)
    solid.add_argument('--action', required=True)
    solid.add_argument('--times', type=float, nargs='+', required=True)
    solid.add_argument('--solid-slots', type=int, nargs='+', required=True)
    solid.add_argument('--probe-slots', type=int, nargs='+', required=True)
    solid.add_argument('--output', type=Path)
    reference = commands.add_parser('vrm-reference-motion', help='Convert reviewed video observations to VRM Animation')
    reference.add_argument('--observations', type=Path, required=True, help='JSON from analyze-motion')
    reference.add_argument('--model', type=Path, required=True, help='Rest skeleton from the character VRM')
    reference.add_argument('--output', type=Path, required=True)
    reference.add_argument('--stabilize', action='store_true', help='Reduce jumps within a continuous shot')
    reference.add_argument('--weight-shift', action='store_true',
                           help='Stabilize frontal dance, recover support, shoulder turn and wrist follow-through')
    reference.add_argument('--broad-feet', action='store_true', help='Fit projected toe-out on broad feet')
    reference.add_argument('--score-threshold', type=float, default=.45)
    actor = reference.add_mutually_exclusive_group()
    actor.add_argument('--actor-track-id', help='Track ID of the selected dancer')
    actor.add_argument('--selection', type=Path, help='JSON object mapping source frame IDs to detection indices or null')
    fit_motion = commands.add_parser('vrm-fit-motion', help='Bake a standard VRMA candidate for one model offline')
    fit_motion.add_argument('--library', type=Path, required=True)
    fit_motion.add_argument('--revision', required=True)
    fit_motion.add_argument('--outfit', required=True)
    fit_motion.add_argument('--action', required=True)
    fit_motion.add_argument('--output', type=Path, required=True)
    fitting = fit_motion.add_mutually_exclusive_group()
    fitting.add_argument('--front-contact', action='store_true', help='Fit hands against the chest-facing body surface')
    fitting.add_argument('--first-pass', type=Path, help='Reuse an existing contact fit for this exact model and source motion')
    for operation in ('vrm-build', 'vrm-preview', 'vrm-window', 'vrm-card', 'vrm-export', 'vrm-activate', 'vrm-rollback', 'vrm-native'):
        cmd = commands.add_parser(operation, help='Manage a local VRM 1.0 character library')
        cmd.add_argument('--library', type=Path, required=True)
        if operation == 'vrm-build':
            cmd.add_argument('--model', nargs=2, action='append', required=True, metavar=('OUTFIT', 'FILE'))
            cmd.add_argument('--face', nargs=10, action='append', default=[], metavar='VALUE',
                             help='Outfit ID and nine texture coordinates as in from-chat --face')
            cmd.add_argument('--expressions', nargs=2, action='append', default=[], metavar=('OUTFIT','PNG'))
            cmd.add_argument('--action', nargs=3, action='append', required=True, metavar=('ID', 'LABEL', 'FILE'))
            cmd.add_argument('--fit', nargs=3, action='append', default=[], metavar=('OUTFIT','ACTION','FILE'),
                             help='Optional VRMA fitted offline to this exact model and source action')
        if operation == 'vrm-card':
            for option in ('id', 'name', 'description', 'outfit'):
                cmd.add_argument('--' + option, required=True)
            cmd.add_argument('--output', type=Path, required=True, help='Parent directory for a new local companion')
            cmd.add_argument('--layout', choices=('codex', 'work-pets'), default='codex',
                             help='Use the local hatch-pet neutral slot or the six-cell Work Pets idle row')
        if operation in ('vrm-preview', 'vrm-export', 'vrm-activate', 'vrm-card'):
            cmd.add_argument('--revision', required=True)
        if operation == 'vrm-export':
            cmd.add_argument('--outfit',required=True)
            cmd.add_argument('--action',required=True)
            cmd.add_argument('--output',type=Path,required=True)
            cmd.add_argument('--size',nargs=2,type=int,metavar=('WIDTH','HEIGHT'),default=(1920,1080))
            cmd.add_argument('--fps',type=int,default=60)
        if operation == 'vrm-preview':
            cmd.add_argument('--port', type=int, default=0)
        if operation == 'vrm-window':
            cmd.add_argument('--revision', help='Defaults to the active revision at launch')
            cmd.add_argument('--outfit')
            cmd.add_argument('--size', nargs=2, type=int, metavar=('WIDTH','HEIGHT'), default=(240,280))
        if operation == 'vrm-native':
            cmd.add_argument('--host', required=True)
            cmd.add_argument('--outfit')
            cmd.add_argument('--size', nargs=2, type=int, metavar=('WIDTH', 'HEIGHT'))
            cmd.add_argument('--port', type=int, default=49305)
            cmd.add_argument('--stop-file', type=Path, help='Exit and restore the sprite when this file appears')
    closure = commands.add_parser('close-limb-cuts', help='Restore the body underneath separately rigged limbs')
    closure.add_argument('--model', required=True, type=Path, help='Registered model with detached limb shells')
    closure.add_argument('--reference', required=True, type=Path, help='Corresponding uncut registered model')
    closure.add_argument('--owner', required=True, action='append', type=int, help='Removed limb owner, repeatable')
    closure.add_argument('--output', required=True, type=Path, help='New closed model NPZ for build --model')
    segment = commands.add_parser('segment', help='Create a reviewable part-owner mask from the registered picture and semantic descriptor')
    segment.add_argument('--project', required=True, type=Path)
    segment.add_argument('--image', required=True, help='Registered character or surface image ID')
    segment.add_argument('--descriptor', required=True, type=Path)
    segment.add_argument('--output', required=True, type=Path, help='Destination .npy owner map for build --owner-mask')
    segment.add_argument('--outfit', default='default')
    segment.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    segment.add_argument('--corrections', type=Path, help='Apply reviewed, source-matched part mask corrections')
    segment.add_argument('--refine', action='store_true', help='Use a second SAM pass guided by the reviewed point prompts')
    segment.add_argument('--external-root', type=Path, help='Optional existing SAM 2 installation and model cache')
    for name in ('import', 'status', 'prepare', 'analyze-motion', 'attach', 'build', 'assemble', 'check',
                 'record-evidence', 'preview', 'audit-appearance', 'render-video', 'package', 'review-native', 'install', 'rollback'):
        command = commands.add_parser(name)
        command.add_argument('--project', required=True, type=Path)
        if name == 'import':
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument('--file', type=Path)
            source.add_argument('--url', help='Public web link to a motion reference video')
            command.add_argument('--role', choices=('character', 'motion', 'surface', 'underlayer', 'descriptor', 'source'), default='character')
            command.add_argument('--character', help='Character ID. Set it on the first import.')
            command.add_argument('--outfit', default='default')
            command.add_argument('--origin', choices=('uploaded', 'generated', 'derived'), default='uploaded')
            command.add_argument('--source-reference', action='append', default=[],
                                 help='Imported source reference ID for a local file; repeat for each ancestor')
            command.add_argument('--tool-receipt', help='Tool return receipt or saved receipt reference')
        elif name == 'prepare':
            command.add_argument('--surface-target', help='View, isolated surface, or occluding part to remove for an underlayer')
            command.add_argument('--kind', choices=('canonical', 'missing-surfaces', 'underlayer', 'semantics', 'motion'), default='missing-surfaces')
            command.add_argument('--character', help='Existing project character ID')
            command.add_argument('--outfit', default='default')
            command.add_argument('--motion-reference', help='Selected imported motion reference ID')
            command.add_argument('--image-reference', action='append', default=[],
                                 help='Eligible image reference ID. Repeat in order with the primary design first.')
            command.add_argument('--heads-tall', type=float, help='Target standing proportion for canonical art in head lengths')
        elif name == 'analyze-motion':
            command.add_argument('--pose-depth', choices=('off', 'auto', 'required'), default='off',
                                 help='Use the optional cached body-depth estimator with matched 2D observations')
            command.add_argument('--reference', required=True, help='Imported motion reference ID')
            command.add_argument('--output', required=True, type=Path, help='Output numeric observations JSON')
            command.add_argument('--first-frame', type=int, help='First source frame index, inclusive and zero-based')
            command.add_argument('--last-frame', type=int, help='Last source frame index, inclusive and zero-based')
            command.add_argument('--subject-region', type=int, nargs=4, metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'),
                                 help='Reviewed subject region in decoded image pixels, with right and bottom exclusive')
        elif name == 'attach':
            command.add_argument('--request', required=True)
            command.add_argument('--artifact', required=True, type=Path)
            command.add_argument('--review', choices=('unrun', 'passed', 'failed'), default='unrun')
            command.add_argument('--tool-receipt', help='Tool return receipt or saved receipt reference')
        elif name == 'build':
            command.add_argument('--image', required=True, help='Imported source reference ID')
            command.add_argument('--descriptor', required=True, type=Path)
            command.add_argument('--owner-mask', required=True, type=Path)
            command.add_argument('--outfit', default='default')
            command.add_argument('--max-cell-size', type=int, default=12)
            command.add_argument('--position-stream', type=Path, help='Authored actor-clock snapshots or action-keyed world geometry for the exact frozen --model vertex order')
            model_source=command.add_mutually_exclusive_group()
            model_source.add_argument('--views', type=Path, help='Registered same-character/outfit view specification JSON')
            model_source.add_argument('--model', type=Path, help='Validated fixed model/rig NPZ; reuse geometry, UV and skin without reconstruction')
        elif name == 'assemble':
            command.add_argument('--outfit', required=True, action='append', metavar='OUTFIT=REVISION',
                                 help='Repeat in desired order; the first outfit is the explicit default')
            command.add_argument('--revision', help='New candidate revision; existing revisions are preserved')
        elif name in ('check', 'record-evidence', 'preview', 'audit-appearance', 'render-video', 'package', 'review-native', 'install', 'rollback'):
            command.add_argument('--revision', required=name != 'check')
            if name == 'audit-appearance':
                command.add_argument('--outfit', help='Outfit ID in the frozen revision')
                command.add_argument('--action', default='idle', help='Action ID in the frozen revision')
                command.add_argument('--yaw', type=float, action='append', help='Camera angle in degrees, repeatable')
                clock = command.add_mutually_exclusive_group()
                clock.add_argument('--samples', type=int, default=9, help='Sample count per angle across the action')
                clock.add_argument('--time-ms', type=float, action='append', help='Exact action time in milliseconds, repeatable')
                clock.add_argument('--source-exposures', action='store_true', help='Audit every frozen source exposure at explicit --yaw angles')
                command.add_argument('--output', type=Path, help='New local directory for captured frames and report')
                command.add_argument('--browser', type=Path, help='Chrome or Edge executable')
            if name == 'check':
                command.add_argument('--require', choices=('resources', 'installable', 'accepted'), default='resources',
                                     help='Exit successfully only when the selected level passes. Accepted includes post-install checks and user acceptance.')
            if name == 'record-evidence':
                from .quality import STATES
                command.add_argument('--gate', required=True, action='append',
                                     help='Exact quality gate ID; repeat when the same evidence covers multiple gates')
                command.add_argument('--status', choices=STATES, required=True)
                command.add_argument('--evidence', type=Path, action='append', default=[],
                                     help='Reviewed local evidence file; repeat for multiple files')
                command.add_argument('--note', default='', help='Review result or blocker description')
            if name == 'preview':
                command.add_argument('--port', type=int, default=0)
                command.add_argument('--no-open', action='store_true',
                                     help='Print the local URL and serve it without launching the default browser')
            if name == 'render-video':
                command.add_argument('--output', required=True, type=Path, help='Destination MP4 or transparent WebM')
                command.add_argument('--alpha', action='store_true', help='Render the actor with a transparent background to WebM')
                command.add_argument('--lossless-rgba', action='store_true',
                                     help='Export transparent WebM with lossless RGB and alpha using VP9 Profile 1')
                command.add_argument('--action', default='idle')
                command.add_argument('--outfit')
                command.add_argument('--yaw', type=float, default=0, help='Fixed camera angle in degrees; whole turns wrap')
                command.add_argument('--audio-source', type=Path,
                                     help='Include audio from the original local video used for this source-timed action')
                command.add_argument('--seconds', type=float, help='Duration in seconds; defaults to one complete clip')
                command.add_argument('--browser', type=Path, help='Chrome or Edge executable')
            if name == 'review-native':
                command.add_argument('--seconds', type=float, default=15, help='Observation seconds per view, or extra timeout allowance per full action')
                command.add_argument('--action', help='Review this named action after readiness')
                command.add_argument('--outfit', help='Select this outfit after readiness')
                command.add_argument('--yaw', type=float, action='append', default=[],
                                     help='Fixed camera angle in degrees. Repeat for several views; with --turn-once this is the start angle.')
                command.add_argument('--full-action', action='store_true',
                                     help='Draw a complete named action and its return to the default pose, once per view')
                command.add_argument('--turn-once', action='store_true',
                                     help='Rotate 360 degrees over the authored action clock; requires --full-action')
            if name in ('package', 'review-native', 'install'):
                command.add_argument('--host-id', required=True, help='Existing Codex host ID, separate from character ID')
    return result


def dispatch(args):
    if args.command == 'from-chat':
        from .chat import run
        return run(args.image, args.video, workspace=args.workspace, sheet=args.sheet,
                   body=args.body, face=args.face, expressions=args.expressions, proportions=args.proportions,
                   actor=args.actor_track_id, selection=args.selection)
    if args.command == 'vrm-setup':
        from .vrm_setup import setup
        return setup()
    if args.command == 'image-model':
        from .image_model import build
        return build(args.parts, args.output, args.rig)
    if args.command.startswith('vrm-'):
        if args.command == 'vrm-reference-motion':
            from .vrm_reference_motion import build_motion
            selection = json.loads(args.selection.read_bytes()) if args.selection else None
            if args.selection and not isinstance(selection, dict):
                raise ValueError('--selection requires a JSON object indexed by source frame ID')
            return build_motion(args.observations, args.model, args.output,
                                actor_track_id=args.actor_track_id, selection=selection, stabilize=args.stabilize,
                                weight_shift=args.weight_shift,
                                broad_feet=args.broad_feet, score_threshold=args.score_threshold)
        if args.command == 'vrm-review-solid':
            from .vrm_solid_review import review
            return review(args.library, args.revision, args.outfit, args.action, args.times,
                          args.solid_slots, args.probe_slots, args.output)
        if args.command == 'vrm-fit-motion':
            from .vrm_fit_motion import fit_motion
            return fit_motion(args.library, args.revision, args.outfit, args.action, args.output,
                              first_pass=args.first_pass, front_contact=args.front_contact)
        if args.command == 'vrm-review-parts':
            from .vrm_part_review import review
            return review(args.library, args.revision, args.outfit, args.output, args.action, args.time)
        if args.command == 'vrm-retexture':
            from .vrm_material import retexture
            return retexture(args.input, args.material, args.texture, args.output)
        from . import vrm_library
        if args.command == 'vrm-build':
            return vrm_library.build(args.library, args.model, args.action, fits=args.fit,
                                     faces={name: list(map(float, values)) for name, *values in args.face},
                                     expressions=dict(args.expressions))
        if args.command == 'vrm-preview':
            return vrm_library.preview(args.library, args.revision, args.port)
        if args.command == 'vrm-card':
            from .vrm_card import build_card
            return build_card(args.library, args.revision, args.outfit, args.output,
                              args.id, args.name, args.description, layout=args.layout)
        if args.command == 'vrm-export':
            from .vrm_export import export_video
            return export_video(args.library,args.revision,args.outfit,args.action,args.output,*args.size,args.fps)
        if args.command == 'vrm-window':
            return vrm_library.window(args.library, args.revision, args.outfit, args.size)
        if args.command == 'vrm-native':
            from .vrm_native import watch
            return watch(args.library, args.host, args.outfit, args.size, args.port, args.stop_file)
        return vrm_library.select(args.library, getattr(args, 'revision', None))
    if args.command == 'init':
        root, document = project.create_project(args.workspace, args.style, args.name)
        return dict(projectRoot=str(root), project=document)
    if args.command == 'import':
        if args.url:
            if args.role != 'motion' or args.origin != 'uploaded':
                raise ValueError('--url imports a user-specified motion reference only; use --role motion')
            if args.source_reference:
                raise ValueError('--source-reference requires --file')
            from .reference_url import import_motion_url
            return import_motion_url(args.project, args.url, character_id=args.character, outfit_id=args.outfit)
        return project.import_reference(args.project, args.file, role=args.role,
                    character_id=args.character, outfit_id=args.outfit,
                    origin=args.origin, references=args.source_reference, receipt=args.tool_receipt)
    if args.command == 'status':
        return project.project_status(args.project)
    if args.command == 'inspect-host':
        from .runtime_bridge import inspect_host
        return inspect_host(project.SKILL_ROOT / 'assets/runtime')
    if args.command == 'prepare':
        return project.prepare_request(args.project, kind=args.kind,
                    character_id=args.character, outfit_id=args.outfit, motion_reference_id=args.motion_reference,
                    image_reference_ids=args.image_reference, heads_tall=args.heads_tall,
                    surface_target=args.surface_target)
    if args.command == 'analyze-motion':
        from .motion_reference import analyze_project_motion
        return analyze_project_motion(args.project, args.reference, args.output,
                                      first_frame=args.first_frame, last_frame=args.last_frame,
                                      subject_region=args.subject_region, pose_depth=args.pose_depth)
    if args.command == 'attach':
        return project.attach_artifact(args.project, args.request, args.artifact,
                    review=args.review, receipt=args.tool_receipt)
    if args.command == 'close-limb-cuts':
        from .detached_surface import save_closed_model
        return save_closed_model(args.model, args.reference, args.owner, args.output)
    if args.command == 'segment':
        from .segmentation import segment_project
        return segment_project(args.project, args.image, args.descriptor, args.output, outfit_id=args.outfit,
                               device=args.device, external_root=args.external_root,
                               corrections_path=args.corrections, refine=args.refine)
    if args.command == 'build':
        from .compilation import build_project
        return build_project(args.project, args.image, args.descriptor, args.owner_mask,
                             outfit_id=args.outfit, max_cell_size=args.max_cell_size,
                             view_specification=args.views, frozen_model=args.model, position_stream=args.position_stream)
    if args.command == 'assemble':
        from .assembly import assemble_builds
        outfits = {}
        for value in args.outfit:
            outfit, separator, revision = value.partition('=')
            if not separator or not outfit or not revision:
                raise ValueError('--outfit requires OUTFIT=REVISION')
            if outfit in outfits:
                raise ValueError('Duplicate outfit mapping: '+outfit)
            outfits[outfit] = revision
        _, document = project.load_project(args.project)
        if args.revision is not None and any(record['revision'] == args.revision for record in document['builds']):
            raise ValueError('Build revision already registered: '+args.revision)
        result = assemble_builds(args.project, outfits, revision=args.revision)
        root, document = project.load_project(args.project)
        record = result['buildRecord']
        if any(item['revision'] == record['revision'] for item in document['builds']):
            raise ValueError('Build revision already registered: '+record['revision'])
        document['builds'].append(record)
        project.write_json(root / 'project.json', document)
        result['projectRecordUpdated'] = True
        return result
    if args.command == 'check':
        from .compilation import check_build
        return check_build(args.project, revision=args.revision)
    if args.command == 'audit-appearance':
        if args.source_exposures:
            from .stream_audit import audit_source_exposures
            return audit_source_exposures(args.project, args.revision, outfit=args.outfit, action_id=args.action,
                                          output=args.output, yaw_degrees=args.yaw, browser=args.browser)
        from .render_audit import audit_appearance
        return audit_appearance(args.project, args.revision, outfit=args.outfit, action_id=args.action,
                                output=args.output, yaw_degrees=args.yaw, samples=args.samples,
                                time_ms=args.time_ms, browser=args.browser)
    if args.command == 'record-evidence':
        from .deployment import record_build_evidence
        return record_build_evidence(args.project, args.revision, args.gate, args.status,
                                     evidence=args.evidence, note=args.note)
    if args.command == 'preview':
        from .deployment import serve_preview
        return serve_preview(args.project, args.revision, port=args.port, open_browser=not args.no_open)
    if args.command == 'render-video':
        from .video_preview import render_video
        return render_video(args.project, args.revision, args.output, action_id=args.action,
                            outfit_id=args.outfit, seconds=args.seconds, browser=args.browser, alpha=args.alpha,
                            yaw=args.yaw, audio_source=args.audio_source, lossless_rgba=args.lossless_rgba)
    if args.command == 'package':
        from .deployment import package_build
        return package_build(args.project, args.revision, args.host_id)
    if args.command == 'review-native':
        from .deployment import review_native
        return review_native(args.project, args.revision, args.host_id,
                             seconds=args.seconds, outfit=args.outfit, action=args.action, yaws=args.yaw,
                             full_action=args.full_action, turn_once=args.turn_once)
    if args.command == 'install':
        from .deployment import install_build
        return install_build(args.project, args.revision, args.host_id)
    if args.command == 'rollback':
        from .deployment import rollback_install
        return rollback_install(args.project, args.revision)
    raise ValueError('Unknown command: '+args.command)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        with ExitStack() as stack:
            if args.command in PROJECT_WRITERS:
                stack.enter_context(project_write_lock(args.project))
            if args.command in NATIVE_WRITERS:
                project.DATA_ROOT.mkdir(parents=True, exist_ok=True)
                stack.enter_context(project_write_lock(project.DATA_ROOT, lock_name='.native-host.lock',
                                                       activity='the native Codex host'))
            result = dispatch(args)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(f'{args.command} failed: {error}', file=sys.stderr)
        return 1
    except StopIteration:
        print(f'{args.command} failed: requested project record was not found', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if args.command == 'preview':
            return 130
        if args.command != 'review-native':
            raise
        print('Native review interrupted. See the revision’s native-review evidence directory.', file=sys.stderr)
        return 130
    # Escaped JSON survives Windows pipes even when the consumer uses a different code page.
    print(json.dumps(result, ensure_ascii=not sys.stdout.isatty(), indent=2, allow_nan=False, default=str))
    if args.command == 'audit-appearance' and result['status'] != 'pass':
        return 2
    if args.command == 'check':
        if not result['resourceHashesPassed']:
            return 1
        if args.require == 'installable' and not result['installable']:
            return 1
        if args.require == 'accepted' and not (result['quality']['allRequiredGatesPassed']
                                               and result['quality']['userAccepted'] == 'passed'):
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
