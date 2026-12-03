import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.video_preview import _ALPHA_VIDEO_FILTER
from petgen.webm_alpha import LOSSLESS_PLANE, VP9_OUTPUT, _stage_webm, mux_lossless_alpha


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg and FFprobe needed')
class WebmAlphaTest(unittest.TestCase):
    def setUp(self):
        self.ffmpeg = shutil.which('ffmpeg')
        encoders = subprocess.check_output([self.ffmpeg, '-v', 'error', '-encoders'])
        if b'libvpx-vp9' not in encoders:
            self.skipTest('FFmpeg needs libvpx-vp9')
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        self.color, self.alpha, self.output = [root / name for name in ('color.webm', 'alpha.webm', 'output.webm')]

    def ff(self, *args, data=None):
        return subprocess.check_output([self.ffmpeg, '-v', 'error', '-nostdin', *args], input=data)

    def encode(self, frames, different_keyframes=False):
        alpha_inputs = [bytes((x+i) % 256 for x in range(256)) for i in range(frames)]
        rgba = bytes(channel for frame in alpha_inputs for a in frame
                     for channel in ((a*17) % 256, (a*39) % 256, (a*7) % 256, a))
        color_keys = ['-force_key_frames', '0,0.25'] if different_keyframes else []
        alpha_keys = ['-g', '120', '-keyint_min', '120'] if different_keyframes else []
        self.ff('-f', 'rawvideo', '-pixel_format', 'rgba', '-video_size', '16x16', '-framerate', '60', '-i', '-',
                '-filter_complex', _ALPHA_VIDEO_FILTER,
                '-map', '[packed]', '-an', *VP9_OUTPUT, '-pix_fmt', 'yuva420p', '-crf', '18', *color_keys, self.color,
                '-map', '[plane]', '-an', *VP9_OUTPUT, *LOSSLESS_PLANE, *alpha_keys, self.alpha, data=rgba)
        return alpha_inputs

    def native_alpha(self, path, *, seek=None):
        start = ['-ss', str(seek)] if seek is not None else []
        end = ['-frames:v', '1'] if seek is not None else []
        return self.ff(*start, '-c:v', 'libvpx-vp9', '-i', path, *end,
                       '-vf', 'alphaextract', '-f', 'rawvideo', '-pix_fmt', 'gray', '-')

    def color_and_packets(self, path):
        data = subprocess.check_output([shutil.which('ffprobe'), '-v', 'error', '-show_packets',
                                       '-show_data_hash', 'sha256', '-show_entries',
                                       'packet=pts,dts,duration,data_hash', '-of', 'json', path])
        packets = json.loads(data)['packets']
        return [tuple(row[k] for k in ('pts', 'dts', 'duration', 'data_hash')) for row in packets]

    def test_single_frame_full_alpha_and_original_color(self):
        alpha = self.encode(1)
        mux_lossless_alpha(self.ffmpeg, self.color, self.alpha, self.output, frames=1, hidden=0)
        self.assertEqual(self.native_alpha(self.output), alpha[0])
        self.assertEqual(self.color_and_packets(self.output), self.color_and_packets(self.color))

    def test_mismatched_keyframes_realign_without_changing_color_or_alpha(self):
        alpha = self.encode(73, different_keyframes=True)
        self.assertFalse(_stage_webm(self.color, self.alpha, self.output, 73))
        self.assertFalse(self.output.exists())
        mux_lossless_alpha(self.ffmpeg, self.color, self.alpha, self.output, frames=73, hidden=0)
        self.assertEqual(self.native_alpha(self.output), b''.join(alpha))
        self.assertEqual(self.color_and_packets(self.output), self.color_and_packets(self.color))
        self.assertEqual(self.native_alpha(self.output, seek=.25), alpha[15])
        self.assertEqual(self.native_alpha(self.output, seek=1.2), alpha[-1])

    def test_incomplete_plane_fails_without_publishing(self):
        self.encode(1)
        with self.assertRaisesRegex(ValueError, 'packet clocks differ'):
            mux_lossless_alpha(self.ffmpeg, self.color, self.alpha, self.output, frames=2, hidden=0)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.with_name('alpha-additions.webm').exists())
