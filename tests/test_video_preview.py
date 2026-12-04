import array
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.video_preview import _audio_track, _mux_audio, _source_audio_clock, _LOSSLESS_RGBA_OUTPUT, VP9_OUTPUT


class VideoPreviewTest(unittest.TestCase):
    def test_audio_clock_matches_original_media_and_ignores_the_terminal_hold(self):
        digest = 'f' * 64
        clip = dict(source='observed-reference', loop=False, sourceStartPtsMs=1250, durationMs=100,
                    frames=[dict(timeMs=0, sourceFrameId=digest + ':40', sourcePtsMs=1250),
                            dict(timeMs=50, sourceFrameId=digest + ':41', sourcePtsMs=1300),
                            dict(timeMs=100, sourceFrameId=digest + ':41', sourcePtsMs=1300)])
        scene = dict(motionURL='motion.json')
        action = 'dance.reference'
        with TemporaryDirectory() as directory:
            root = Path(directory)
            motion_path = root / scene['motionURL']
            motion_path.write_text(json.dumps(dict(actions={action: clip})), encoding='utf-8')
            self.assertEqual(_source_audio_clock(root, scene, None, action, digest), (1250, 100))
            with self.assertRaisesRegex(ValueError, 'original media'):
                _source_audio_clock(root, scene, None, action, '0' * 64)
            clip['frames'][1]['sourcePtsMs'] += 10
            motion_path.write_text(json.dumps(dict(actions={action: clip})), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'continuous source PTS'):
                _source_audio_clock(root, scene, None, action, digest)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg and FFprobe needed')
    def test_lossless_rgba_preserves_independent_colors_and_alpha(self):
        ffmpeg = shutil.which('ffmpeg')
        # Vary channels independently within each 2 x 2 neighborhood.
        rgba = bytes((index * factor + 17) % 256
                     for index in range(32) for factor in (77, 43, 11, 29))
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'lossless.webm'
            pngs = subprocess.check_output(
                [ffmpeg, '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-video_size', '4x4',
                 '-framerate', '60', '-i', '-', '-f', 'image2pipe', '-c:v', 'png', '-'],
                input=rgba)
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'image2pipe', '-framerate', '60', '-i', '-',
                            '-an', *VP9_OUTPUT, *_LOSSLESS_RGBA_OUTPUT, output], input=pngs, check=True)
            decoded = subprocess.check_output(
                [ffmpeg, '-v', 'error', '-c:v', 'libvpx-vp9', '-i', output,
                 '-pix_fmt', 'rgba', '-f', 'rawvideo', '-'])
            self.assertEqual(decoded, rgba)
            report = json.loads(subprocess.check_output(
                ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_packets', '-show_streams',
                 '-show_entries', 'packet=pts,dts:stream=profile:stream_tags=alpha_mode', '-of', 'json', output]))
            self.assertEqual(report['streams'][0]['profile'], 'Profile 1')
            self.assertEqual(report['streams'][0]['tags']['alpha_mode'], '1')
            self.assertEqual([(p['pts'], p['dts']) for p in report['packets']], [(0, 0), (17, 17)])

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg and FFprobe needed')
    def test_original_timestamp_cut_retains_the_picture_and_uses_the_right_tone(self):
        ffmpeg = shutil.which('ffmpeg')

        def media(*args):
            return subprocess.check_output([ffmpeg, '-v', 'error', '-nostdin', *args])

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, picture, output = [root / name for name in ('source.mp4', 'picture.mp4', 'muxed.mp4')]
            media('-f', 'lavfi', '-i', 'color=c=blue:size=32x32:r=60:d=2',
                  '-f', 'lavfi', '-i', 'sine=frequency=200:sample_rate=48000:duration=1',
                  '-f', 'lavfi', '-i', 'sine=frequency=1000:sample_rate=48000:duration=1',
                  '-filter_complex', '[1:a][2:a]concat=n=2:v=0:a=1[tone]',
                  '-map', '0:v:0', '-map', '[tone]', '-c:v', 'mpeg4', '-c:a', 'aac',
                  '-output_ts_offset', '2', source)
            media('-i', source, '-map', '0:v:0', '-t', '1', '-c:v', 'copy', picture)

            offset, end, codec = _audio_track(source, 3000)
            mode = _mux_audio(ffmpeg, picture, source, output, duration=1,
                              offset=offset, end=end, codec=codec, hidden=0)
            self.assertEqual(mode, 'aac')
            self.assertEqual(media('-i', picture, '-map', '0:v:0', '-c:v', 'copy', '-f', 'streamhash', '-'),
                             media('-i', output, '-map', '0:v:0', '-c:v', 'copy', '-f', 'streamhash', '-'))
            pcm = media('-i', output, '-map', '0:a:0', '-f', 's16le', '-')
            samples = array.array('h', pcm)
            self.assertLessEqual(abs(len(samples) - 48000), 1024)
            central = samples[12000:36000]
            upward_crossings = sum(left <= 0 < right for left, right in zip(central, central[1:]))
            self.assertAlmostEqual(upward_crossings, 500, delta=3)


if __name__ == '__main__':
    unittest.main()
