"""Build the shared player and offline fitter from the lockfiles in this skill."""
import shutil
import subprocess
import sys

from .project import SKILL_ROOT, sha256


def setup():
    npm = shutil.which('npm')
    if npm is None:
        raise ValueError('Install Node.js 22.12 or later, including npm, to build the VRM player')
    result = {}
    for name in ('vrm-player', 'vrm-fit'):
        directory = SKILL_ROOT / 'assets' / name
        subprocess.run([npm, 'ci', '--no-audit', '--no-fund'], cwd=directory,
                       stdout=sys.stderr, check=True)
        subprocess.run([npm, 'run', 'build'], cwd=directory, stdout=sys.stderr, check=True)
        host = directory / 'dist' / 'host.js'
        result[name] = {'path': str(host.resolve()), 'sha256': sha256(host)}
    return result
