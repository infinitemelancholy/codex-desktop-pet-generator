from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.hair_cycle import simulate_hair_cycle


def cycle():
    times = np.linspace(0., 2., 81)
    phase = np.sin(times * np.pi)
    phase[-1] = 0.
    rotations = Rotation.from_euler('z', 8 * phase, degrees=True).as_matrix()
    positions = np.column_stack([1.5 * phase, np.zeros_like(times), np.zeros_like(times)])
    guide = np.array([[0., 0., 0.], [0., -4., 0.], [0., -8., 0.]])
    return times, rotations, positions, guide


class HairCycleTest(unittest.TestCase):
    def test_closed_guides_move_without_a_jump_or_length_change(self):
        times, rotations, positions, guide = cycle()
        result, residuals = simulate_hair_cycle(times, rotations, positions, guide, period=2.)
        rigid = guide @ rotations.transpose(0, 2, 1) + positions[:, None]
        np.testing.assert_array_equal(result[0], result[-1])
        np.testing.assert_allclose(result[:, 0], rigid[:, 0], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(np.diff(result, axis=1), axis=2), 4., atol=1e-12)
        self.assertGreater(np.max(np.linalg.norm((result - rigid)[:, -1], axis=1)), .3)
        self.assertGreater(np.linalg.norm(result[0, -1] - rigid[0, -1]), .05)
        elapsed = times[1] - times[0]
        np.testing.assert_allclose((result[-1] - result[-2]) / elapsed,
                                   (result[1] - result[0]) / elapsed, atol=.55)
        np.testing.assert_array_equal(residuals, 0.)

    def test_cuts_and_held_exposures_use_the_declared_input_clock(self):
        times, rotations, positions, guide = cycle()
        held = np.zeros(len(times), dtype=bool)
        held[8:18] = True
        cut = np.zeros(len(times), dtype=bool)
        cut[35] = True
        held[35] = True
        result, _ = simulate_hair_cycle(times, rotations, positions, guide, period=2., hold=held, reset=cut)
        free, _ = simulate_hair_cycle(times, rotations, positions, guide, period=2., reset=cut)
        np.testing.assert_array_equal(result[0], result[-1])
        np.testing.assert_allclose(result[35], guide @ rotations[35].T + positions[35], atol=1e-12)
        self.assertGreater(np.max(np.abs(result[8:18] - free[8:18])), .01)
        positions[-1, 0] += 1
        self.assertIsNone(simulate_hair_cycle(times, rotations, positions, guide, period=2.))
        cut[0] = True
        explicit_cut, _ = simulate_hair_cycle(times, rotations, positions, guide, period=2., reset=cut)
        np.testing.assert_array_equal(explicit_cut[0], guide)
        self.assertFalse(np.array_equal(explicit_cut[0], explicit_cut[-1]))

    def test_a_tracked_body_capsule_keeps_its_contact_response_through_the_cycle(self):
        times, rotations, positions, guide = cycle()
        rotations[:] = np.eye(3)
        positions[:] = 0.
        capsule_positions = np.zeros_like(positions)
        capsule_positions[:, 0] = .65 + .45 * np.sin(times * np.pi)
        capsule_positions[-1] = capsule_positions[0]
        bodies = np.empty((len(times), 1, 7))
        bodies[:, 0, :3] = capsule_positions + [0., -7., 0.]
        bodies[:, 0, 3:6] = capsule_positions + [0., -4., 0.]
        bodies[:, 0, 6] = .55
        constrained, residuals = simulate_hair_cycle(
            times, rotations, positions, guide, period=2., capsules=bodies
        )
        free, _ = simulate_hair_cycle(times, rotations, positions, guide, period=2.)
        np.testing.assert_array_equal(constrained[0], constrained[-1])
        np.testing.assert_allclose(np.linalg.norm(np.diff(constrained, axis=1), axis=2), 4., atol=1e-12)
        self.assertGreater(np.max(np.linalg.norm(constrained - free, axis=2)), .1)
        self.assertGreater(np.ptp(constrained[:, -1, 0]), .1)
        self.assertTrue(np.all(np.isfinite(residuals)))
        self.assertEqual(residuals[0], residuals[-1])


if __name__ == '__main__':
    unittest.main()
