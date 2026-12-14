"""Check the LUM1 conversion against small trajectories with known answers."""
from struct import unpack
from unittest import TestCase, main

import numpy as np

from prepare import encode_track


class TrackConversionTests(TestCase):
    def test_corner_between_samples(self):
        # Source columns are Z, X, Y (mm), then time (ms). The bend at 3 ms
        # falls between display samples. Speed must include both original legs.
        track = np.array([
            [2.0, -1.00, 1.00, 2],
            [2.0, -0.97, 1.00, 3],
            [2.0, -0.97, 1.12, 6],
        ])
        start, stop, speed, *xyz = unpack("<BBH9h", encode_track(track))
        self.assertEqual((start, stop), (1, 3))  # inclusive 2 ms grid
        self.assertEqual(speed, 3750)  # 0.15 mm / 0.004 s = 37.50 mm/s
        # At 4 ms the bubble is one third of the way along the Y leg.
        self.assertEqual(xyz, [
            -2000, 2000, 4000,
            -1940, 2080, 4000,
            -1940, 2240, 4000,
        ])

    def test_reject_invalid_tracks(self):
        cases = [
            ("non-finite", [np.nan, 0, 0, 2], "finite"),
            ("repeated time", [0, 0, 0, 0], "increase"),
            ("off-grid endpoint", [0, 0, 0, 3], "display grid"),
            ("outside block", [0, 0, 0, 400], "display grid"),
            ("speed overflow", [0, 2, 0, 2], "exceeds"),
            ("position overflow", [0, 17, 0, 398], "exceeds"),
        ]
        for reason, end, message in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, message):
                encode_track(np.array([[0., 0., 0., 0.], end]))


if __name__ == "__main__":
    main(verbosity=2)
