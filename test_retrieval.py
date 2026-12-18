"""Small synthetic regression tests: no videos, weights or network needed."""
import unittest

import numpy as np

from regions import moving_box, tiles, fuse, motion_features, upward


class DetailTests(unittest.TestCase):
    def test_small_pack_near_edge_recovers_from_full_frame_miss(self):
        # A tiny patterned item loses to a larger distractor in the full image.
        # The local match belongs to the second frame, despite shuffled tiles.
        wide = np.array([.23, .22, .18])
        crop = np.array([.30, .19, .20, .12])
        parent = np.array([1, 0, 1, 2])
        self.assertEqual(wide.argmax(), 0)
        scores = fuse(wide, crop, parent)
        self.assertEqual(scores.argmax(), 1)
        # Duplicate mediocre tiles must never overwhelm the true local maximum.
        np.testing.assert_allclose(scores, fuse(wide, np.r_[crop, .19], np.r_[parent, 0]))

    def test_tile_edges_and_pattern(self):
        for size in [(1920,1080), (1080,1920), (641,481)]:
            w, h = size
            mask = np.zeros((h, w), bool)
            for x, y, right, bottom in tiles(size):
                self.assertTrue(0 <= x < right <= w and 0 <= y < bottom <= h)
                mask[y:bottom, x:right] = True
            self.assertTrue(mask.all())
        # A small rectangle inside the top-right quadrant fits one complete tile.
        self.assertTrue(any(x <= 1460 and y <= 290 and r >= 1535 and b >= 397
                            for x, y, r, b in tiles((1920,1080))))

    def test_change_does_not_leak_across_clips(self):
        prior = np.zeros((90,160), np.int16)
        current = prior.copy()
        current[25:36, 75:86] = 200
        self.assertIsNone(moving_box((160,90), None, current))
        self.assertIsNone(moving_box((160,90), prior, prior))
        x, y, right, bottom = moving_box((160,90), prior, current)
        self.assertTrue(x <= 75 and y <= 25 and right >= 86 and bottom >= 36)


    def test_getting_up_is_directional(self):
        seated = np.zeros((90, 160), np.int16)
        seated[45:63, 68:79] = 180
        higher = np.roll(seated, -6, axis=0)
        self.assertGreater(upward(seated, higher), upward(higher, seated))
        self.assertEqual(upward(seated, seated), 0)

    def test_short_clip_no_transition_invented(self):
        first = np.zeros((90, 160), np.int16)
        cues = motion_features([first], (1920, 1080), 2)
        self.assertEqual(cues.shape, (1, 1 + len(list(tiles((1920, 1080))))))
        self.assertFalse(cues.any())


if __name__ == '__main__':
    unittest.main()
