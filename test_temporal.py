import unittest
import numpy as np

from temporal import anchors, pair_events, split_order, settled_rise


class OrderTests(unittest.TestCase):
    def setUp(self):
        self.clips = [(np.arange(4), None, None)]

    def test_front_and_back_forms(self):
        a = split_order('After one door opens, show two people leaving.')
        b = split_order('Show two people leaving after one door opens.')
        self.assertEqual(a, ('two people leaving', 'after', 'one door opens'))
        self.assertEqual(a, b)
        self.assertEqual(split_order('Show the van, before the light changes.'),
                         ('the van', 'before', 'the light changes'))
        self.assertIsNone(split_order('Find a sign near a wall.'))

    def test_peak_on_wrong_side_is_excluded(self):
        points = np.array([.26, .28, .285, .29])
        ref = np.array([.1, .23, .31, .18])
        self.assertEqual(pair_events(self.clips, points, [ref], 'before')[0], 1)
        self.assertEqual(pair_events(self.clips, points, [ref], 'after')[0], 3)

    def test_all_references_must_pass(self):
        self.assertEqual(anchors('a car', 'a train and truck are gone'), ['a train','truck'])
        points = np.array([.1, .29, .1, .28])
        refs = [np.array([1.,0,0,0]), np.array([0.,0,1.,0])]
        self.assertEqual(pair_events(self.clips, points, refs, 'after')[0], 3)

    def test_no_cross_clip_pairs_or_reverse(self):
        clips = [(np.array([0,1]),None,None),(np.array([2,3]),None,None)]
        ref = np.array([.8,.5,.0,.0])
        target = np.array([.1,.1,.2,.8])
        self.assertIsNone(pair_events(clips, target, [ref], 'after'))
        self.assertIsNone(pair_events(self.clips, target, [ref], 'before'))

    def test_completed_rise_is_later_and_clip_local(self):
        motion = np.array([[0.], [5.], [5.], [0.], [0.], [7.]])
        clips = [(np.arange(6), None, motion), (np.arange(6, 12), None, motion*0)]
        scores = np.zeros(12)
        updated = settled_rise(scores, clips, fps=2)
        self.assertEqual(np.flatnonzero(updated).tolist(), [4])
        self.assertEqual(scores.sum(), 0)

    def test_no_same_sample_and_no_wraparound(self):
        score = np.array([.2,.1,.2,.9])
        self.assertIsNone(pair_events(self.clips, score, [score], 'after'))


if __name__ == '__main__':
    unittest.main()
