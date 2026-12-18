import unittest
from types import SimpleNamespace
import numpy as np
from PIL import Image

from evidence import COLORS, vivid
from rejection import decide, transition


class EvidenceTests(unittest.TestCase):
    def test_low_color_support_overrides_high_score(self):
        model = SimpleNamespace(colors=np.array([vivid(Image.new('RGB',(320,192),'white'))]))
        phrase = 'a bright yellow vehicle'
        self.assertTrue(decide(model, phrase, np.array([.95]))[2])
        model.colors[0] = vivid(Image.new('RGB',(320,192),'yellow'))
        self.assertEqual(model.colors[0, COLORS.index('yellow')], 256)
        self.assertFalse(decide(model, phrase, np.array([.18]))[2])

    def test_scene_disagreement(self):
        model = SimpleNamespace(matrix=np.eye(2), local=np.eye(2),
                                clips=[([0],),([1],)], parents=np.arange(2),
                                embed=lambda p: np.array([1,0]) if 'office' in p else np.array([0,1]))
        self.assertTrue(decide(model, 'a dog in the office', np.array([.2,.3]))[2])
        model.local[0] = [0,1]
        self.assertFalse(decide(model, 'a dog in the office', np.array([.2,.3]))[2])

    def test_no_transition_across_short_clip(self):
        self.assertFalse(transition(np.array([.1,.2,.3])).any())
        self.assertEqual(transition(np.array([0.,0.,.5,1.,1.])).argmax(), 2)
