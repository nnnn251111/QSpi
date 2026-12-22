import unittest

from qspi.sam_loader import detector_state


class SamLoaderTests(unittest.TestCase):
    def test_video_prefix_removed_and_tracker_excluded(self):
        self.assertEqual(detector_state({"detector_model.layer.weight": 1, "tracker_model.layer.weight": 2}),
                         {"layer.weight": 1})

    def test_image_state_unchanged(self):
        state = {"layer.weight": 1}
        self.assertIs(detector_state(state), state)
