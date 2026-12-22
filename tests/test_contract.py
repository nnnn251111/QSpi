import json
import unittest

import numpy as np

from qspi.contract import TASK, parse_plan, parse_qwen_pixels, select_mask, validate_actions, validate_observation
from qspi.policy import TaskPolicy


class ContractTests(unittest.TestCase):
    def plan(self):
        return {"supported": True, "object": "red apple", "destination": "black plate",
                "object_box": [1, 2, 300, 400], "destination_box": [500, 500, 900, 900]}

    def test_plan_rejects_other_task_and_bad_coordinates(self):
        self.assertEqual(parse_plan(json.dumps(self.plan()))["object"], "red apple")
        for change in ({"object": "green apple"}, {"supported": "true"},
                       {"object_box": [0, 0, 0, 2]}, {"destination_box": [0, 0, 1001, 3]}):
            with self.assertRaises(ValueError):
                parse_plan(json.dumps(self.plan() | change))

    def test_instances_agree_with_qwen(self):
        masks = np.ones((2, 4, 4), bool)
        self.assertEqual(select_mask([[0, 0, 2, 2], [10, 10, 20, 20]], [.9, .8], masks, [10, 10, 20, 20]), 1)
        with self.assertRaises(ValueError):
            select_mask([[0, 0, 2, 2]], [.99], masks[:1], [10, 10, 20, 20])
        with self.assertRaises(ValueError):
            select_mask([[0, 0, 2, 2]] * 2, [.9, .8], masks, [0, 0, 2, 2])

    def test_qwen_pixel_coordinates_round_trip(self):
        plan = self.plan() | {"object_box": [92, 213, 154, 264], "destination_box": [217, 208, 356, 346]}
        result = parse_qwen_pixels(json.dumps(plan), 640, 480)
        np.testing.assert_allclose(np.array(result["object_box"]) * [640, 480, 640, 480] / 1000,
                                   plan["object_box"])
        with self.assertRaises(ValueError):
            parse_qwen_pixels(json.dumps(plan | {"object_box": [1, 2, 700, 300]}), 640, 480)
        clipped = parse_qwen_pixels(json.dumps(plan | {"destination_box": [356, 246, 643, 475]}), 640, 480)
        self.assertEqual(clipped["destination_box"][2], 1000)

    def test_sam_refines_partial_qwen_box(self):
        mask = np.ones((1, 480, 640), bool)
        self.assertEqual(select_mask([[216, 212, 352, 350]], [.9], mask, [297, 209, 380, 271]), 0)

    def test_policy_keeps_raw_images_and_absolute_actions(self):
        class Fake:
            def infer(self, obs):
                assert obs["images"]["head_left"].dtype == np.uint8
                assert obs["prompt"] == TASK
                return {"actions": np.tile(np.arange(16), (50, 1))}
        obs = {"state": np.arange(16), "images": {k: np.ones((32, 32, 3), np.uint8) * 123
                for k in ("head_left", "wrist_left", "wrist_right")}}
        result = TaskPolicy(Fake()).infer(obs)
        np.testing.assert_array_equal(result["actions"][0], np.arange(16))
        with self.assertRaises(ValueError):
            TaskPolicy(Fake()).infer(obs | {"prompt": "pick green apple"})
        with self.assertRaises(ValueError):
            validate_observation(obs | {"state": [0] * 8})
        with self.assertRaises(ValueError):
            validate_actions(np.full((50, 16), np.nan))


if __name__ == "__main__":
    unittest.main()
