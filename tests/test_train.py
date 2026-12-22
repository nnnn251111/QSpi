from types import SimpleNamespace
import unittest

from qspi.train import validate_options


class TrainOptionTests(unittest.TestCase):
    def options(self, **overrides):
        values = dict(batch_size=16, fsdp_devices=2, steps=30000, warmup_steps=1000,
                      lr=2.5e-5, final_lr=2.5e-6, num_workers=2, save_interval=2000,
                      exp_name="new_experiment", repo_id="local/red_apple")
        return SimpleNamespace(**(values | overrides))

    def test_valid_hyperparameters(self):
        validate_options(self.options())
        validate_options(self.options(lr=1e-6, final_lr=1e-7, steps=50000))

    def test_invalid_choices_fail_before_training(self):
        for values in (dict(batch_size=3), dict(fsdp_devices=0), dict(steps=1000),
                       dict(lr=0), dict(final_lr=1), dict(exp_name="../old_run"),
                       dict(repo_id="../../dataset"), dict(num_workers=-1)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_options(self.options(**values))
