import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from transformer_calibration import label, split
from transformer_e2_candidate import digest, fit_candidate, model_from
from transformer_e2_recipes import BASE_LR, BASE_WD, Recipe, distinct


class Candidate(unittest.TestCase):
    def test_restart_and_training_only_target(self):
        torch.set_num_threads(2)
        train, dev, _ = split(31, 23, .72)
        sums = label(train,31)
        teacher = torch.nn.functional.one_hot(sums,31).float()
        recipe = Recipe(BASE_LR,BASE_WD,distinct(sums.tolist(),range(len(sums))))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "smoke.pt"
            first = fit_candidate(path,train,dev,teacher,recipe,17,2,d=32)
            h = digest(path)
            again = fit_candidate(path,train,dev,teacher,recipe,17,2,d=32)
            self.assertEqual(h,digest(path))
            self.assertTrue(torch.equal(first["training_logits"],again["training_logits"]))
            self.assertTrue(torch.equal(first["training_logits"],
                                        model_from(first,32,train.device)(train)))
            with self.assertRaises(ValueError):
                fit_candidate(path,train,dev,-teacher,recipe,17,2,d=32)
            with self.assertRaises(ValueError):
                fit_candidate(path,train,dev,teacher,recipe,18,2,d=32)


if __name__ == "__main__":
    unittest.main()
