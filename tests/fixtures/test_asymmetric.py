"""Check the frozen contraction fixture without loading the native runtime."""

import json
from pathlib import Path
import unittest

from dealii_ufl.ir import Expr, PointwiseForm, Slot


class FixtureTest(unittest.TestCase):
    def test_asymmetric_contraction(self):
        path = Path(__file__).with_name("asymmetric.json")
        data = json.loads(path.read_text())
        self.assertEqual(data["version"], 1)

        def slots(key):
            return tuple(
                Slot(item["quantity"], tuple(item["component"]), item["axis"])
                for item in data[key]
            )

        form = PointwiseForm(
            data["dim"], data["rank"], (), slots("test_slots"), slots("trial_slots"),
            tuple(Expr(item["op"], value=item["value"]) for item in data["outputs"]),
        )
        self.assertEqual(form.rank, 2)
        ntest, ntrial = len(form.test_slots), len(form.trial_slots)
        self.assertEqual(len(form.outputs), ntest * ntrial)
        action = [
            sum(form.outputs[i * ntrial + j].value * p
                for j, p in enumerate(data["trial_values"]))
            for i in range(ntest)
        ]
        self.assertEqual(action, data["action"])
        self.assertEqual(sum(v * r for v, r in zip(data["test_values"], action)),
                         data["contraction"])


if __name__ == "__main__":
    unittest.main()
