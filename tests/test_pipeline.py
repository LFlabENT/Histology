"""Offline tests for pipeline wiring and the statistical routines."""

import ast, sys, unittest, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import run
import numpy as np
import pandas as pd
import sensitivity


class PipelineTests(unittest.TestCase):
    def test_scripts(self):
        for path in (ROOT / "src").glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"))
        for command in (
            run.FETCH + " " + run.TRAIN + " " + run.FIGURES + " sensitivity artwork"
        ).split():
            self.assertTrue((ROOT / "src" / (command.split(":")[0] + ".py")).is_file())

    def test_numeric_control(self):
        d = pd.DataFrame(
            {
                "age": [40, 50, 60],
                "IEI": [1.0, 3.0, 5.0],
                "male": [0, 1, 0],
                "OS": [1, 0, 1],
                "OS_days": [10.0, 0.0, 20.0],
            }
        )
        x = sensitivity.matrix(d, ["age", "IEI", "male"])
        np.testing.assert_allclose(x.IEI, [-1.0, 0.0, 1.0])
        np.testing.assert_allclose(x.age, [4.0, 5.0, 6.0])
        self.assertEqual(len(sensitivity.eligible(d, "OS")), 2)
