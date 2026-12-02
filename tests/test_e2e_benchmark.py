"""End-to-end digital twin performance & invariant gate (`<1.5s`, 0 external tokens)."""
from __future__ import annotations

import time
import unittest

from scripts.sim_e2e import run_six_scenarios


class DigitalTwinBenchmarkGateTests(unittest.TestCase):
    def test_six_scenarios_digital_twin_under_1500ms(self) -> None:
        t0 = time.monotonic()
        all_ok, results = run_six_scenarios(live_ark=False)
        elapsed = time.monotonic() - t0
        self.assertTrue(all_ok, msg=f"Scenarios failed: {results}")
        self.assertEqual(len(results), 6)
        self.assertLess(elapsed, 1.5, msg=f"Digital twin took {elapsed:.3f}s (> 1.5s budget)")


if __name__ == "__main__":
    unittest.main()
