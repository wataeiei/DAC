from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from calibrate_policy import build_policy  # noqa: E402


class FinalConservativePolicyTest(unittest.TestCase):
    EXPECTED = {
        "ucm": (0.0635, [8, 4, 6, 6, 5, 6]),
        "aid": (0.0632, [8, 8, 5, 4, 6, 6]),
        "nwpu": (0.0634, [8, 5, 5, 5, 5, 6]),
    }

    def build(self, dataset, threshold=None):
        return build_policy(
            ROOT / f"configs/dit4sr/importance_{dataset}.csv",
            ROOT / "configs/dit4sr/selection_top8.json",
            ROOT / "configs/dit4sr/block_backward_costs.csv",
            {"transformer_blocks.18"}, 2, threshold,
        )[0]

    def test_recorded_policies_are_feasible(self):
        for dataset, (threshold, schedule) in self.EXPECTED.items():
            with self.subTest(dataset=dataset):
                report = self.build(dataset, threshold)
                self.assertEqual(report["schedule"], schedule)
                self.assertLessEqual(max(report["schedule"]), report["b_ref"])
                self.assertLessEqual(
                    report["selected_saved_gflops"], report["reference_saved_gflops"]
                )
                self.assertGreater(len(set(report["schedule"])), 1)

    def test_fresh_scan_recovers_the_same_masks_counts(self):
        for dataset, (_threshold, schedule) in self.EXPECTED.items():
            with self.subTest(dataset=dataset):
                report = self.build(dataset)
                self.assertEqual(report["schedule"], schedule)


if __name__ == "__main__":
    unittest.main()
