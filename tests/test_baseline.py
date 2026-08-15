import unittest

from detection.baselines.direct_observation import DirectObservationBaseline


class DirectObservationSmokeTest(unittest.TestCase):
    def test_baseline_accepts_empty_semantic_observation(self):
        baseline = DirectObservationBaseline()
        result = baseline.update({"report_id": "r-1", "effects": [], "incident_candidates": []})
        self.assertIsInstance(result, dict)


if __name__ == "__main__":
    unittest.main()
