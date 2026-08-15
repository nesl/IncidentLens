import unittest
from pathlib import Path

from detection.full_pipeline import parse_args


class RuntimePathArgumentsTest(unittest.TestCase):
    def test_all_writable_roots_have_cli_overrides(self):
        args = parse_args([
            "--incident-types", "types.txt",
            "--runtime-root", "/tmp/runtime",
            "--results-root", "/tmp/results",
            "--observation-cache-root", "/tmp/cache/by_incident",
            "--real-observation-cache-root", "/tmp/cache/real_data",
            "--observation-model-backend", "heuristic",
        ])
        self.assertEqual(args.runtime_root, Path("/tmp/runtime"))
        self.assertEqual(args.results_root, Path("/tmp/results"))
        self.assertEqual(args.observation_cache_root, Path("/tmp/cache/by_incident"))
        self.assertEqual(args.real_observation_cache_root, Path("/tmp/cache/real_data"))
        self.assertEqual(args.observation_model_backend, "heuristic")


if __name__ == "__main__":
    unittest.main()
