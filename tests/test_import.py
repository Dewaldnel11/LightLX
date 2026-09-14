import subprocess
import sys
import unittest


class PackageImportTests(unittest.TestCase):
    def test_import_does_not_initialize_mlx_model(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import lightlx; "
                    "assert 'lightlx.model' not in sys.modules; "
                    "assert 'lightlx.weights' not in sys.modules"
                ),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
