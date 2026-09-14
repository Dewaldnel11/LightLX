import json
import tempfile
import unittest
from pathlib import Path


class MigrationTests(unittest.TestCase):
    def test_migrates_known_state_and_is_idempotent(self):
        from lightlx.service.migration import migrate_legacy_state

        with tempfile.TemporaryDirectory() as root:
            base = Path(root); source = base / ".lightlx"; dest = base / "Application Support" / "LightLX"
            source.mkdir(); (source / "sessions").mkdir(); (source / "sessions" / "demo.json").write_text('{}'); (source / "state.json").write_text('{"prefs": {}}')
            first = migrate_legacy_state(source, dest)
            self.assertEqual(first["status"], "migrated")
            self.assertTrue((dest / "state.json").exists())
            self.assertTrue((dest / "sessions" / "demo.json").exists())
            self.assertTrue(first["validation"]["state"])
            self.assertEqual(first["validation"]["sessions"], 1)
            self.assertTrue(Path(first["backup"]).exists())
            second = migrate_legacy_state(source, dest)
            self.assertEqual(second["status"], "already_migrated")


if __name__ == "__main__":
    unittest.main()
