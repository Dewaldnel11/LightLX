# tests/test_paths.py
import os
import tempfile
import unittest
from pathlib import Path

class PathsTests(unittest.TestCase):
    def test_configure_state_dir_redirects_state_and_sessions(self):
        import lightlx.paths as paths
        import lightlx.state as state
        import lightlx.agent.sessions as sessions
        with tempfile.TemporaryDirectory() as d:
            root = str(Path(d) / "LightLX")
            paths.configure(state_dir=root)
            self.assertEqual(paths.get_state_dir(), root)
            self.assertTrue(str(state.STATE_FILE).startswith(root))
            self.assertTrue(str(sessions.SESS_DIR).startswith(root))
            state.save_state({"recent_models": [], "recent_sources": [], "prefs": {}})
            self.assertTrue((Path(root) / "state.json").is_file())
        paths.configure(state_dir=None)  # restore default
