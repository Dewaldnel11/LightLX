import unittest


class GenerateApiTests(unittest.TestCase):
    def test_generate_signature_accepts_cancel_and_on_layer(self):
        import inspect
        from lightlx.inference.generate import generate

        params = inspect.signature(generate).parameters
        self.assertIn("cancel", params)
        self.assertIn("on_layer", params)
        self.assertNotIn("verbose", params)  # host owns UX

    def test_load_tokenizer_defaults_trust_remote_code_false(self):
        import inspect
        from lightlx.inference.load import load_tokenizer

        default = inspect.signature(load_tokenizer).parameters["trust_remote_code"].default
        self.assertIs(default, False)

    def test_prefix_kv_cache_reuse_trims_and_preserves_suffix(self):
        from lightlx.inference.generate import _prepare_prompt_cache, _sync_kv_state

        class FakeKVCache:
            def __init__(self, offset=0):
                self.offset = offset
                self.trimmed = 0

            def is_trimmable(self):
                return True

            def trim(self, n):
                n = min(self.offset, n)
                self.offset -= n
                self.trimmed += n
                return n

        class FakeModel:
            def make_cache(self):
                return [FakeKVCache(0), FakeKVCache(0)]

        model = FakeModel()
        kv_state = {"cache": None, "tokens": []}

        # First turn: cold cache
        cache, suffix, reused = _prepare_prompt_cache(model, [10, 20, 30, 40], kv_state)
        self.assertEqual(reused, 0)
        self.assertEqual(suffix, [10, 20, 30, 40])
        for c in cache:
            c.offset = 6  # prompt (4) + 2 generated tokens
        _sync_kv_state(kv_state, cache, [10, 20, 30, 40, 50, 60])
        self.assertEqual(kv_state["tokens"], [10, 20, 30, 40, 50, 60])

        # Second turn: shares prefix [10, 20, 30, 40, 50] then diverges at 99
        cache2, suffix2, reused2 = _prepare_prompt_cache(model, [10, 20, 30, 40, 50, 99, 100], kv_state)
        self.assertIs(cache2, cache)
        self.assertEqual(reused2, 5)
        self.assertEqual(suffix2, [99, 100])
        self.assertEqual(cache2[0].offset, 5)
        self.assertEqual(cache2[0].trimmed, 1)

        # Identical prompt must still keep >= 1 token in suffix for generate_step
        for c in cache2:
            c.offset = 5
        kv_state["tokens"] = [10, 20, 30, 40, 50]
        cache3, suffix3, reused3 = _prepare_prompt_cache(model, [10, 20, 30, 40, 50], kv_state)
        self.assertEqual(reused3, 4)
        self.assertEqual(suffix3, [50])
        self.assertEqual(cache3[0].offset, 4)


if __name__ == "__main__":
    unittest.main()
