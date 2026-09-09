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


if __name__ == "__main__":
    unittest.main()
