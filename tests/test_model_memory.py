import sys
import types
import unittest
from functools import lru_cache
from unittest.mock import patch
from backend.model_memory import inference_session


class ModelMemoryTests(unittest.TestCase):
    def setUp(self):
        def module(name, loader_name):
            m = types.ModuleType(name)
            @lru_cache(maxsize=1)
            def load():
                return object()
            setattr(m, loader_name, load)
            return m, load
        self.a, self.load_a = module("backend.biomedclip_qwen3b", "load_biomedclip_qwen3b")
        self.b, self.load_b = module("backend.convnextv2_qwen3b", "load_convnextv2_qwen3b")
        self.dense = types.ModuleType("backend.report_generator")
        self.dense._TEXT_CACHE = object()
        self.dense._VISION_CACHE = object()
        self.load_a(); self.load_b()
        self.patch = patch.dict(sys.modules, {
            self.a.__name__: self.a, self.b.__name__: self.b,
            self.dense.__name__: self.dense})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_switch_releases_other_models_and_reuses_selected(self):
        first = self.load_a()
        with inference_session("BioMedCLIP + Qwen-3B"):
            self.assertIs(self.load_a(), first)
            self.assertEqual(self.load_b.cache_info().currsize, 0)
            self.assertIsNone(self.dense._TEXT_CACHE)
            self.assertIsNone(self.dense._VISION_CACHE)
        with inference_session("ConvNeXtV2 + Qwen-3B"):
            self.assertEqual(self.load_a.cache_info().currsize, 0)

    def test_failure_releases_cache_and_lock(self):
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            with inference_session("BioMedCLIP + Qwen-3B"):
                raise RuntimeError("simulated")
        self.assertEqual(self.load_a.cache_info().currsize, 0)
        with inference_session("BioMedCLIP + Qwen-3B"):
            pass

    def test_concurrent_request_cannot_evict_active_model(self):
        with inference_session("BioMedCLIP + Qwen-3B"):
            with self.assertRaisesRegex(RuntimeError, "Another report"):
                with inference_session("ConvNeXtV2 + Qwen-3B"):
                    self.fail("Concurrent request entered")
            self.assertEqual(self.load_a.cache_info().currsize, 1)

    def test_remote_releases_all_local_models(self):
        with inference_session("ConvNeXtV2 + MaxViT + Qwen-3B"):
            self.assertEqual(self.load_a.cache_info().currsize, 0)
            self.assertEqual(self.load_b.cache_info().currsize, 0)
            self.assertIsNone(self.dense._TEXT_CACHE)

if __name__ == "__main__":
    unittest.main()
