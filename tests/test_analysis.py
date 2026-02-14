"""
Comprehensive tests for the speech-to-speech pipeline analysis module.
"""

import sys
import unittest
from s2s_enhanced.analysis import (
    PipelineConfig,
    ComponentCatalog,
    CompatibilityAnalyzer,
    LatencyModeler,
    PipelineComparator
)


class TestPipelineConfig(unittest.TestCase):
    """Test PipelineConfig dataclass."""

    def test_default_config_creation(self):
        """Test creating a config with defaults."""
        config = PipelineConfig()
        self.assertEqual(config.vad_threshold, 0.3)
        self.assertEqual(config.vad_sample_rate, 16000)
        self.assertEqual(config.stt_backend, "whisper")
        self.assertEqual(config.llm_backend, "transformers")
        self.assertEqual(config.tts_backend, "parler")
        self.assertEqual(config.device, "cuda")
        self.assertEqual(config.language, "en")

    def test_custom_config_creation(self):
        """Test creating a config with custom values."""
        config = PipelineConfig(
            stt_backend="faster-whisper",
            llm_backend="mlx-lm",
            tts_backend="melo",
            device="mps",
            language="es"
        )
        self.assertEqual(config.stt_backend, "faster-whisper")
        self.assertEqual(config.llm_backend, "mlx-lm")
        self.assertEqual(config.tts_backend, "melo")
        self.assertEqual(config.device, "mps")
        self.assertEqual(config.language, "es")

    def test_invalid_stt_backend(self):
        """Test that invalid STT backend raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            PipelineConfig(stt_backend="invalid-backend")
        self.assertIn("Invalid stt_backend", str(ctx.exception))

    def test_invalid_llm_backend(self):
        """Test that invalid LLM backend raises ValueError."""
        with self.assertRaises(ValueError):
            PipelineConfig(llm_backend="invalid-llm")

    def test_invalid_tts_backend(self):
        """Test that invalid TTS backend raises ValueError."""
        with self.assertRaises(ValueError):
            PipelineConfig(tts_backend="invalid-tts")

    def test_invalid_connection_mode(self):
        """Test that invalid connection mode raises ValueError."""
        with self.assertRaises(ValueError):
            PipelineConfig(connection_mode="invalid-mode")

    def test_invalid_device(self):
        """Test that invalid device raises ValueError."""
        with self.assertRaises(ValueError):
            PipelineConfig(device="invalid-device")

    def test_num_components_property(self):
        """Test num_components always returns 4."""
        config = PipelineConfig()
        self.assertEqual(config.num_components, 4)

    def test_is_local_property(self):
        """Test is_local property."""
        config_local = PipelineConfig(connection_mode="local")
        self.assertTrue(config_local.is_local)

        config_socket = PipelineConfig(connection_mode="socket")
        self.assertFalse(config_socket.is_local)

    def test_uses_mlx_property_stt(self):
        """Test uses_mlx property with MLX STT backend."""
        config = PipelineConfig(stt_backend="whisper-mlx", device="mps")
        self.assertTrue(config.uses_mlx)

    def test_uses_mlx_property_llm(self):
        """Test uses_mlx property with MLX LLM backend."""
        config = PipelineConfig(llm_backend="mlx-lm", device="mps")
        self.assertTrue(config.uses_mlx)

    def test_uses_mlx_property_false(self):
        """Test uses_mlx property returns False when no MLX backend."""
        config = PipelineConfig(stt_backend="whisper", llm_backend="transformers")
        self.assertFalse(config.uses_mlx)

    def test_pipeline_stages_property(self):
        """Test pipeline_stages property."""
        config = PipelineConfig()
        stages = config.pipeline_stages
        self.assertEqual(stages, ["VAD", "STT", "LLM", "TTS"])
        self.assertEqual(len(stages), 4)


class TestComponentCatalog(unittest.TestCase):
    """Test ComponentCatalog class."""

    def test_list_all_components(self):
        """Test listing all components."""
        components = ComponentCatalog.list_components()
        self.assertIsInstance(components, list)
        self.assertGreater(len(components), 10)
        self.assertIn("whisper", components)
        self.assertIn("transformers", components)
        self.assertIn("parler", components)

    def test_list_components_by_type_stt(self):
        """Test listing STT components."""
        stt_components = ComponentCatalog.list_components(component_type="stt")
        self.assertIn("whisper", stt_components)
        self.assertIn("faster-whisper", stt_components)
        self.assertNotIn("transformers", stt_components)

    def test_list_components_by_type_llm(self):
        """Test listing LLM components."""
        llm_components = ComponentCatalog.list_components(component_type="llm")
        self.assertIn("transformers", llm_components)
        self.assertIn("mlx-lm", llm_components)
        self.assertNotIn("whisper", llm_components)

    def test_list_components_by_type_tts(self):
        """Test listing TTS components."""
        tts_components = ComponentCatalog.list_components(component_type="tts")
        self.assertIn("parler", tts_components)
        self.assertIn("melo", tts_components)
        self.assertNotIn("whisper", tts_components)

    def test_get_info_valid_component(self):
        """Test getting info for a valid component."""
        info = ComponentCatalog.get_info("whisper")
        self.assertEqual(info["name"], "whisper")
        self.assertEqual(info["type"], "stt")
        self.assertIn("languages", info)
        self.assertIn("devices", info)
        self.assertIn("model_size_mb", info)

    def test_get_info_invalid_component(self):
        """Test getting info for an invalid component raises KeyError."""
        with self.assertRaises(KeyError):
            ComponentCatalog.get_info("nonexistent-component")

    def test_get_by_type(self):
        """Test get_by_type method."""
        stt_components = ComponentCatalog.get_by_type("stt")
        self.assertIsInstance(stt_components, list)
        self.assertGreater(len(stt_components), 3)

    def test_supports_device_valid(self):
        """Test supports_device for a valid combination."""
        self.assertTrue(ComponentCatalog.supports_device("whisper", "cuda"))
        self.assertTrue(ComponentCatalog.supports_device("whisper-mlx", "mps"))

    def test_supports_device_invalid(self):
        """Test supports_device for an invalid combination."""
        self.assertFalse(ComponentCatalog.supports_device("whisper-mlx", "cuda"))

    def test_supports_device_nonexistent_component(self):
        """Test supports_device for nonexistent component."""
        self.assertFalse(ComponentCatalog.supports_device("fake-component", "cuda"))

    def test_supports_language_valid(self):
        """Test supports_language for a valid combination."""
        self.assertTrue(ComponentCatalog.supports_language("whisper", "en"))
        self.assertTrue(ComponentCatalog.supports_language("paraformer", "zh"))

    def test_supports_language_invalid(self):
        """Test supports_language for an invalid combination."""
        self.assertFalse(ComponentCatalog.supports_language("moonshine", "fr"))

    def test_get_model_sizes(self):
        """Test get_model_sizes method."""
        sizes = ComponentCatalog.get_model_sizes()
        self.assertIsInstance(sizes, dict)
        self.assertIn("whisper", sizes)
        self.assertEqual(sizes["whisper"], 1500)


class TestCompatibilityAnalyzer(unittest.TestCase):
    """Test CompatibilityAnalyzer class."""

    def test_check_pipeline_valid_config(self):
        """Test check_pipeline with a valid configuration."""
        config = PipelineConfig(
            stt_backend="moonshine",
            llm_backend="transformers",
            tts_backend="pocket",
            device="cpu"
        )
        result = CompatibilityAnalyzer.check_pipeline(config)
        self.assertTrue(result["valid"])
        self.assertEqual(len(result["errors"]), 0)

    def test_check_pipeline_invalid_backend(self):
        """Test check_pipeline with an invalid backend (this should not happen due to validation)."""
        # Create a config bypassing validation
        config = PipelineConfig()
        config.stt_backend = "invalid-backend"
        result = CompatibilityAnalyzer.check_pipeline(config)
        self.assertFalse(result["valid"])
        self.assertGreater(len(result["errors"]), 0)

    def test_check_pipeline_cuda_on_darwin(self):
        """Test check_pipeline detects CUDA on macOS."""
        if sys.platform.startswith("darwin"):
            config = PipelineConfig(device="cuda")
            result = CompatibilityAnalyzer.check_pipeline(config)
            self.assertFalse(result["valid"])
            self.assertTrue(any("CUDA" in err for err in result["errors"]))

    def test_check_pipeline_mlx_compatibility(self):
        """Test check_pipeline with MLX backend on compatible platform."""
        config = PipelineConfig(
            stt_backend="whisper-mlx",
            llm_backend="mlx-lm",
            tts_backend="pocket",  # pocket supports mps
            device="mps"
        )
        result = CompatibilityAnalyzer.check_pipeline(config)
        # Result depends on platform
        if sys.platform.startswith("darwin"):
            self.assertTrue(result["valid"] or len(result["warnings"]) > 0)
        else:
            self.assertFalse(result["valid"])

    def test_check_device_compatibility_valid(self):
        """Test check_device_compatibility for valid combination."""
        result = CompatibilityAnalyzer.check_device_compatibility("whisper", "cuda")
        self.assertTrue(result["compatible"])
        self.assertIn("supports", result["reason"])

    def test_check_device_compatibility_invalid(self):
        """Test check_device_compatibility for invalid combination."""
        result = CompatibilityAnalyzer.check_device_compatibility("whisper-mlx", "cuda")
        self.assertFalse(result["compatible"])
        self.assertIn("only supports", result["reason"])

    def test_check_device_compatibility_nonexistent(self):
        """Test check_device_compatibility for nonexistent component."""
        result = CompatibilityAnalyzer.check_device_compatibility("fake-component", "cuda")
        self.assertFalse(result["compatible"])
        self.assertIn("not found", result["reason"])

    def test_find_compatible_configs_cpu(self):
        """Test find_compatible_configs for CPU device."""
        configs = CompatibilityAnalyzer.find_compatible_configs("cpu")
        self.assertGreater(len(configs), 0)
        for config in configs:
            self.assertEqual(config.device, "cpu")

    def test_find_compatible_configs_with_language(self):
        """Test find_compatible_configs with language filter."""
        configs = CompatibilityAnalyzer.find_compatible_configs("cpu", language="en")
        self.assertGreater(len(configs), 0)
        for config in configs:
            self.assertEqual(config.language, "en")

    def test_get_platform_recommendations_darwin(self):
        """Test get_platform_recommendations for macOS."""
        recommendations = CompatibilityAnalyzer.get_platform_recommendations("darwin")
        self.assertIn("stt", recommendations)
        self.assertIn("llm", recommendations)
        self.assertIn("tts", recommendations)
        self.assertIn("device", recommendations)
        self.assertEqual(recommendations["device"], "mps")

    def test_get_platform_recommendations_linux(self):
        """Test get_platform_recommendations for Linux."""
        recommendations = CompatibilityAnalyzer.get_platform_recommendations("linux")
        self.assertEqual(recommendations["device"], "cuda")

    def test_get_platform_recommendations_other(self):
        """Test get_platform_recommendations for other platforms."""
        recommendations = CompatibilityAnalyzer.get_platform_recommendations("win32")
        self.assertEqual(recommendations["device"], "cpu")


class TestLatencyModeler(unittest.TestCase):
    """Test LatencyModeler class."""

    def test_estimate_latency_default(self):
        """Test estimate_latency with default config."""
        config = PipelineConfig()
        latencies = LatencyModeler.estimate_latency(config)

        self.assertIn("vad_ms", latencies)
        self.assertIn("stt_ms", latencies)
        self.assertIn("llm_ms", latencies)
        self.assertIn("tts_ms", latencies)
        self.assertIn("total_ms", latencies)

        # Total should be sum of components
        expected_total = (latencies["vad_ms"] + latencies["stt_ms"] +
                         latencies["llm_ms"] + latencies["tts_ms"])
        self.assertEqual(latencies["total_ms"], expected_total)

    def test_estimate_latency_custom_tokens(self):
        """Test estimate_latency with custom token count."""
        config = PipelineConfig()
        latencies_50 = LatencyModeler.estimate_latency(config, response_tokens=50)
        latencies_100 = LatencyModeler.estimate_latency(config, response_tokens=100)

        # More tokens should mean higher LLM latency
        self.assertGreater(latencies_100["llm_ms"], latencies_50["llm_ms"])
        self.assertGreater(latencies_100["total_ms"], latencies_50["total_ms"])

    def test_estimate_latency_different_backends(self):
        """Test estimate_latency with different backends."""
        config_fast = PipelineConfig(
            stt_backend="moonshine",
            llm_backend="open_api",
            tts_backend="pocket"
        )
        config_slow = PipelineConfig(
            stt_backend="whisper",
            llm_backend="transformers",
            tts_backend="parler"
        )

        latencies_fast = LatencyModeler.estimate_latency(config_fast)
        latencies_slow = LatencyModeler.estimate_latency(config_slow)

        # Fast config should have lower total latency
        self.assertLess(latencies_fast["total_ms"], latencies_slow["total_ms"])

    def test_estimate_first_byte_latency(self):
        """Test estimate_first_byte_latency."""
        config = PipelineConfig()
        fbl = LatencyModeler.estimate_first_byte_latency(config)

        self.assertIsInstance(fbl, (int, float))
        self.assertGreater(fbl, 0)

        # FBL should be less than total latency (doesn't include full LLM/TTS)
        total_latency = LatencyModeler.estimate_latency(config)["total_ms"]
        self.assertLess(fbl, total_latency)

    def test_get_bottleneck(self):
        """Test get_bottleneck identifies slowest component."""
        config = PipelineConfig()
        bottleneck = LatencyModeler.get_bottleneck(config)

        self.assertIn(bottleneck, ["VAD", "STT", "LLM", "TTS"])

    def test_get_bottleneck_high_token_count(self):
        """Test get_bottleneck with high token count makes LLM the bottleneck."""
        config = PipelineConfig(
            stt_backend="moonshine",  # Fast STT
            llm_backend="transformers",  # Slow LLM
            tts_backend="pocket"  # Fast TTS
        )
        bottleneck = LatencyModeler.get_bottleneck(config, response_tokens=200)
        self.assertEqual(bottleneck, "LLM")

    def test_compare_latencies(self):
        """Test compare_latencies with multiple configs."""
        configs = [
            PipelineConfig(stt_backend="whisper"),
            PipelineConfig(stt_backend="faster-whisper"),
            PipelineConfig(stt_backend="moonshine")
        ]
        comparison = LatencyModeler.compare_latencies(configs)

        self.assertEqual(len(comparison), 3)
        # Results should be sorted by total_ms
        for i in range(len(comparison) - 1):
            self.assertLessEqual(comparison[i]["total_ms"], comparison[i + 1]["total_ms"])

    def test_compare_latencies_includes_bottleneck(self):
        """Test compare_latencies includes bottleneck info."""
        configs = [PipelineConfig()]
        comparison = LatencyModeler.compare_latencies(configs)

        self.assertIn("bottleneck", comparison[0])
        self.assertIn(comparison[0]["bottleneck"], ["VAD", "STT", "LLM", "TTS"])


class TestPipelineComparator(unittest.TestCase):
    """Test PipelineComparator class."""

    def test_register_config(self):
        """Test registering a configuration."""
        comparator = PipelineComparator()
        config = PipelineConfig()
        comparator.register("test-config", config)

        self.assertIn("test-config", comparator.configs)

    def test_register_multiple_configs(self):
        """Test registering multiple configurations."""
        comparator = PipelineComparator()
        config1 = PipelineConfig(stt_backend="whisper")
        config2 = PipelineConfig(stt_backend="faster-whisper")

        comparator.register("config1", config1)
        comparator.register("config2", config2)

        self.assertEqual(len(comparator.configs), 2)

    def test_compare_all_empty(self):
        """Test compare_all with no registered configs."""
        comparator = PipelineComparator()
        result = comparator.compare_all()

        self.assertIn("summary", result)
        self.assertIn("No configurations", result["summary"])

    def test_compare_all_with_configs(self):
        """Test compare_all with registered configs."""
        comparator = PipelineComparator()
        comparator.register("fast", PipelineConfig(stt_backend="moonshine"))
        comparator.register("slow", PipelineConfig(stt_backend="whisper"))

        result = comparator.compare_all()

        self.assertIn("configs", result)
        self.assertEqual(len(result["configs"]), 2)
        self.assertIn("fast", result["configs"])
        self.assertIn("slow", result["configs"])

    def test_compare_all_includes_metrics(self):
        """Test compare_all includes all expected metrics."""
        comparator = PipelineComparator()
        comparator.register("test", PipelineConfig())

        result = comparator.compare_all()
        config_data = result["configs"]["test"]

        self.assertIn("stt", config_data)
        self.assertIn("llm", config_data)
        self.assertIn("tts", config_data)
        self.assertIn("device", config_data)
        self.assertIn("total_latency_ms", config_data)
        self.assertIn("bottleneck", config_data)
        self.assertIn("estimated_memory_mb", config_data)

    def test_generate_report_empty(self):
        """Test generate_report with no configs."""
        comparator = PipelineComparator()
        report = comparator.generate_report()

        self.assertIn("No configurations", report)

    def test_generate_report_with_configs(self):
        """Test generate_report with configs."""
        comparator = PipelineComparator()
        comparator.register("test", PipelineConfig())

        report = comparator.generate_report()

        self.assertIn("COMPARISON REPORT", report)
        self.assertIn("test", report)
        self.assertIn("STT Backend", report)
        self.assertIn("Total Latency", report)

    def test_rank_by_latency(self):
        """Test rank_by method with latency metric."""
        comparator = PipelineComparator()
        comparator.register("fast", PipelineConfig(stt_backend="moonshine"))
        comparator.register("slow", PipelineConfig(stt_backend="whisper"))

        ranked = comparator.rank_by("latency")

        self.assertEqual(len(ranked), 2)
        # First should be faster
        self.assertEqual(ranked[0][0], "fast")

    def test_rank_by_memory(self):
        """Test rank_by method with memory metric."""
        comparator = PipelineComparator()
        comparator.register("lightweight", PipelineConfig(
            stt_backend="moonshine",
            tts_backend="pocket"
        ))
        comparator.register("heavyweight", PipelineConfig(
            stt_backend="whisper",
            tts_backend="parler"
        ))

        ranked = comparator.rank_by("memory")

        self.assertEqual(len(ranked), 2)
        # Lightweight should be first
        self.assertEqual(ranked[0][0], "lightweight")

    def test_rank_by_quality(self):
        """Test rank_by method with quality metric."""
        comparator = PipelineComparator()
        comparator.register("high-quality", PipelineConfig(
            stt_backend="faster-whisper",
            llm_backend="transformers",
            device="cuda"
        ))
        comparator.register("low-quality", PipelineConfig(device="cpu"))

        ranked = comparator.rank_by("quality")

        self.assertEqual(len(ranked), 2)
        # Quality is heuristic-based, just verify it runs
        self.assertIsInstance(ranked[0][1], (int, float))

    def test_rank_by_invalid_metric(self):
        """Test rank_by with invalid metric raises ValueError."""
        comparator = PipelineComparator()
        comparator.register("test", PipelineConfig())

        with self.assertRaises(ValueError):
            comparator.rank_by("invalid-metric")

    def test_rank_by_empty(self):
        """Test rank_by with no registered configs."""
        comparator = PipelineComparator()
        ranked = comparator.rank_by("latency")

        self.assertEqual(len(ranked), 0)


if __name__ == "__main__":
    unittest.main()
