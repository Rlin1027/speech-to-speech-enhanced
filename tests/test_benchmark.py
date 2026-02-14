"""
Tests for benchmark module
"""

import unittest
from s2s_enhanced.benchmark import (
    MemoryEstimator,
    ThroughputEstimator,
    QualityAnalyzer,
    ResourcePlanner,
    MODEL_SIZES,
    STT_RTF,
    TTS_RTF,
    QUALITY_SCORES,
)
from s2s_enhanced.analysis import PipelineConfig


class TestMemoryEstimator(unittest.TestCase):
    """Test MemoryEstimator class"""

    def setUp(self):
        self.estimator = MemoryEstimator()
        self.config = PipelineConfig(
            stt_backend="whisper",
            llm_backend="transformers",
            tts_backend="parler",
            device="cuda",
        )

    def test_estimate_vad_memory(self):
        """Test VAD memory estimation"""
        result = self.estimator.estimate_component_memory("vad", "silero")
        self.assertEqual(result["model_mb"], 10)
        self.assertEqual(result["runtime_overhead_mb"], 2.0)
        self.assertEqual(result["total_mb"], 12.0)

    def test_estimate_stt_memory(self):
        """Test STT memory estimation"""
        result = self.estimator.estimate_component_memory("stt", "whisper")
        self.assertEqual(result["model_mb"], 1500)
        self.assertEqual(result["runtime_overhead_mb"], 300.0)
        self.assertEqual(result["total_mb"], 1800.0)

    def test_estimate_llm_memory(self):
        """Test LLM memory estimation"""
        result = self.estimator.estimate_component_memory("llm", "transformers")
        self.assertEqual(result["model_mb"], 7000)
        self.assertEqual(result["runtime_overhead_mb"], 1400.0)
        self.assertEqual(result["total_mb"], 8400.0)

    def test_estimate_tts_memory(self):
        """Test TTS memory estimation"""
        result = self.estimator.estimate_component_memory("tts", "parler")
        self.assertEqual(result["model_mb"], 2000)
        self.assertEqual(result["runtime_overhead_mb"], 400.0)
        self.assertEqual(result["total_mb"], 2400.0)

    def test_estimate_memory_fp16(self):
        """Test memory estimation with fp16"""
        result = self.estimator.estimate_component_memory("stt", "whisper", dtype_bytes=2)
        self.assertEqual(result["model_mb"], 750.0)  # Half of fp32
        self.assertEqual(result["runtime_overhead_mb"], 150.0)

    def test_estimate_pipeline_memory(self):
        """Test total pipeline memory estimation"""
        result = self.estimator.estimate_pipeline_memory(self.config)

        # VAD: 12, STT: 1800, LLM: 8400, TTS: 2400 = 12612
        self.assertEqual(result["vad_mb"], 12.0)
        self.assertEqual(result["stt_mb"], 1800.0)
        self.assertEqual(result["llm_mb"], 8400.0)
        self.assertEqual(result["tts_mb"], 2400.0)
        self.assertEqual(result["total_mb"], 12612.0)
        self.assertAlmostEqual(result["total_gb"], 12.316, places=2)

    def test_estimate_pipeline_memory_lightweight(self):
        """Test lightweight pipeline memory"""
        config = PipelineConfig(
            stt_backend="moonshine",
            llm_backend="open_api",
            tts_backend="pocket",
        )
        result = self.estimator.estimate_pipeline_memory(config)

        # Moonshine: 240, open_api: 0, pocket: 360
        self.assertLess(result["total_mb"], 1000)

    def test_estimate_peak_memory(self):
        """Test peak memory estimation"""
        result = self.estimator.estimate_peak_memory(self.config, batch_audio_sec=5.0)

        self.assertEqual(result["base_mb"], 12612.0)
        self.assertGreater(result["audio_buffer_mb"], 0)
        self.assertEqual(result["intermediate_mb"], 500)
        self.assertGreater(result["peak_mb"], result["base_mb"])

    def test_estimate_peak_memory_large_batch(self):
        """Test peak memory with larger batch"""
        result_small = self.estimator.estimate_peak_memory(self.config, batch_audio_sec=5.0)
        result_large = self.estimator.estimate_peak_memory(self.config, batch_audio_sec=30.0)

        self.assertGreater(result_large["peak_mb"], result_small["peak_mb"])

    def test_recommend_gpu_small(self):
        """Test GPU recommendation for small pipeline"""
        config = PipelineConfig(
            stt_backend="moonshine",
            llm_backend="open_api",
            tts_backend="pocket",
        )
        result = self.estimator.recommend_gpu(config)

        self.assertLess(result["min_vram_gb"], 6)
        self.assertIn("RTX", result["recommended_gpus"][0])

    def test_recommend_gpu_medium(self):
        """Test GPU recommendation for medium pipeline"""
        result = self.estimator.recommend_gpu(self.config)

        self.assertGreater(result["min_vram_gb"], 6)
        self.assertLess(result["min_vram_gb"], 24)

    def test_recommend_gpu_large(self):
        """Test GPU recommendation for large pipeline"""
        config = PipelineConfig(
            stt_backend="whisper",
            llm_backend="transformers",
            tts_backend="chatTTS",
        )
        result = self.estimator.recommend_gpu(config)

        self.assertIsInstance(result["recommended_gpus"], list)
        self.assertGreater(len(result["recommended_gpus"]), 0)

    def test_fits_in_memory_true(self):
        """Test fits_in_memory returns True when sufficient"""
        config = PipelineConfig(
            stt_backend="moonshine",
            llm_backend="open_api",
            tts_backend="pocket",
        )
        result = self.estimator.fits_in_memory(config, available_memory_gb=8.0)
        self.assertTrue(result)

    def test_fits_in_memory_false(self):
        """Test fits_in_memory returns False when insufficient"""
        result = self.estimator.fits_in_memory(self.config, available_memory_gb=2.0)
        self.assertFalse(result)

    def test_invalid_component_type(self):
        """Test invalid component type raises error"""
        with self.assertRaises(ValueError):
            self.estimator.estimate_component_memory("invalid", "backend")


class TestThroughputEstimator(unittest.TestCase):
    """Test ThroughputEstimator class"""

    def setUp(self):
        self.estimator = ThroughputEstimator()
        self.config = PipelineConfig(
            stt_backend="whisper",
            llm_backend="transformers",
            tts_backend="parler",
            device="cuda",
        )

    def test_estimate_rtf_cuda(self):
        """Test RTF estimation on CUDA"""
        result = self.estimator.estimate_rtf(self.config, device="cuda")

        self.assertEqual(result["vad_rtf"], 10.0)
        self.assertEqual(result["stt_rtf"], 0.3)
        self.assertEqual(result["tts_rtf"], 0.5)
        self.assertEqual(result["pipeline_rtf"], 0.3)  # Min of stt/tts

    def test_estimate_rtf_cpu(self):
        """Test RTF estimation on CPU"""
        result = self.estimator.estimate_rtf(self.config, device="cpu")

        # CPU is ~5x slower
        self.assertLess(result["stt_rtf"], 0.3)
        self.assertLess(result["tts_rtf"], 0.5)

    def test_estimate_rtf_mps(self):
        """Test RTF estimation on MPS"""
        result = self.estimator.estimate_rtf(self.config, device="mps")

        # MPS is 0.8x of CUDA
        self.assertAlmostEqual(result["stt_rtf"], 0.3 * 0.8, places=2)

    def test_estimate_rtf_fast_backends(self):
        """Test RTF with fast backends"""
        config = PipelineConfig(
            stt_backend="moonshine",
            tts_backend="kokoro",
            device="cuda",
        )
        result = self.estimator.estimate_rtf(config)

        self.assertEqual(result["stt_rtf"], 2.0)
        self.assertEqual(result["tts_rtf"], 3.0)
        self.assertEqual(result["pipeline_rtf"], 2.0)

    def test_estimate_throughput_realtime(self):
        """Test throughput estimation for real-time capable config"""
        config = PipelineConfig(
            stt_backend="moonshine",
            tts_backend="kokoro",
            device="cuda",
        )
        result = self.estimator.estimate_throughput(config, audio_duration_sec=10.0)

        self.assertGreater(result["real_time_factor"], 1.0)
        self.assertTrue(result["is_realtime"])

    def test_estimate_throughput_non_realtime(self):
        """Test throughput estimation for non-real-time config"""
        result = self.estimator.estimate_throughput(self.config, audio_duration_sec=10.0)

        self.assertIsInstance(result["processing_time_sec"], float)
        self.assertGreater(result["processing_time_sec"], 0)

    def test_get_bottleneck_stt(self):
        """Test bottleneck detection when STT is slowest"""
        result = self.estimator.get_bottleneck(self.config)

        self.assertEqual(result["component"], "stt")
        self.assertIsInstance(result["suggestion"], str)
        self.assertGreater(len(result["suggestion"]), 0)

    def test_get_bottleneck_tts(self):
        """Test bottleneck detection when TTS is slowest"""
        config = PipelineConfig(
            stt_backend="moonshine",
            tts_backend="parler",
            device="cuda",
        )
        result = self.estimator.get_bottleneck(config)

        self.assertEqual(result["component"], "tts")

    def test_estimate_tokens_per_second_cuda(self):
        """Test LLM tokens/sec on CUDA"""
        result = self.estimator.estimate_tokens_per_second(self.config)
        self.assertEqual(result, 30)

    def test_estimate_tokens_per_second_cpu(self):
        """Test LLM tokens/sec on CPU"""
        config = PipelineConfig(llm_backend="transformers", device="cpu")
        result = self.estimator.estimate_tokens_per_second(config)
        self.assertEqual(result, 5)

    def test_estimate_tokens_per_second_api(self):
        """Test LLM tokens/sec for API backend"""
        config = PipelineConfig(llm_backend="open_api", device="cuda")
        result = self.estimator.estimate_tokens_per_second(config)
        self.assertEqual(result, 50)

    def test_compare_throughput_single(self):
        """Test throughput comparison with single config"""
        result = self.estimator.compare_throughput([self.config])

        self.assertEqual(len(result), 1)
        self.assertIn("config", result[0])
        self.assertIn("rtf", result[0])
        self.assertIn("is_realtime", result[0])

    def test_compare_throughput_multiple(self):
        """Test throughput comparison with multiple configs"""
        configs = [
            PipelineConfig(stt_backend="whisper", tts_backend="parler"),
            PipelineConfig(stt_backend="moonshine", tts_backend="kokoro"),
            PipelineConfig(stt_backend="faster-whisper", tts_backend="melo"),
        ]
        result = self.estimator.compare_throughput(configs)

        self.assertEqual(len(result), 3)
        # Results should be sorted by RTF (fastest first)
        self.assertGreaterEqual(result[0]["rtf"], result[1]["rtf"])
        self.assertGreaterEqual(result[1]["rtf"], result[2]["rtf"])


class TestQualityAnalyzer(unittest.TestCase):
    """Test QualityAnalyzer class"""

    def setUp(self):
        self.analyzer = QualityAnalyzer()
        self.config = PipelineConfig(
            stt_backend="whisper",
            llm_backend="transformers",
            tts_backend="parler",
        )

    def test_get_quality_scores(self):
        """Test quality score calculation"""
        result = self.analyzer.get_quality_scores(self.config)

        self.assertEqual(result["stt_score"], 92)
        self.assertEqual(result["llm_score"], 90)
        self.assertEqual(result["tts_score"], 88)
        # 92*0.3 + 90*0.4 + 88*0.3 = 27.6 + 36 + 26.4 = 90.0
        self.assertAlmostEqual(result["overall"], 90.0, places=1)

    def test_get_quality_scores_high_quality(self):
        """Test quality scores for high-quality config"""
        config = PipelineConfig(
            stt_backend="whisper",
            llm_backend="open_api",
            tts_backend="parler",
        )
        result = self.analyzer.get_quality_scores(config)

        self.assertGreater(result["overall"], 85)

    def test_get_quality_scores_low_quality(self):
        """Test quality scores for lower-quality config"""
        config = PipelineConfig(
            stt_backend="moonshine",
            llm_backend="mlx-lm",
            tts_backend="pocket",
        )
        result = self.analyzer.get_quality_scores(config)

        self.assertLess(result["overall"], 85)

    def test_compare_quality_single(self):
        """Test quality comparison with single config"""
        result = self.analyzer.compare_quality([self.config])

        self.assertEqual(len(result), 1)
        self.assertIn("overall", result[0])

    def test_compare_quality_multiple(self):
        """Test quality comparison with multiple configs"""
        configs = [
            PipelineConfig(stt_backend="whisper", llm_backend="open_api", tts_backend="parler"),
            PipelineConfig(stt_backend="moonshine", llm_backend="transformers", tts_backend="pocket"),
            PipelineConfig(stt_backend="faster-whisper", llm_backend="mlx-lm", tts_backend="kokoro"),
        ]
        result = self.analyzer.compare_quality(configs)

        self.assertEqual(len(result), 3)
        # Results should be sorted by quality (highest first)
        self.assertGreaterEqual(result[0]["overall"], result[1]["overall"])
        self.assertGreaterEqual(result[1]["overall"], result[2]["overall"])

    def test_get_language_quality_english(self):
        """Test language quality for English"""
        result = self.analyzer.get_language_quality("whisper", "en")

        self.assertEqual(result["backend"], "whisper")
        self.assertEqual(result["language"], "en")
        self.assertEqual(result["quality_score"], 92)

    def test_get_language_quality_chinese_paraformer(self):
        """Test language quality for Chinese with Paraformer"""
        result = self.analyzer.get_language_quality("paraformer", "zh")

        self.assertEqual(result["quality_score"], 95)
        self.assertIn("Chinese", result["notes"])

    def test_get_language_quality_multilingual(self):
        """Test language quality for multilingual model"""
        result = self.analyzer.get_language_quality("whisper", "es")

        self.assertEqual(result["quality_score"], 91)

    def test_get_language_quality_low_resource(self):
        """Test language quality for low-resource language"""
        result = self.analyzer.get_language_quality("facebookMMS", "ar")

        self.assertEqual(result["quality_score"], 80)

    def test_get_language_quality_default(self):
        """Test language quality with no specific adjustment"""
        result = self.analyzer.get_language_quality("melo", "en")

        self.assertEqual(result["quality_score"], 75)  # Default melo score

    def test_recommend_for_quality_achievable(self):
        """Test quality recommendation for achievable target"""
        result = self.analyzer.recommend_for_quality(target_score=85.0, device="cuda")

        self.assertIsInstance(result, PipelineConfig)
        scores = self.analyzer.get_quality_scores(result)
        self.assertGreaterEqual(scores["overall"], 85.0)

    def test_recommend_for_quality_high(self):
        """Test quality recommendation for high target"""
        result = self.analyzer.recommend_for_quality(target_score=90.0, device="cuda")

        self.assertIsInstance(result, PipelineConfig)
        scores = self.analyzer.get_quality_scores(result)
        self.assertGreaterEqual(scores["overall"], 89.0)

    def test_recommend_for_quality_impossible(self):
        """Test quality recommendation for impossible target"""
        result = self.analyzer.recommend_for_quality(target_score=100.0, device="cuda")

        # Should return fallback high-quality config
        self.assertIsInstance(result, PipelineConfig)


class TestResourcePlanner(unittest.TestCase):
    """Test ResourcePlanner class"""

    def setUp(self):
        self.planner = ResourcePlanner()
        self.config = PipelineConfig(
            stt_backend="whisper",
            llm_backend="transformers",
            tts_backend="parler",
            device="cuda",
        )

    def test_plan_resources_cuda(self):
        """Test resource planning for CUDA device"""
        result = self.planner.plan_resources(self.config)

        self.assertGreater(result["min_ram_gb"], 0)
        self.assertGreater(result["recommended_ram_gb"], result["min_ram_gb"])
        self.assertGreater(result["min_vram_gb"], 0)
        self.assertGreater(result["recommended_vram_gb"], result["min_vram_gb"])
        self.assertEqual(result["min_cpu_cores"], 4)
        self.assertEqual(result["recommended_cpu_cores"], 8)
        self.assertGreater(result["disk_space_gb"], 0)
        self.assertFalse(result["network_required"])
        self.assertEqual(result["estimated_setup_time_min"], 7)

    def test_plan_resources_cpu(self):
        """Test resource planning for CPU device"""
        config = PipelineConfig(
            stt_backend="whisper",
            llm_backend="transformers",
            tts_backend="parler",
            device="cpu",
        )
        result = self.planner.plan_resources(config)

        self.assertEqual(result["min_vram_gb"], 0)
        self.assertEqual(result["recommended_vram_gb"], 0)

    def test_plan_resources_api_backend(self):
        """Test resource planning with API backend"""
        config = PipelineConfig(
            stt_backend="whisper",
            llm_backend="open_api",
            tts_backend="parler",
            device="cuda",
        )
        result = self.planner.plan_resources(config)

        self.assertTrue(result["network_required"])

    def test_compare_plans_single(self):
        """Test plan comparison with single config"""
        result = self.planner.compare_plans([self.config])

        self.assertEqual(len(result), 1)
        self.assertIn("ram_gb", result[0])

    def test_compare_plans_multiple(self):
        """Test plan comparison with multiple configs"""
        configs = [
            PipelineConfig(stt_backend="whisper", llm_backend="transformers", tts_backend="parler"),
            PipelineConfig(stt_backend="moonshine", llm_backend="open_api", tts_backend="pocket"),
            PipelineConfig(stt_backend="faster-whisper", llm_backend="mlx-lm", tts_backend="melo"),
        ]
        result = self.planner.compare_plans(configs)

        self.assertEqual(len(result), 3)
        # Results should be sorted by RAM (lowest first)
        self.assertLessEqual(result[0]["ram_gb"], result[1]["ram_gb"])

    def test_find_optimal_config_relaxed(self):
        """Test finding optimal config with relaxed constraints"""
        constraints = {
            "max_memory_gb": 24.0,
            "max_latency_ms": 10000,
            "min_quality_score": 75,
            "device": "cuda",
        }
        result = self.planner.find_optimal_config(constraints)

        self.assertIsInstance(result, PipelineConfig)

    def test_find_optimal_config_tight(self):
        """Test finding optimal config with tight constraints"""
        constraints = {
            "max_memory_gb": 4.0,
            "max_latency_ms": 3000,
            "min_quality_score": 70,
            "device": "cuda",
        }
        result = self.planner.find_optimal_config(constraints)

        self.assertIsInstance(result, PipelineConfig)
        # Should select lightweight backends
        self.assertIn(result.stt_backend, ["moonshine", "paraformer", "parakeet-tdt"])

    def test_find_optimal_config_impossible(self):
        """Test finding optimal config with impossible constraints"""
        constraints = {
            "max_memory_gb": 0.5,
            "max_latency_ms": 100,
            "min_quality_score": 95,
            "device": "cuda",
        }
        result = self.planner.find_optimal_config(constraints)

        # Should return minimal fallback config
        self.assertIsInstance(result, PipelineConfig)

    def test_estimate_cost_cuda_only(self):
        """Test cost estimation for CUDA-only config"""
        result = self.planner.estimate_cost(self.config, hours=2.0, gpu_cost_per_hour=1.5)

        self.assertEqual(result["gpu_cost"], 3.0)
        self.assertEqual(result["api_cost"], 0)
        self.assertEqual(result["total_cost"], 3.0)
        self.assertEqual(result["hours"], 2.0)

    def test_estimate_cost_with_api(self):
        """Test cost estimation with API backend"""
        config = PipelineConfig(
            stt_backend="whisper",
            llm_backend="open_api",
            tts_backend="parler",
            device="cuda",
        )
        result = self.planner.estimate_cost(config, hours=1.0, gpu_cost_per_hour=1.0)

        self.assertEqual(result["gpu_cost"], 1.0)
        self.assertGreater(result["api_cost"], 0)
        self.assertGreater(result["total_cost"], 1.0)

    def test_estimate_cost_cpu_with_api(self):
        """Test cost estimation for CPU with API"""
        config = PipelineConfig(
            stt_backend="whisper",
            llm_backend="open_api",
            tts_backend="parler",
            device="cpu",
        )
        result = self.planner.estimate_cost(config, hours=1.0, gpu_cost_per_hour=1.0)

        self.assertEqual(result["gpu_cost"], 0)
        self.assertGreater(result["api_cost"], 0)

    def test_generate_report(self):
        """Test report generation"""
        result = self.planner.generate_report(self.config)

        self.assertIsInstance(result, str)
        self.assertIn("Resource Planning Report", result)
        self.assertIn("Configuration:", result)
        self.assertIn("Memory Requirements:", result)
        self.assertIn("Recommended GPUs:", result)
        self.assertIn("Performance Metrics:", result)
        self.assertIn("Quality Scores:", result)

    def test_generate_report_lightweight(self):
        """Test report generation for lightweight config"""
        config = PipelineConfig(
            stt_backend="moonshine",
            llm_backend="open_api",
            tts_backend="pocket",
            device="cpu",
        )
        result = self.planner.generate_report(config)

        self.assertIn("moonshine", result)
        self.assertIn("open_api", result)
        self.assertIn("pocket", result)


if __name__ == "__main__":
    unittest.main()
