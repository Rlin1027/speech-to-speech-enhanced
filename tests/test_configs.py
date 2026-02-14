"""
Comprehensive tests for s2s_enhanced.configs module
"""

import json
import platform
import pytest
from s2s_enhanced.configs import (
    PipelinePresets,
    PipelineBuilder,
    DeviceOptimizer,
    ArgumentMapper,
)
from s2s_enhanced.analysis import PipelineConfig


class TestPipelinePresets:
    """Test PipelinePresets class"""

    def test_low_latency_preset(self):
        """Test low_latency preset returns valid config"""
        config = PipelinePresets.low_latency()
        assert isinstance(config, PipelineConfig)
        assert config.stt_backend == "parakeet-tdt"
        assert config.llm_backend == "open_api"
        assert config.tts_backend == "kokoro"
        # Device is platform-dependent
        if platform.system() == "Darwin":
            assert config.device == "mps"
        else:
            assert config.device == "cuda"

    def test_high_quality_preset(self):
        """Test high_quality preset returns valid config"""
        config = PipelinePresets.high_quality()
        assert isinstance(config, PipelineConfig)
        assert config.stt_backend == "whisper"
        assert config.llm_backend == "transformers"
        assert config.tts_backend == "parler"
        # Device is platform-dependent
        if platform.system() == "Darwin":
            assert config.device == "mps"
        else:
            assert config.device == "cuda"

    def test_mac_optimized_preset(self):
        """Test mac_optimized preset returns valid config"""
        config = PipelinePresets.mac_optimized()
        assert isinstance(config, PipelineConfig)
        assert config.stt_backend == "parakeet-tdt"
        assert config.llm_backend == "mlx-lm"
        assert config.tts_backend == "kokoro"
        assert config.device == "mps"

    def test_cpu_only_preset(self):
        """Test cpu_only preset returns valid config"""
        config = PipelinePresets.cpu_only()
        assert isinstance(config, PipelineConfig)
        assert config.stt_backend == "faster-whisper"
        assert config.llm_backend == "transformers"
        assert config.tts_backend == "melo"
        assert config.device == "cpu"

    def test_multilingual_preset(self):
        """Test multilingual preset returns valid config"""
        config = PipelinePresets.multilingual()
        assert isinstance(config, PipelineConfig)
        assert config.stt_backend == "whisper"
        assert config.llm_backend == "open_api"
        assert config.tts_backend == "facebookMMS"

    def test_lightweight_preset(self):
        """Test lightweight preset returns valid config"""
        config = PipelinePresets.lightweight()
        assert isinstance(config, PipelineConfig)
        assert config.stt_backend == "moonshine"
        assert config.llm_backend == "open_api"
        assert config.tts_backend == "pocket"
        assert config.device == "cpu"

    def test_streaming_preset(self):
        """Test streaming preset returns valid config"""
        config = PipelinePresets.streaming()
        assert isinstance(config, PipelineConfig)
        assert config.connection_mode == "websocket"
        assert config.stt_backend == "parakeet-tdt"
        assert config.tts_backend == "kokoro"

    def test_list_presets(self):
        """Test list_presets returns all preset names"""
        presets = PipelinePresets.list_presets()
        assert isinstance(presets, list)
        assert len(presets) == 7
        assert "low_latency" in presets
        assert "high_quality" in presets
        assert "mac_optimized" in presets
        assert "cpu_only" in presets
        assert "multilingual" in presets
        assert "lightweight" in presets
        assert "streaming" in presets

    def test_get_preset_valid(self):
        """Test get_preset with valid name"""
        config = PipelinePresets.get_preset("low_latency")
        assert isinstance(config, PipelineConfig)
        assert config.stt_backend == "parakeet-tdt"

    def test_get_preset_invalid(self):
        """Test get_preset with invalid name raises ValueError"""
        with pytest.raises(ValueError, match="Unknown preset"):
            PipelinePresets.get_preset("nonexistent")

    def test_describe_preset_valid(self):
        """Test describe_preset returns detailed info"""
        desc = PipelinePresets.describe_preset("low_latency")
        assert desc["name"] == "low_latency"
        assert "description" in desc
        assert "target_use_case" in desc
        assert "estimated_latency_ms" in desc
        assert isinstance(desc["estimated_latency_ms"], int)

    def test_describe_preset_invalid(self):
        """Test describe_preset with invalid name raises ValueError"""
        with pytest.raises(ValueError, match="Unknown preset"):
            PipelinePresets.describe_preset("invalid_preset")


class TestPipelineBuilder:
    """Test PipelineBuilder class"""

    def test_builder_default_build(self):
        """Test builder with defaults"""
        config = PipelineBuilder().build()
        assert isinstance(config, PipelineConfig)
        assert config.stt_backend == "whisper"
        assert config.llm_backend == "transformers"
        # Device is platform-dependent: mps on Darwin, cuda on others
        if platform.system() == "Darwin":
            assert config.device == "mps"
        else:
            assert config.device == "cuda"

    def test_set_stt_valid(self):
        """Test set_stt with valid backend"""
        builder = PipelineBuilder().set_stt("faster-whisper")
        config = builder.build()
        assert config.stt_backend == "faster-whisper"

    def test_set_stt_invalid(self):
        """Test set_stt with invalid backend raises ValueError"""
        with pytest.raises(ValueError, match="Invalid STT backend"):
            PipelineBuilder().set_stt("invalid_stt")

    def test_set_llm_valid(self):
        """Test set_llm with valid backend"""
        builder = PipelineBuilder().set_llm("open_api")
        config = builder.build()
        assert config.llm_backend == "open_api"

    def test_set_llm_invalid(self):
        """Test set_llm with invalid backend raises ValueError"""
        with pytest.raises(ValueError, match="Invalid LLM backend"):
            PipelineBuilder().set_llm("invalid_llm")

    def test_set_tts_valid(self):
        """Test set_tts with valid backend"""
        builder = PipelineBuilder().set_tts("kokoro")
        config = builder.build()
        assert config.tts_backend == "kokoro"

    def test_set_tts_invalid(self):
        """Test set_tts with invalid backend raises ValueError"""
        with pytest.raises(ValueError, match="Invalid TTS backend"):
            PipelineBuilder().set_tts("invalid_tts")

    def test_set_device_valid(self):
        """Test set_device with valid device"""
        builder = PipelineBuilder().set_device("cpu")
        config = builder.build()
        assert config.device == "cpu"

    def test_set_device_invalid(self):
        """Test set_device with invalid device raises ValueError"""
        with pytest.raises(ValueError, match="Invalid device"):
            PipelineBuilder().set_device("invalid_device")

    def test_set_language(self):
        """Test set_language"""
        builder = PipelineBuilder().set_language("es")
        config = builder.build()
        assert config.language == "es"

    def test_set_connection_valid(self):
        """Test set_connection with valid mode"""
        builder = PipelineBuilder().set_connection("websocket")
        config = builder.build()
        assert config.connection_mode == "websocket"

    def test_set_connection_invalid(self):
        """Test set_connection with invalid mode raises ValueError"""
        with pytest.raises(ValueError, match="Invalid connection mode"):
            PipelineBuilder().set_connection("invalid_mode")

    def test_set_vad_all_params(self):
        """Test set_vad with all parameters"""
        builder = PipelineBuilder().set_vad(
            threshold=0.5,
            sample_rate=48000,
            min_silence_ms=2000,
            min_speech_ms=800,
        )
        config = builder.build()
        assert config.vad_threshold == 0.5
        assert config.vad_sample_rate == 48000
        assert config.vad_min_silence_ms == 2000
        assert config.vad_min_speech_ms == 800

    def test_set_vad_partial_params(self):
        """Test set_vad with partial parameters"""
        builder = PipelineBuilder().set_vad(threshold=0.6)
        config = builder.build()
        assert config.vad_threshold == 0.6
        assert config.vad_sample_rate == 16000  # Default

    def test_builder_chaining(self):
        """Test method chaining works"""
        config = (
            PipelineBuilder()
            .set_stt("moonshine")
            .set_llm("open_api")
            .set_tts("pocket")
            .set_device("cpu")
            .set_language("fr")
            .build()
        )
        assert config.stt_backend == "moonshine"
        assert config.llm_backend == "open_api"
        assert config.tts_backend == "pocket"
        assert config.device == "cpu"
        assert config.language == "fr"

    def test_from_preset_loads_config(self):
        """Test from_preset loads preset configuration"""
        builder = PipelineBuilder().from_preset("low_latency")
        config = builder.build()
        assert config.stt_backend == "parakeet-tdt"
        assert config.llm_backend == "open_api"
        assert config.tts_backend == "kokoro"

    def test_from_preset_then_customize(self):
        """Test from_preset followed by customization"""
        config = (
            PipelineBuilder()
            .from_preset("low_latency")
            .set_language("de")
            .set_vad(threshold=0.4)
            .build()
        )
        assert config.stt_backend == "parakeet-tdt"  # From preset
        assert config.language == "de"  # Customized
        assert config.vad_threshold == 0.4  # Customized

    def test_build_mlx_stt_requires_mps(self):
        """Test MLX STT backend requires mps device"""
        with pytest.raises(ValueError, match="requires device='mps'"):
            PipelineBuilder().set_stt("whisper-mlx").set_device("cuda").build()

    def test_build_mlx_llm_requires_mps(self):
        """Test MLX LLM backend requires mps device"""
        with pytest.raises(ValueError, match="requires device='mps'"):
            PipelineBuilder().set_llm("mlx-lm").set_device("cpu").build()

    def test_build_cuda_on_darwin_fails(self):
        """Test CUDA device on macOS raises error"""
        if platform.system() == "Darwin":
            with pytest.raises(ValueError, match="CUDA device not available on macOS"):
                PipelineBuilder().set_device("cuda").build()

    def test_build_mps_on_non_darwin_fails(self):
        """Test MPS device on non-macOS raises error"""
        if platform.system() != "Darwin":
            with pytest.raises(ValueError, match="MPS device only available on macOS"):
                PipelineBuilder().set_device("mps").build()

    def test_estimate_latency_returns_float(self):
        """Test estimate_latency returns a positive float"""
        builder = PipelineBuilder()
        latency = builder.estimate_latency()
        assert isinstance(latency, float)
        assert latency > 0

    def test_estimate_latency_varies_by_config(self):
        """Test latency estimates vary based on configuration"""
        fast = PipelineBuilder().set_device("cuda").estimate_latency()
        slow = PipelineBuilder().set_device("cpu").estimate_latency()
        assert slow > fast


class TestDeviceOptimizer:
    """Test DeviceOptimizer class"""

    def test_recommend_darwin_platform(self):
        """Test recommendation for darwin platform"""
        result = DeviceOptimizer.recommend(platform_name="darwin")
        assert result["recommended_device"] == "mps"
        assert result["platform"] == "darwin"
        assert "mps" in result["available_devices"]
        assert "reasoning" in result

    def test_recommend_linux_with_cuda(self):
        """Test recommendation for linux with CUDA"""
        result = DeviceOptimizer.recommend(
            platform_name="linux", available_devices=["cuda", "cpu"]
        )
        assert result["recommended_device"] == "cuda"
        assert "cuda" in result["available_devices"]

    def test_recommend_cpu_only(self):
        """Test recommendation when only CPU available"""
        result = DeviceOptimizer.recommend(
            platform_name="linux", available_devices=["cpu"]
        )
        assert result["recommended_device"] == "cpu"
        assert result["available_devices"] == ["cpu"]

    def test_estimate_speedup_cuda_vs_cpu(self):
        """Test speedup estimate from CPU to CUDA"""
        config = PipelineConfig()
        speedup = DeviceOptimizer.estimate_speedup(config, "cpu", "cuda")
        assert "stt" in speedup
        assert "llm" in speedup
        assert "tts" in speedup
        assert "overall" in speedup
        assert all(v > 1.0 for v in speedup.values())  # CUDA faster than CPU

    def test_estimate_speedup_mps_vs_cpu(self):
        """Test speedup estimate from CPU to MPS"""
        config = PipelineConfig()
        speedup = DeviceOptimizer.estimate_speedup(config, "cpu", "mps")
        assert speedup["overall"] > 1.0  # MPS faster than CPU

    def test_get_device_capabilities_cuda(self):
        """Test CUDA device capabilities"""
        caps = DeviceOptimizer.get_device_capabilities("cuda")
        assert caps["fp16"] is True
        assert caps["bf16"] is True
        assert caps["int8"] is True
        assert caps["streaming"] is True

    def test_get_device_capabilities_mps(self):
        """Test MPS device capabilities"""
        caps = DeviceOptimizer.get_device_capabilities("mps")
        assert caps["fp16"] is True
        assert caps["bf16"] is False
        assert caps["int8"] is True

    def test_get_device_capabilities_cpu(self):
        """Test CPU device capabilities"""
        caps = DeviceOptimizer.get_device_capabilities("cpu")
        assert caps["fp16"] is False
        assert caps["bf16"] is False
        assert caps["int8"] is True

    def test_optimize_config_to_mps(self):
        """Test optimizing config for MPS device"""
        original = PipelineConfig(
            stt_backend="whisper", llm_backend="transformers", device="cuda"
        )
        optimized = DeviceOptimizer.optimize_config(original, "mps")
        assert optimized.device == "mps"
        assert optimized.stt_backend == "whisper-mlx"  # Optimized for MLX
        assert optimized.llm_backend == "mlx-lm"  # Optimized for MLX

    def test_optimize_config_to_cpu(self):
        """Test optimizing config for CPU device"""
        original = PipelineConfig(
            stt_backend="whisper-mlx", llm_backend="mlx-lm", device="mps"
        )
        optimized = DeviceOptimizer.optimize_config(original, "cpu")
        assert optimized.device == "cpu"
        assert optimized.stt_backend == "faster-whisper"  # MLX not available
        assert optimized.llm_backend == "transformers"  # MLX not available

    def test_optimize_config_preserves_other_fields(self):
        """Test optimization preserves non-device fields"""
        original = PipelineConfig(
            language="es", vad_threshold=0.5, connection_mode="websocket"
        )
        optimized = DeviceOptimizer.optimize_config(original, "cpu")
        assert optimized.language == "es"
        assert optimized.vad_threshold == 0.5
        assert optimized.connection_mode == "websocket"


class TestArgumentMapper:
    """Test ArgumentMapper class"""

    def test_to_cli_args_basic(self):
        """Test basic CLI args conversion"""
        config = PipelineConfig()
        args = ArgumentMapper.to_cli_args(config)
        assert isinstance(args, list)
        assert "--stt" in args
        assert "--llm" in args
        assert "--tts" in args
        assert "--device" in args
        assert "--mode" in args

    def test_to_cli_args_values(self):
        """Test CLI args contain correct values"""
        config = PipelineConfig(
            stt_backend="faster-whisper",
            llm_backend="open_api",
            tts_backend="kokoro",
            device="cpu",
        )
        args = ArgumentMapper.to_cli_args(config)
        assert "faster-whisper" in args
        assert "open_api" in args
        assert "kokoro" in args
        assert "cpu" in args

    def test_to_cli_args_vad_params(self):
        """Test VAD parameters in CLI args"""
        config = PipelineConfig(vad_threshold=0.5, vad_sample_rate=48000)
        args = ArgumentMapper.to_cli_args(config)
        assert "--vad_threshold" in args
        assert "0.5" in args
        assert "--vad_sample_rate" in args
        assert "48000" in args

    def test_to_dict_conversion(self):
        """Test config to dictionary conversion"""
        config = PipelineConfig(stt_backend="whisper", device="cuda")
        result = ArgumentMapper.to_dict(config)
        assert isinstance(result, dict)
        assert result["stt"] == "whisper"
        assert result["device"] == "cuda"
        assert result["mode"] == "local"

    def test_from_cli_args_basic(self):
        """Test parsing CLI args back to config"""
        args = ["--stt", "moonshine", "--llm", "open_api", "--device", "cpu"]
        config = ArgumentMapper.from_cli_args(args)
        assert config.stt_backend == "moonshine"
        assert config.llm_backend == "open_api"
        assert config.device == "cpu"

    def test_from_cli_args_vad_params(self):
        """Test parsing VAD parameters from CLI args"""
        args = [
            "--vad_threshold", "0.7",
            "--vad_sample_rate", "32000",
            "--vad_min_silence_ms", "1500",
        ]
        config = ArgumentMapper.from_cli_args(args)
        assert config.vad_threshold == 0.7
        assert config.vad_sample_rate == 32000
        assert config.vad_min_silence_ms == 1500

    def test_from_cli_args_roundtrip(self):
        """Test CLI args roundtrip conversion"""
        original = PipelineConfig(
            stt_backend="whisper",
            llm_backend="transformers",
            tts_backend="parler",
            device="cuda",
            language="es",
        )
        args = ArgumentMapper.to_cli_args(original)
        reconstructed = ArgumentMapper.from_cli_args(args)
        assert reconstructed.stt_backend == original.stt_backend
        assert reconstructed.llm_backend == original.llm_backend
        assert reconstructed.tts_backend == original.tts_backend
        assert reconstructed.device == original.device
        assert reconstructed.language == original.language

    def test_to_json_config_valid_json(self):
        """Test JSON config output is valid JSON"""
        config = PipelineConfig()
        json_str = ArgumentMapper.to_json_config(config)
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)
        assert "stt" in parsed
        assert "llm" in parsed

    def test_to_json_config_contains_all_fields(self):
        """Test JSON config contains all fields"""
        config = PipelineConfig(stt_backend="whisper", device="cpu")
        json_str = ArgumentMapper.to_json_config(config)
        parsed = json.loads(json_str)
        assert parsed["stt"] == "whisper"
        assert parsed["device"] == "cpu"
        assert "vad_threshold" in parsed

    def test_diff_identical_configs(self):
        """Test diff of identical configs returns empty dict"""
        config1 = PipelineConfig()
        config2 = PipelineConfig()
        diff = ArgumentMapper.diff(config1, config2)
        assert diff == {}

    def test_diff_different_configs(self):
        """Test diff finds differences between configs"""
        config1 = PipelineConfig(stt_backend="whisper", device="cuda")
        config2 = PipelineConfig(stt_backend="faster-whisper", device="cpu")
        diff = ArgumentMapper.diff(config1, config2)
        assert "stt" in diff
        assert "device" in diff
        assert diff["stt"]["config1"] == "whisper"
        assert diff["stt"]["config2"] == "faster-whisper"
        assert diff["device"]["config1"] == "cuda"
        assert diff["device"]["config2"] == "cpu"

    def test_diff_multiple_differences(self):
        """Test diff with multiple field differences"""
        config1 = PipelineConfig(
            stt_backend="whisper", llm_backend="transformers", language="en"
        )
        config2 = PipelineConfig(
            stt_backend="moonshine", llm_backend="open_api", language="es"
        )
        diff = ArgumentMapper.diff(config1, config2)
        assert len(diff) == 3
        assert "stt" in diff
        assert "llm" in diff
        assert "language" in diff
