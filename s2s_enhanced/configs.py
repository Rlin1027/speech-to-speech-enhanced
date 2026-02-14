"""
Pipeline Configuration Management

Provides presets, builder pattern, device optimization, and CLI argument mapping
for speech-to-speech pipelines.
"""

import json
import platform
from typing import Optional, Dict, List, Any
from .analysis import PipelineConfig

# Extract validation constants from PipelineConfig
VALID_STT_BACKENDS = list(PipelineConfig.VALID_STT_BACKENDS)
VALID_LLM_BACKENDS = list(PipelineConfig.VALID_LLM_BACKENDS)
VALID_TTS_BACKENDS = list(PipelineConfig.VALID_TTS_BACKENDS)
VALID_CONNECTION_MODES = list(PipelineConfig.VALID_CONNECTION_MODES)
VALID_DEVICES = list(PipelineConfig.VALID_DEVICES)


class PipelinePresets:
    """Predefined pipeline configurations for common use cases"""

    @staticmethod
    def _get_default_device():
        """Get platform-appropriate default device"""
        return "mps" if platform.system() == "Darwin" else "cuda"

    @classmethod
    def _get_presets(cls):
        """Generate platform-aware presets"""
        default_device = cls._get_default_device()

        return {
            "low_latency": {
                "description": "Fastest pipeline with minimal latency",
                "target_use_case": "Real-time conversations, live streaming",
                "estimated_latency_ms": 150,
                "config": {
                    "stt_backend": "parakeet-tdt",
                    "llm_backend": "open_api",
                    "tts_backend": "kokoro",
                    "device": default_device,
                    "connection_mode": "local",
                }
            },
            "high_quality": {
                "description": "Best quality output with higher latency",
                "target_use_case": "Content creation, podcasts, interviews",
                "estimated_latency_ms": 800,
                "config": {
                    "stt_backend": "whisper",
                    "llm_backend": "transformers",
                    "tts_backend": "parler",
                    "device": default_device,
                    "connection_mode": "local",
                }
            },
            "mac_optimized": {
                "description": "Optimized for Apple Silicon Macs",
                "target_use_case": "macOS development and testing",
                "estimated_latency_ms": 250,
                "config": {
                    "stt_backend": "parakeet-tdt",
                    "llm_backend": "mlx-lm",
                    "tts_backend": "kokoro",
                    "device": "mps",
                    "connection_mode": "local",
                }
            },
            "cpu_only": {
                "description": "CPU-only pipeline for systems without GPU",
                "target_use_case": "Servers without GPU, edge devices",
                "estimated_latency_ms": 1200,
                "config": {
                    "stt_backend": "faster-whisper",
                    "llm_backend": "transformers",
                    "tts_backend": "melo",
                    "device": "cpu",
                    "connection_mode": "local",
                }
            },
            "multilingual": {
                "description": "Multi-language support with good quality",
                "target_use_case": "International applications, translation",
                "estimated_latency_ms": 600,
                "config": {
                    "stt_backend": "whisper",
                    "llm_backend": "open_api",
                    "tts_backend": "facebookMMS",
                    "device": default_device,
                    "connection_mode": "local",
                }
            },
            "lightweight": {
                "description": "Minimal resources and dependencies",
                "target_use_case": "Resource-constrained environments",
                "estimated_latency_ms": 400,
                "config": {
                    "stt_backend": "moonshine",
                    "llm_backend": "open_api",
                    "tts_backend": "pocket",
                    "device": "cpu",
                    "connection_mode": "local",
                }
            },
            "streaming": {
                "description": "Optimized for streaming connections",
                "target_use_case": "WebSocket applications, browser clients",
                "estimated_latency_ms": 200,
                "config": {
                    "stt_backend": "parakeet-tdt",
                    "llm_backend": "open_api",
                    "tts_backend": "kokoro",
                    "device": default_device,
                    "connection_mode": "websocket",
                }
            },
        }

    @classmethod
    def low_latency(cls) -> PipelineConfig:
        """Fastest pipeline: parakeet-tdt STT, open_api LLM, kokoro TTS"""
        return PipelineConfig(**cls._get_presets()["low_latency"]["config"])

    @classmethod
    def high_quality(cls) -> PipelineConfig:
        """Best quality: whisper STT, transformers LLM, parler TTS"""
        return PipelineConfig(**cls._get_presets()["high_quality"]["config"])

    @classmethod
    def mac_optimized(cls) -> PipelineConfig:
        """Best for macOS: parakeet-tdt STT, mlx-lm LLM, kokoro TTS, mps"""
        return PipelineConfig(**cls._get_presets()["mac_optimized"]["config"])

    @classmethod
    def cpu_only(cls) -> PipelineConfig:
        """CPU-only: faster-whisper STT, transformers LLM, melo TTS, cpu"""
        return PipelineConfig(**cls._get_presets()["cpu_only"]["config"])

    @classmethod
    def multilingual(cls) -> PipelineConfig:
        """Multi-language: whisper STT, open_api LLM, facebookMMS TTS"""
        return PipelineConfig(**cls._get_presets()["multilingual"]["config"])

    @classmethod
    def lightweight(cls) -> PipelineConfig:
        """Minimal resources: moonshine STT, open_api LLM, pocket TTS, cpu"""
        return PipelineConfig(**cls._get_presets()["lightweight"]["config"])

    @classmethod
    def streaming(cls) -> PipelineConfig:
        """Optimized for streaming: parakeet-tdt STT, open_api LLM, kokoro TTS, websocket"""
        return PipelineConfig(**cls._get_presets()["streaming"]["config"])

    @classmethod
    def list_presets(cls) -> List[str]:
        """List all available preset names"""
        return list(cls._get_presets().keys())

    @classmethod
    def get_preset(cls, name: str) -> PipelineConfig:
        """Get a preset configuration by name"""
        presets = cls._get_presets()
        if name not in presets:
            raise ValueError(f"Unknown preset '{name}'. Available: {cls.list_presets()}")
        return PipelineConfig(**presets[name]["config"])

    @classmethod
    def describe_preset(cls, name: str) -> Dict[str, Any]:
        """Get detailed description of a preset"""
        presets = cls._get_presets()
        if name not in presets:
            raise ValueError(f"Unknown preset '{name}'. Available: {cls.list_presets()}")
        preset = presets[name]
        return {
            "name": name,
            "description": preset["description"],
            "target_use_case": preset["target_use_case"],
            "estimated_latency_ms": preset["estimated_latency_ms"],
        }


class PipelineBuilder:
    """Fluent builder pattern for constructing pipeline configs with validation"""

    def __init__(self):
        # Auto-detect safe default device based on platform
        if platform.system() == "Darwin":
            default_device = "mps"
        else:
            default_device = "cuda"

        self._config = {
            "vad_threshold": 0.3,
            "vad_sample_rate": 16000,
            "vad_min_silence_ms": 1000,
            "vad_min_speech_ms": 500,
            "stt_backend": "whisper",
            "llm_backend": "transformers",
            "tts_backend": "parler",
            "connection_mode": "local",
            "device": default_device,
            "language": "en",
        }

    def set_stt(self, backend: str) -> 'PipelineBuilder':
        """Set STT backend with validation"""
        if backend not in VALID_STT_BACKENDS:
            raise ValueError(f"Invalid STT backend '{backend}'. Valid: {VALID_STT_BACKENDS}")
        self._config["stt_backend"] = backend
        return self

    def set_llm(self, backend: str) -> 'PipelineBuilder':
        """Set LLM backend with validation"""
        if backend not in VALID_LLM_BACKENDS:
            raise ValueError(f"Invalid LLM backend '{backend}'. Valid: {VALID_LLM_BACKENDS}")
        self._config["llm_backend"] = backend
        return self

    def set_tts(self, backend: str) -> 'PipelineBuilder':
        """Set TTS backend with validation"""
        if backend not in VALID_TTS_BACKENDS:
            raise ValueError(f"Invalid TTS backend '{backend}'. Valid: {VALID_TTS_BACKENDS}")
        self._config["tts_backend"] = backend
        return self

    def set_device(self, device: str) -> 'PipelineBuilder':
        """Set device with validation"""
        if device not in VALID_DEVICES:
            raise ValueError(f"Invalid device '{device}'. Valid: {VALID_DEVICES}")
        self._config["device"] = device
        return self

    def set_language(self, lang: str) -> 'PipelineBuilder':
        """Set language"""
        self._config["language"] = lang
        return self

    def set_connection(self, mode: str) -> 'PipelineBuilder':
        """Set connection mode with validation"""
        if mode not in VALID_CONNECTION_MODES:
            raise ValueError(f"Invalid connection mode '{mode}'. Valid: {VALID_CONNECTION_MODES}")
        self._config["connection_mode"] = mode
        return self

    def set_vad(
        self,
        threshold: Optional[float] = None,
        sample_rate: Optional[int] = None,
        min_silence_ms: Optional[int] = None,
        min_speech_ms: Optional[int] = None,
    ) -> 'PipelineBuilder':
        """Set VAD parameters"""
        if threshold is not None:
            self._config["vad_threshold"] = threshold
        if sample_rate is not None:
            self._config["vad_sample_rate"] = sample_rate
        if min_silence_ms is not None:
            self._config["vad_min_silence_ms"] = min_silence_ms
        if min_speech_ms is not None:
            self._config["vad_min_speech_ms"] = min_speech_ms
        return self

    def from_preset(self, name: str) -> 'PipelineBuilder':
        """Load a preset as starting point, then customize"""
        preset_config = PipelinePresets.get_preset(name)
        # Update only the fields that are in the preset
        self._config["stt_backend"] = preset_config.stt_backend
        self._config["llm_backend"] = preset_config.llm_backend
        self._config["tts_backend"] = preset_config.tts_backend
        self._config["device"] = preset_config.device
        self._config["connection_mode"] = preset_config.connection_mode
        return self

    def build(self) -> PipelineConfig:
        """Build and validate the final configuration"""
        # Validate MLX backends require device=mps
        mlx_backends = ["whisper-mlx", "mlx-audio-whisper", "mlx-lm"]
        device = self._config["device"]
        stt = self._config["stt_backend"]
        llm = self._config["llm_backend"]

        if stt in mlx_backends and device != "mps":
            raise ValueError(f"STT backend '{stt}' requires device='mps', got '{device}'")
        if llm in mlx_backends and device != "mps":
            raise ValueError(f"LLM backend '{llm}' requires device='mps', got '{device}'")

        # Validate CUDA not on darwin
        if device == "cuda" and platform.system() == "Darwin":
            raise ValueError("CUDA device not available on macOS (Darwin). Use 'mps' or 'cpu'")

        # Validate mps only on darwin
        if device == "mps" and platform.system() != "Darwin":
            raise ValueError("MPS device only available on macOS (Darwin). Use 'cuda' or 'cpu'")

        return PipelineConfig(**self._config)

    def estimate_latency(self) -> float:
        """Rough total latency estimate in ms before building"""
        # Base latency estimates per component (rough averages)
        stt_latency = {
            "whisper": 300, "faster-whisper": 200, "whisper-mlx": 180,
            "mlx-audio-whisper": 180, "paraformer": 150, "parakeet-tdt": 100,
            "moonshine": 120,
        }
        llm_latency = {
            "transformers": 400, "open_api": 150, "mlx-lm": 200,
        }
        tts_latency = {
            "parler": 350, "melo": 200, "chatTTS": 250,
            "facebookMMS": 220, "pocket": 100, "kokoro": 80,
        }

        # Device multipliers
        device_multiplier = {
            "cuda": 1.0, "mps": 1.3, "cpu": 3.0,
        }

        stt = stt_latency.get(self._config["stt_backend"], 200)
        llm = llm_latency.get(self._config["llm_backend"], 300)
        tts = tts_latency.get(self._config["tts_backend"], 200)
        multiplier = device_multiplier.get(self._config["device"], 1.0)

        vad_overhead = 20
        return (stt + llm + tts) * multiplier + vad_overhead


class DeviceOptimizer:
    """Recommend optimal device placement for pipeline components"""

    _COMPONENT_LATENCY = {
        "cuda": {"stt": 1.0, "llm": 1.0, "tts": 1.0},
        "mps": {"stt": 1.3, "llm": 1.2, "tts": 1.3},
        "cpu": {"stt": 3.5, "llm": 4.0, "tts": 3.0},
    }

    _DEVICE_FEATURES = {
        "cuda": {"fp16": True, "bf16": True, "int8": True, "streaming": True},
        "mps": {"fp16": True, "bf16": False, "int8": True, "streaming": True},
        "cpu": {"fp16": False, "bf16": False, "int8": True, "streaming": True},
    }

    @classmethod
    def recommend(
        cls,
        platform_name: str = "linux",
        available_devices: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Recommend optimal device per component with reasoning"""
        if available_devices is None:
            if platform_name.lower() == "darwin":
                available_devices = ["mps", "cpu"]
            else:
                # Assume CUDA available on linux by default
                available_devices = ["cuda", "cpu"]

        # Pick the best available device
        if "cuda" in available_devices:
            recommended = "cuda"
            reasoning = "CUDA provides best performance for all components"
        elif "mps" in available_devices:
            recommended = "mps"
            reasoning = "MPS provides good performance on Apple Silicon"
        else:
            recommended = "cpu"
            reasoning = "CPU fallback, only option available"

        return {
            "recommended_device": recommended,
            "stt": recommended,
            "llm": recommended,
            "tts": recommended,
            "reasoning": reasoning,
            "platform": platform_name,
            "available_devices": available_devices,
        }

    @classmethod
    def estimate_speedup(
        cls,
        config: PipelineConfig,
        from_device: str,
        to_device: str,
    ) -> Dict[str, float]:
        """Estimate speedup factor per component when changing device"""
        from_latency = cls._COMPONENT_LATENCY.get(from_device, cls._COMPONENT_LATENCY["cpu"])
        to_latency = cls._COMPONENT_LATENCY.get(to_device, cls._COMPONENT_LATENCY["cpu"])

        return {
            "stt": from_latency["stt"] / to_latency["stt"],
            "llm": from_latency["llm"] / to_latency["llm"],
            "tts": from_latency["tts"] / to_latency["tts"],
            "overall": (
                from_latency["stt"] + from_latency["llm"] + from_latency["tts"]
            ) / (
                to_latency["stt"] + to_latency["llm"] + to_latency["tts"]
            ),
        }

    @classmethod
    def get_device_capabilities(cls, device: str) -> Dict[str, bool]:
        """Get supported features for a device"""
        return cls._DEVICE_FEATURES.get(device, cls._DEVICE_FEATURES["cpu"])

    @classmethod
    def optimize_config(cls, config: PipelineConfig, target_device: str) -> PipelineConfig:
        """Create new PipelineConfig optimized for target device"""
        new_config_dict = {
            "vad_threshold": config.vad_threshold,
            "vad_sample_rate": config.vad_sample_rate,
            "vad_min_silence_ms": config.vad_min_silence_ms,
            "vad_min_speech_ms": config.vad_min_speech_ms,
            "stt_backend": config.stt_backend,
            "llm_backend": config.llm_backend,
            "tts_backend": config.tts_backend,
            "connection_mode": config.connection_mode,
            "device": target_device,
            "language": config.language,
        }

        # Adjust backends for device compatibility
        if target_device == "mps":
            # Prefer MLX backends on Apple Silicon
            if config.stt_backend in ["whisper", "faster-whisper"]:
                new_config_dict["stt_backend"] = "whisper-mlx"
            if config.llm_backend == "transformers":
                new_config_dict["llm_backend"] = "mlx-lm"
        elif target_device == "cpu":
            # Use CPU-friendly backends
            if config.stt_backend in ["whisper-mlx", "mlx-audio-whisper"]:
                new_config_dict["stt_backend"] = "faster-whisper"
            if config.llm_backend == "mlx-lm":
                new_config_dict["llm_backend"] = "transformers"
        elif target_device == "cuda":
            # Use CUDA-optimized backends
            if config.stt_backend in ["whisper-mlx", "mlx-audio-whisper"]:
                new_config_dict["stt_backend"] = "faster-whisper"
            if config.llm_backend == "mlx-lm":
                new_config_dict["llm_backend"] = "transformers"

        return PipelineConfig(**new_config_dict)


class ArgumentMapper:
    """Map PipelineConfig to command-line arguments for s2s_pipeline.py"""

    @staticmethod
    def to_cli_args(config: PipelineConfig) -> List[str]:
        """Convert PipelineConfig to command line arguments"""
        args = []

        # STT backend
        args.extend(["--stt", config.stt_backend])

        # LLM backend
        args.extend(["--llm", config.llm_backend])

        # TTS backend
        args.extend(["--tts", config.tts_backend])

        # Device
        args.extend(["--device", config.device])

        # Connection mode
        args.extend(["--mode", config.connection_mode])

        # Language
        args.extend(["--language", config.language])

        # VAD parameters
        args.extend(["--vad_threshold", str(config.vad_threshold)])
        args.extend(["--vad_sample_rate", str(config.vad_sample_rate)])
        args.extend(["--vad_min_silence_ms", str(config.vad_min_silence_ms)])
        args.extend(["--vad_min_speech_ms", str(config.vad_min_speech_ms)])

        return args

    @staticmethod
    def to_dict(config: PipelineConfig) -> Dict[str, Any]:
        """Convert PipelineConfig to flat dictionary"""
        return {
            "stt": config.stt_backend,
            "llm": config.llm_backend,
            "tts": config.tts_backend,
            "device": config.device,
            "mode": config.connection_mode,
            "language": config.language,
            "vad_threshold": config.vad_threshold,
            "vad_sample_rate": config.vad_sample_rate,
            "vad_min_silence_ms": config.vad_min_silence_ms,
            "vad_min_speech_ms": config.vad_min_speech_ms,
        }

    @staticmethod
    def from_cli_args(args: List[str]) -> PipelineConfig:
        """Parse CLI arguments back to PipelineConfig"""
        config_dict = {
            "vad_threshold": 0.3,
            "vad_sample_rate": 16000,
            "vad_min_silence_ms": 1000,
            "vad_min_speech_ms": 500,
            "stt_backend": "whisper",
            "llm_backend": "transformers",
            "tts_backend": "parler",
            "connection_mode": "local",
            "device": "cuda",
            "language": "en",
        }

        i = 0
        while i < len(args):
            arg = args[i]
            if arg.startswith("--") and i + 1 < len(args):
                key = arg[2:]
                value = args[i + 1]

                if key == "stt":
                    config_dict["stt_backend"] = value
                elif key == "llm":
                    config_dict["llm_backend"] = value
                elif key == "tts":
                    config_dict["tts_backend"] = value
                elif key == "device":
                    config_dict["device"] = value
                elif key == "mode":
                    config_dict["connection_mode"] = value
                elif key == "language":
                    config_dict["language"] = value
                elif key == "vad_threshold":
                    config_dict["vad_threshold"] = float(value)
                elif key == "vad_sample_rate":
                    config_dict["vad_sample_rate"] = int(value)
                elif key == "vad_min_silence_ms":
                    config_dict["vad_min_silence_ms"] = int(value)
                elif key == "vad_min_speech_ms":
                    config_dict["vad_min_speech_ms"] = int(value)

                i += 2
            else:
                i += 1

        return PipelineConfig(**config_dict)

    @staticmethod
    def to_json_config(config: PipelineConfig) -> str:
        """Convert PipelineConfig to JSON string"""
        config_dict = ArgumentMapper.to_dict(config)
        return json.dumps(config_dict, indent=2)

    @staticmethod
    def diff(config1: PipelineConfig, config2: PipelineConfig) -> Dict[str, Dict[str, Any]]:
        """Find differences between two configs"""
        dict1 = ArgumentMapper.to_dict(config1)
        dict2 = ArgumentMapper.to_dict(config2)

        differences = {}
        all_keys = set(dict1.keys()) | set(dict2.keys())

        for key in all_keys:
            val1 = dict1.get(key)
            val2 = dict2.get(key)
            if val1 != val2:
                differences[key] = {"config1": val1, "config2": val2}

        return differences
