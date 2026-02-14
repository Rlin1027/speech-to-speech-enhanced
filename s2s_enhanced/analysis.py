"""
Speech-to-Speech Pipeline Analysis Module

Provides configuration management, component catalog, compatibility checking,
latency modeling, and pipeline comparison tools for S2S systems.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
import sys


@dataclass
class PipelineConfig:
    """Configuration for a complete S2S pipeline."""

    vad_threshold: float = 0.3
    vad_sample_rate: int = 16000
    vad_min_silence_ms: int = 1000
    vad_min_speech_ms: int = 500
    stt_backend: str = "whisper"
    llm_backend: str = "transformers"
    tts_backend: str = "parler"
    connection_mode: str = "local"
    device: str = "cuda"
    language: str = "en"

    VALID_STT_BACKENDS = {"whisper", "faster-whisper", "whisper-mlx", "mlx-audio-whisper",
                          "paraformer", "parakeet-tdt", "moonshine"}
    VALID_LLM_BACKENDS = {"transformers", "open_api", "mlx-lm"}
    VALID_TTS_BACKENDS = {"parler", "melo", "chatTTS", "facebookMMS", "pocket", "kokoro"}
    VALID_CONNECTION_MODES = {"local", "socket", "websocket"}
    VALID_DEVICES = {"cuda", "cpu", "mps"}

    def __post_init__(self):
        """Validate backend choices."""
        if self.stt_backend not in self.VALID_STT_BACKENDS:
            raise ValueError(f"Invalid stt_backend: {self.stt_backend}. "
                           f"Must be one of {self.VALID_STT_BACKENDS}")

        if self.llm_backend not in self.VALID_LLM_BACKENDS:
            raise ValueError(f"Invalid llm_backend: {self.llm_backend}. "
                           f"Must be one of {self.VALID_LLM_BACKENDS}")

        if self.tts_backend not in self.VALID_TTS_BACKENDS:
            raise ValueError(f"Invalid tts_backend: {self.tts_backend}. "
                           f"Must be one of {self.VALID_TTS_BACKENDS}")

        if self.connection_mode not in self.VALID_CONNECTION_MODES:
            raise ValueError(f"Invalid connection_mode: {self.connection_mode}. "
                           f"Must be one of {self.VALID_CONNECTION_MODES}")

        if self.device not in self.VALID_DEVICES:
            raise ValueError(f"Invalid device: {self.device}. "
                           f"Must be one of {self.VALID_DEVICES}")

    @property
    def num_components(self) -> int:
        """Always 4: VAD + STT + LLM + TTS."""
        return 4

    @property
    def is_local(self) -> bool:
        """Check if using local connection mode."""
        return self.connection_mode == "local"

    @property
    def uses_mlx(self) -> bool:
        """Check if any MLX backend is used."""
        return ("mlx" in self.stt_backend or
                "mlx" in self.llm_backend or
                "mlx" in self.tts_backend)

    @property
    def pipeline_stages(self) -> List[str]:
        """List of pipeline stage names."""
        return ["VAD", "STT", "LLM", "TTS"]


class ComponentCatalog:
    """Registry of all available components with metadata."""

    COMPONENTS = {
        # STT Components
        "whisper": {
            "name": "whisper",
            "type": "stt",
            "streaming": False,
            "languages": ["en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"],
            "devices": ["cuda", "cpu"],
            "platform": ["all"],
            "model_size_mb": 1500,
            "description": "OpenAI Whisper speech recognition"
        },
        "faster-whisper": {
            "name": "faster-whisper",
            "type": "stt",
            "streaming": True,
            "languages": ["en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"],
            "devices": ["cuda", "cpu"],
            "platform": ["all"],
            "model_size_mb": 1500,
            "description": "Faster Whisper with CTranslate2"
        },
        "whisper-mlx": {
            "name": "whisper-mlx",
            "type": "stt",
            "streaming": False,
            "languages": ["en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"],
            "devices": ["mps"],
            "platform": ["darwin"],
            "model_size_mb": 1500,
            "description": "Whisper optimized for Apple Silicon"
        },
        "mlx-audio-whisper": {
            "name": "mlx-audio-whisper",
            "type": "stt",
            "streaming": False,
            "languages": ["en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"],
            "devices": ["mps"],
            "platform": ["darwin"],
            "model_size_mb": 1500,
            "description": "MLX audio Whisper implementation"
        },
        "paraformer": {
            "name": "paraformer",
            "type": "stt",
            "streaming": True,
            "languages": ["zh", "en"],
            "devices": ["cuda", "cpu"],
            "platform": ["all"],
            "model_size_mb": 800,
            "description": "Alibaba Paraformer for Chinese/English"
        },
        "parakeet-tdt": {
            "name": "parakeet-tdt",
            "type": "stt",
            "streaming": True,
            "languages": ["en"],
            "devices": ["cuda", "cpu"],
            "platform": ["all"],
            "model_size_mb": 600,
            "description": "NVIDIA Parakeet TDT"
        },
        "moonshine": {
            "name": "moonshine",
            "type": "stt",
            "streaming": True,
            "languages": ["en"],
            "devices": ["cuda", "cpu", "mps"],
            "platform": ["all"],
            "model_size_mb": 400,
            "description": "Lightweight Moonshine ASR"
        },

        # LLM Components
        "transformers": {
            "name": "transformers",
            "type": "llm",
            "streaming": True,
            "languages": ["en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"],
            "devices": ["cuda", "cpu"],
            "platform": ["all"],
            "model_size_mb": 7000,
            "description": "HuggingFace Transformers LLM"
        },
        "open_api": {
            "name": "open_api",
            "type": "llm",
            "streaming": True,
            "languages": ["en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"],
            "devices": ["cpu"],
            "platform": ["all"],
            "model_size_mb": 0,
            "description": "OpenAI API (remote)"
        },
        "mlx-lm": {
            "name": "mlx-lm",
            "type": "llm",
            "streaming": True,
            "languages": ["en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"],
            "devices": ["mps"],
            "platform": ["darwin"],
            "model_size_mb": 7000,
            "description": "MLX LLM for Apple Silicon"
        },

        # TTS Components
        "parler": {
            "name": "parler",
            "type": "tts",
            "streaming": True,
            "languages": ["en"],
            "devices": ["cuda", "cpu"],
            "platform": ["all"],
            "model_size_mb": 2400,
            "description": "Parler TTS with voice cloning"
        },
        "melo": {
            "name": "melo",
            "type": "tts",
            "streaming": False,
            "languages": ["en", "es", "fr", "zh", "ja", "ko"],
            "devices": ["cuda", "cpu"],
            "platform": ["all"],
            "model_size_mb": 800,
            "description": "MeloTTS multilingual"
        },
        "chatTTS": {
            "name": "chatTTS",
            "type": "tts",
            "streaming": True,
            "languages": ["en", "zh"],
            "devices": ["cuda", "cpu"],
            "platform": ["all"],
            "model_size_mb": 1200,
            "description": "ChatTTS conversational synthesis"
        },
        "facebookMMS": {
            "name": "facebookMMS",
            "type": "tts",
            "streaming": False,
            "languages": ["en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"],
            "devices": ["cuda", "cpu"],
            "platform": ["all"],
            "model_size_mb": 1000,
            "description": "Facebook Massively Multilingual Speech"
        },
        "pocket": {
            "name": "pocket",
            "type": "tts",
            "streaming": True,
            "languages": ["en"],
            "devices": ["cuda", "cpu", "mps"],
            "platform": ["all"],
            "model_size_mb": 300,
            "description": "Lightweight Pocket TTS"
        },
        "kokoro": {
            "name": "kokoro",
            "type": "tts",
            "streaming": True,
            "languages": ["en", "ja"],
            "devices": ["cuda", "cpu"],
            "platform": ["all"],
            "model_size_mb": 600,
            "description": "Kokoro emotional TTS"
        }
    }

    @classmethod
    def list_components(cls, component_type: Optional[str] = None) -> List[str]:
        """List component names, optionally filtered by type."""
        if component_type is None:
            return sorted(cls.COMPONENTS.keys())
        return sorted([name for name, info in cls.COMPONENTS.items()
                      if info["type"] == component_type])

    @classmethod
    def get_info(cls, name: str) -> Dict[str, Any]:
        """Get metadata dict for a component."""
        if name not in cls.COMPONENTS:
            raise KeyError(f"Component '{name}' not found in catalog")
        return cls.COMPONENTS[name].copy()

    @classmethod
    def get_by_type(cls, type_name: str) -> List[str]:
        """Get list of components of a specific type."""
        return cls.list_components(component_type=type_name)

    @classmethod
    def supports_device(cls, name: str, device: str) -> bool:
        """Check if component supports a specific device."""
        if name not in cls.COMPONENTS:
            return False
        return device in cls.COMPONENTS[name]["devices"]

    @classmethod
    def supports_language(cls, name: str, language: str) -> bool:
        """Check if component supports a specific language."""
        if name not in cls.COMPONENTS:
            return False
        return language in cls.COMPONENTS[name]["languages"]

    @classmethod
    def get_model_sizes(cls) -> Dict[str, int]:
        """Get dict mapping component name to size in MB."""
        return {name: info["model_size_mb"]
                for name, info in cls.COMPONENTS.items()}


class CompatibilityAnalyzer:
    """Check component compatibility and constraints."""

    @staticmethod
    def check_pipeline(config: PipelineConfig) -> Dict[str, Any]:
        """
        Validate a complete pipeline configuration.

        Returns dict with:
            - valid: bool
            - errors: list of error messages
            - warnings: list of warning messages
        """
        errors = []
        warnings = []

        # Check if backends exist in catalog
        if config.stt_backend not in ComponentCatalog.COMPONENTS:
            errors.append(f"Unknown STT backend: {config.stt_backend}")

        if config.llm_backend not in ComponentCatalog.COMPONENTS:
            errors.append(f"Unknown LLM backend: {config.llm_backend}")

        if config.tts_backend not in ComponentCatalog.COMPONENTS:
            errors.append(f"Unknown TTS backend: {config.tts_backend}")

        # Platform checks
        platform = sys.platform

        # MLX on non-darwin
        if config.uses_mlx and not platform.startswith("darwin"):
            errors.append("MLX backends require macOS (darwin platform)")

        # CUDA on darwin
        if config.device == "cuda" and platform.startswith("darwin"):
            errors.append("CUDA is not available on macOS")

        # Device compatibility for each component
        for component_name in [config.stt_backend, config.llm_backend, config.tts_backend]:
            if component_name in ComponentCatalog.COMPONENTS:
                if not ComponentCatalog.supports_device(component_name, config.device):
                    errors.append(f"{component_name} does not support device '{config.device}'")

        # Language support warnings
        for component_name in [config.stt_backend, config.llm_backend, config.tts_backend]:
            if component_name in ComponentCatalog.COMPONENTS:
                if not ComponentCatalog.supports_language(component_name, config.language):
                    warnings.append(f"{component_name} may not support language '{config.language}'")

        # Suboptimal choices
        if platform.startswith("darwin") and not config.uses_mlx and config.device != "mps":
            warnings.append("Consider using MLX backends or MPS device for better performance on macOS")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings
        }

    @staticmethod
    def check_device_compatibility(component_name: str, device: str) -> Dict[str, Any]:
        """
        Check if a component is compatible with a device.

        Returns dict with:
            - compatible: bool
            - reason: str
        """
        if component_name not in ComponentCatalog.COMPONENTS:
            return {
                "compatible": False,
                "reason": f"Component '{component_name}' not found"
            }

        info = ComponentCatalog.get_info(component_name)
        compatible = device in info["devices"]

        if compatible:
            return {
                "compatible": True,
                "reason": f"{component_name} supports {device}"
            }
        else:
            supported = ", ".join(info["devices"])
            return {
                "compatible": False,
                "reason": f"{component_name} only supports: {supported}"
            }

    @staticmethod
    def find_compatible_configs(device: str, language: Optional[str] = None) -> List[PipelineConfig]:
        """Find all valid pipeline configurations for a device and optional language."""
        configs = []

        stt_components = [name for name in ComponentCatalog.get_by_type("stt")
                         if ComponentCatalog.supports_device(name, device)]
        llm_components = [name for name in ComponentCatalog.get_by_type("llm")
                         if ComponentCatalog.supports_device(name, device)]
        tts_components = [name for name in ComponentCatalog.get_by_type("tts")
                         if ComponentCatalog.supports_device(name, device)]

        # Filter by language if specified
        if language:
            stt_components = [name for name in stt_components
                            if ComponentCatalog.supports_language(name, language)]
            llm_components = [name for name in llm_components
                            if ComponentCatalog.supports_language(name, language)]
            tts_components = [name for name in tts_components
                            if ComponentCatalog.supports_language(name, language)]

        # Generate all combinations
        for stt in stt_components:
            for llm in llm_components:
                for tts in tts_components:
                    try:
                        config = PipelineConfig(
                            stt_backend=stt,
                            llm_backend=llm,
                            tts_backend=tts,
                            device=device,
                            language=language if language else "en"
                        )
                        # Validate it passes checks
                        result = CompatibilityAnalyzer.check_pipeline(config)
                        if result["valid"]:
                            configs.append(config)
                    except ValueError:
                        continue

        return configs

    @staticmethod
    def get_platform_recommendations(platform: str) -> Dict[str, str]:
        """Get recommended components for a platform."""
        if platform.startswith("darwin"):
            return {
                "stt": "whisper-mlx",
                "llm": "mlx-lm",
                "tts": "pocket",
                "device": "mps",
                "reason": "Optimized for Apple Silicon with MLX"
            }
        elif platform.startswith("linux"):
            return {
                "stt": "faster-whisper",
                "llm": "transformers",
                "tts": "parler",
                "device": "cuda",
                "reason": "CUDA acceleration for Linux"
            }
        else:
            return {
                "stt": "moonshine",
                "llm": "open_api",
                "tts": "pocket",
                "device": "cpu",
                "reason": "CPU-friendly lightweight components"
            }


class LatencyModeler:
    """Estimate end-to-end latency for pipelines."""

    # Latency estimates in milliseconds
    VAD_LATENCY = 50

    STT_LATENCIES = {
        "whisper": 500,
        "faster-whisper": 300,
        "whisper-mlx": 250,
        "mlx-audio-whisper": 250,
        "paraformer": 350,
        "parakeet-tdt": 200,
        "moonshine": 180
    }

    # (first_token_ms, per_token_ms)
    LLM_LATENCIES = {
        "transformers": (800, 50),
        "open_api": (200, 30),
        "mlx-lm": (400, 30)
    }

    TTS_LATENCIES = {
        "parler": 600,
        "melo": 300,
        "chatTTS": 400,
        "facebookMMS": 450,
        "pocket": 250,
        "kokoro": 250
    }

    @classmethod
    def estimate_latency(cls, config: PipelineConfig,
                        input_duration_sec: float = 3.0,
                        response_tokens: int = 50) -> Dict[str, float]:
        """
        Estimate latency for a pipeline configuration.

        Returns dict with per-component latencies and total (in ms).
        """
        vad_latency = cls.VAD_LATENCY
        stt_latency = cls.STT_LATENCIES.get(config.stt_backend, 400)

        llm_first, llm_per_token = cls.LLM_LATENCIES.get(config.llm_backend, (500, 40))
        llm_latency = llm_first + (llm_per_token * response_tokens)

        tts_latency = cls.TTS_LATENCIES.get(config.tts_backend, 400)

        total = vad_latency + stt_latency + llm_latency + tts_latency

        return {
            "vad_ms": vad_latency,
            "stt_ms": stt_latency,
            "llm_ms": llm_latency,
            "tts_ms": tts_latency,
            "total_ms": total
        }

    @classmethod
    def estimate_first_byte_latency(cls, config: PipelineConfig) -> float:
        """Estimate time until first audio output byte (in ms)."""
        vad_latency = cls.VAD_LATENCY
        stt_latency = cls.STT_LATENCIES.get(config.stt_backend, 400)
        llm_first, _ = cls.LLM_LATENCIES.get(config.llm_backend, (500, 40))

        # First byte comes after VAD + STT + first LLM token
        return vad_latency + stt_latency + llm_first

    @classmethod
    def get_bottleneck(cls, config: PipelineConfig, response_tokens: int = 50) -> str:
        """Identify the slowest component in the pipeline."""
        latencies = cls.estimate_latency(config, response_tokens=response_tokens)

        # Exclude total_ms from comparison
        component_latencies = {k: v for k, v in latencies.items() if k != "total_ms"}

        bottleneck = max(component_latencies.items(), key=lambda x: x[1])
        return bottleneck[0].replace("_ms", "").upper()

    @classmethod
    def compare_latencies(cls, configs: List[PipelineConfig],
                         response_tokens: int = 50) -> List[Dict[str, Any]]:
        """
        Compare latencies across multiple configurations.

        Returns list of dicts with config info and latencies.
        """
        results = []

        for i, config in enumerate(configs):
            latencies = cls.estimate_latency(config, response_tokens=response_tokens)
            bottleneck = cls.get_bottleneck(config, response_tokens=response_tokens)

            results.append({
                "config_index": i,
                "stt": config.stt_backend,
                "llm": config.llm_backend,
                "tts": config.tts_backend,
                "device": config.device,
                "total_ms": latencies["total_ms"],
                "bottleneck": bottleneck,
                "latencies": latencies
            })

        # Sort by total latency
        results.sort(key=lambda x: x["total_ms"])

        return results


class PipelineComparator:
    """Compare multiple pipeline configurations."""

    def __init__(self):
        self.configs: Dict[str, PipelineConfig] = {}

    def register(self, name: str, config: PipelineConfig) -> None:
        """Store a named configuration."""
        self.configs[name] = config

    def compare_all(self) -> Dict[str, Any]:
        """
        Compare all registered configurations.

        Returns dict with comparison across configs.
        """
        if not self.configs:
            return {"configs": {}, "summary": "No configurations registered"}

        comparison = {}

        for name, config in self.configs.items():
            latencies = LatencyModeler.estimate_latency(config)
            bottleneck = LatencyModeler.get_bottleneck(config)

            # Estimate memory usage
            memory_mb = 0
            for component in [config.stt_backend, config.llm_backend, config.tts_backend]:
                if component in ComponentCatalog.COMPONENTS:
                    memory_mb += ComponentCatalog.COMPONENTS[component]["model_size_mb"]

            comparison[name] = {
                "stt": config.stt_backend,
                "llm": config.llm_backend,
                "tts": config.tts_backend,
                "device": config.device,
                "language": config.language,
                "connection_mode": config.connection_mode,
                "total_latency_ms": latencies["total_ms"],
                "bottleneck": bottleneck,
                "estimated_memory_mb": memory_mb,
                "uses_mlx": config.uses_mlx,
                "is_local": config.is_local
            }

        return {
            "configs": comparison,
            "summary": f"Compared {len(self.configs)} configurations"
        }

    def generate_report(self) -> str:
        """Generate a formatted ASCII text report."""
        if not self.configs:
            return "No configurations to compare"

        comparison = self.compare_all()
        configs = comparison["configs"]

        lines = []
        lines.append("=" * 80)
        lines.append("PIPELINE CONFIGURATION COMPARISON REPORT")
        lines.append("=" * 80)
        lines.append("")

        for name, data in configs.items():
            lines.append(f"Configuration: {name}")
            lines.append("-" * 80)
            lines.append(f"  STT Backend:      {data['stt']}")
            lines.append(f"  LLM Backend:      {data['llm']}")
            lines.append(f"  TTS Backend:      {data['tts']}")
            lines.append(f"  Device:           {data['device']}")
            lines.append(f"  Language:         {data['language']}")
            lines.append(f"  Connection:       {data['connection_mode']}")
            lines.append(f"  Total Latency:    {data['total_latency_ms']} ms")
            lines.append(f"  Bottleneck:       {data['bottleneck']}")
            lines.append(f"  Est. Memory:      {data['estimated_memory_mb']} MB")
            lines.append(f"  Uses MLX:         {'Yes' if data['uses_mlx'] else 'No'}")
            lines.append(f"  Local Mode:       {'Yes' if data['is_local'] else 'No'}")
            lines.append("")

        lines.append("=" * 80)
        lines.append(comparison["summary"])
        lines.append("=" * 80)

        return "\n".join(lines)

    def rank_by(self, metric: str) -> List[tuple]:
        """
        Rank configurations by a metric.

        Args:
            metric: "latency", "memory", or "quality"

        Returns:
            Sorted list of (name, value) tuples
        """
        if not self.configs:
            return []

        comparison = self.compare_all()
        configs = comparison["configs"]

        if metric == "latency":
            ranked = [(name, data["total_latency_ms"])
                     for name, data in configs.items()]
            ranked.sort(key=lambda x: x[1])

        elif metric == "memory":
            ranked = [(name, data["estimated_memory_mb"])
                     for name, data in configs.items()]
            ranked.sort(key=lambda x: x[1])

        elif metric == "quality":
            # Quality heuristic: prefer non-MLX transformers on CUDA, penalize CPU
            quality_scores = {}
            for name, data in configs.items():
                score = 100

                # Prefer faster-whisper and transformers
                if data["stt"] == "faster-whisper":
                    score += 10
                if data["llm"] == "transformers":
                    score += 10

                # Penalize CPU
                if data["device"] == "cpu":
                    score -= 20

                # Prefer CUDA
                if data["device"] == "cuda":
                    score += 15

                # Prefer streaming TTS
                if data["tts"] in ["parler", "chatTTS", "kokoro"]:
                    score += 5

                quality_scores[name] = score

            ranked = list(quality_scores.items())
            ranked.sort(key=lambda x: x[1], reverse=True)

        else:
            raise ValueError(f"Unknown metric: {metric}. Use 'latency', 'memory', or 'quality'")

        return ranked
