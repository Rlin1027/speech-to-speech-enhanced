"""
Performance Benchmarking & Resource Planning

Provides memory estimation, throughput analysis, quality comparison, and resource
planning for speech-to-speech pipelines.
"""

from typing import Dict, List, Optional
from .analysis import PipelineConfig

# Extract validation constants from PipelineConfig
VALID_STT_BACKENDS = list(PipelineConfig.VALID_STT_BACKENDS)
VALID_LLM_BACKENDS = list(PipelineConfig.VALID_LLM_BACKENDS)
VALID_TTS_BACKENDS = list(PipelineConfig.VALID_TTS_BACKENDS)


# Model sizes in MB
MODEL_SIZES = {
    "vad": 10,
    "stt": {
        "whisper": 1500,
        "faster-whisper": 800,
        "whisper-mlx": 800,
        "mlx-audio-whisper": 800,
        "paraformer": 300,
        "parakeet-tdt": 600,
        "moonshine": 200,
    },
    "llm": {
        "transformers": 7000,
        "open_api": 0,
        "mlx-lm": 4000,
    },
    "tts": {
        "parler": 2000,
        "melo": 500,
        "chatTTS": 1000,
        "facebookMMS": 1200,
        "pocket": 300,
        "kokoro": 400,
    },
}

# Real-time factors (RTF) - lower = slower
STT_RTF = {
    "whisper": 0.3,
    "faster-whisper": 0.8,
    "whisper-mlx": 0.7,
    "mlx-audio-whisper": 0.7,
    "paraformer": 1.2,
    "parakeet-tdt": 1.5,
    "moonshine": 2.0,
}

# LLM tokens per second
LLM_TOKENS_PER_SEC = {
    "transformers": {"cuda": 30, "cpu": 5, "mps": 25},
    "open_api": {"cuda": 50, "cpu": 50, "mps": 50},
    "mlx-lm": {"cuda": 40, "cpu": 8, "mps": 40},
}

# TTS real-time factors (higher = faster)
TTS_RTF = {
    "parler": 0.5,
    "melo": 2.0,
    "chatTTS": 1.0,
    "facebookMMS": 0.8,
    "pocket": 2.5,
    "kokoro": 3.0,
}

# Quality scores (0-100)
QUALITY_SCORES = {
    "stt": {
        "whisper": 92,
        "faster-whisper": 92,
        "whisper-mlx": 91,
        "mlx-audio-whisper": 91,
        "paraformer": 85,
        "parakeet-tdt": 90,
        "moonshine": 80,
    },
    "llm": {
        "transformers": 90,
        "open_api": 92,
        "mlx-lm": 88,
    },
    "tts": {
        "parler": 88,
        "melo": 75,
        "chatTTS": 80,
        "facebookMMS": 70,
        "pocket": 72,
        "kokoro": 85,
    },
}

# Language-specific quality adjustments
LANGUAGE_QUALITY = {
    "paraformer": {"zh": 95, "en": 85},
    "whisper": {"en": 92, "zh": 90, "es": 91, "fr": 90, "de": 89},
    "facebookMMS": {"en": 70, "zh": 75, "es": 72, "ar": 80},
}


class MemoryEstimator:
    """Estimate GPU/CPU memory requirements for pipeline components"""

    def estimate_component_memory(
        self, component_type: str, backend: str, dtype_bytes: int = 4
    ) -> Dict[str, float]:
        """
        Estimate memory for a single component.

        Args:
            component_type: "vad", "stt", "llm", or "tts"
            backend: Backend name
            dtype_bytes: Bytes per parameter (4 for fp32, 2 for fp16)

        Returns:
            Dict with model_mb, runtime_overhead_mb, total_mb
        """
        if component_type == "vad":
            model_mb = MODEL_SIZES["vad"]
        elif component_type in ["stt", "llm", "tts"]:
            model_mb = MODEL_SIZES[component_type].get(backend, 0)
        else:
            raise ValueError(f"Invalid component_type: {component_type}")

        # Adjust for dtype
        if dtype_bytes != 4:
            model_mb = model_mb * (dtype_bytes / 4)

        # Runtime overhead ~20% for activations/buffers
        runtime_overhead_mb = model_mb * 0.2

        return {
            "model_mb": model_mb,
            "runtime_overhead_mb": runtime_overhead_mb,
            "total_mb": model_mb + runtime_overhead_mb,
        }

    def estimate_pipeline_memory(
        self, config: PipelineConfig, dtype_bytes: int = 4
    ) -> Dict[str, float]:
        """
        Estimate total pipeline memory.

        Args:
            config: PipelineConfig instance
            dtype_bytes: Bytes per parameter

        Returns:
            Dict with per-component breakdown + total_mb, total_gb
        """
        vad = self.estimate_component_memory("vad", "silero", dtype_bytes)
        stt = self.estimate_component_memory("stt", config.stt_backend, dtype_bytes)
        llm = self.estimate_component_memory("llm", config.llm_backend, dtype_bytes)
        tts = self.estimate_component_memory("tts", config.tts_backend, dtype_bytes)

        total_mb = vad["total_mb"] + stt["total_mb"] + llm["total_mb"] + tts["total_mb"]

        return {
            "vad_mb": vad["total_mb"],
            "stt_mb": stt["total_mb"],
            "llm_mb": llm["total_mb"],
            "tts_mb": tts["total_mb"],
            "total_mb": total_mb,
            "total_gb": total_mb / 1024,
        }

    def estimate_peak_memory(
        self, config: PipelineConfig, batch_audio_sec: float = 5.0
    ) -> Dict[str, float]:
        """
        Estimate peak memory including audio buffers.

        Args:
            config: PipelineConfig instance
            batch_audio_sec: Audio batch duration in seconds

        Returns:
            Dict with peak memory estimate
        """
        base = self.estimate_pipeline_memory(config)

        # Audio buffer: 16kHz * 2 bytes * channels * duration
        audio_buffer_mb = (16000 * 2 * 1 * batch_audio_sec) / (1024 * 1024)

        # Add buffer for intermediate tensors (estimate 500MB)
        intermediate_mb = 500

        peak_mb = base["total_mb"] + audio_buffer_mb + intermediate_mb

        return {
            "base_mb": base["total_mb"],
            "audio_buffer_mb": audio_buffer_mb,
            "intermediate_mb": intermediate_mb,
            "peak_mb": peak_mb,
            "peak_gb": peak_mb / 1024,
        }

    def recommend_gpu(self, config: PipelineConfig) -> Dict[str, any]:
        """
        Recommend GPU based on memory requirements.

        Args:
            config: PipelineConfig instance

        Returns:
            Dict with min_vram_gb and recommended GPUs list
        """
        peak = self.estimate_peak_memory(config)
        min_vram_gb = peak["peak_gb"]

        # GPU recommendations
        gpus = []
        if min_vram_gb <= 6:
            gpus = ["RTX 3060 12GB", "RTX 4060 8GB"]
        elif min_vram_gb <= 12:
            gpus = ["RTX 3060 12GB", "RTX 4070 12GB", "RTX 3080 Ti 12GB"]
        elif min_vram_gb <= 24:
            gpus = ["RTX 3090 24GB", "RTX 4090 24GB", "A5000 24GB"]
        elif min_vram_gb <= 40:
            gpus = ["A100 40GB", "A6000 48GB"]
        else:
            gpus = ["A100 80GB", "H100 80GB"]

        return {
            "min_vram_gb": min_vram_gb,
            "recommended_gpus": gpus,
        }

    def fits_in_memory(self, config: PipelineConfig, available_memory_gb: float) -> bool:
        """
        Check if pipeline fits in available memory.

        Args:
            config: PipelineConfig instance
            available_memory_gb: Available memory in GB

        Returns:
            True if pipeline fits
        """
        peak = self.estimate_peak_memory(config)
        return peak["peak_gb"] <= available_memory_gb


class ThroughputEstimator:
    """Estimate processing speed and real-time factor"""

    def estimate_rtf(self, config: PipelineConfig, device: str = "cuda") -> Dict[str, float]:
        """
        Estimate real-time factor for each component.

        Args:
            config: PipelineConfig instance
            device: Device type ("cuda", "cpu", "mps")

        Returns:
            Dict with per-component RTF + pipeline_rtf (bottleneck)
        """
        stt_rtf = STT_RTF.get(config.stt_backend, 1.0)
        tts_rtf = TTS_RTF.get(config.tts_backend, 1.0)

        # Adjust for device (CPU is ~5x slower)
        if device == "cpu":
            stt_rtf = stt_rtf / 5
            tts_rtf = tts_rtf / 5
        elif device == "mps":
            stt_rtf = stt_rtf * 0.8
            tts_rtf = tts_rtf * 0.8

        # LLM is measured in tokens/sec, not RTF
        # Pipeline RTF is limited by slowest component
        pipeline_rtf = min(stt_rtf, tts_rtf)

        return {
            "vad_rtf": 10.0,  # VAD is very fast
            "stt_rtf": stt_rtf,
            "tts_rtf": tts_rtf,
            "pipeline_rtf": pipeline_rtf,
        }

    def estimate_throughput(
        self, config: PipelineConfig, audio_duration_sec: float = 10.0
    ) -> Dict[str, any]:
        """
        Estimate throughput for given audio duration.

        Args:
            config: PipelineConfig instance
            audio_duration_sec: Input audio duration

        Returns:
            Dict with processing_time_sec, real_time_factor, is_realtime
        """
        rtf = self.estimate_rtf(config, config.device)
        pipeline_rtf = rtf["pipeline_rtf"]

        # Processing time = audio duration / RTF
        processing_time_sec = audio_duration_sec / pipeline_rtf

        # LLM adds fixed overhead (~2 seconds for generation)
        llm_overhead_sec = 2.0

        total_time_sec = processing_time_sec + llm_overhead_sec

        # Real-time factor = input duration / processing time
        actual_rtf = audio_duration_sec / total_time_sec

        return {
            "processing_time_sec": total_time_sec,
            "real_time_factor": actual_rtf,
            "is_realtime": actual_rtf >= 1.0,
        }

    def get_bottleneck(self, config: PipelineConfig) -> Dict[str, any]:
        """
        Identify pipeline bottleneck.

        Args:
            config: PipelineConfig instance

        Returns:
            Dict with component, rtf, suggestion
        """
        rtf = self.estimate_rtf(config, config.device)

        # Find slowest component (excluding VAD)
        components = {
            "stt": rtf["stt_rtf"],
            "tts": rtf["tts_rtf"],
        }

        bottleneck = min(components, key=components.get)
        bottleneck_rtf = components[bottleneck]

        suggestions = {
            "stt": f"Consider faster STT backend like moonshine (2.0x) or parakeet-tdt (1.5x)",
            "tts": f"Consider faster TTS backend like kokoro (3.0x) or pocket (2.5x)",
        }

        return {
            "component": bottleneck,
            "rtf": bottleneck_rtf,
            "suggestion": suggestions.get(bottleneck, ""),
        }

    def estimate_tokens_per_second(self, config: PipelineConfig) -> float:
        """
        Estimate LLM tokens per second.

        Args:
            config: PipelineConfig instance

        Returns:
            Tokens per second
        """
        backend_speeds = LLM_TOKENS_PER_SEC.get(config.llm_backend, {"cuda": 30})
        device = config.device if config.device in backend_speeds else "cuda"
        return backend_speeds[device]

    def compare_throughput(self, configs: List[PipelineConfig]) -> List[Dict[str, any]]:
        """
        Compare throughput across multiple configs.

        Args:
            configs: List of PipelineConfig instances

        Returns:
            List of dicts with throughput comparison, sorted by RTF (fastest first)
        """
        results = []
        for config in configs:
            throughput = self.estimate_throughput(config)
            rtf = self.estimate_rtf(config, config.device)
            results.append({
                "config": f"{config.stt_backend}/{config.llm_backend}/{config.tts_backend}",
                "rtf": throughput["real_time_factor"],
                "processing_time_sec": throughput["processing_time_sec"],
                "is_realtime": throughput["is_realtime"],
                "bottleneck": self.get_bottleneck(config)["component"],
            })

        return sorted(results, key=lambda x: x["rtf"], reverse=True)


class QualityAnalyzer:
    """Compare quality characteristics across backends"""

    def get_quality_scores(self, config: PipelineConfig) -> Dict[str, float]:
        """
        Get quality scores for pipeline components.

        Args:
            config: PipelineConfig instance

        Returns:
            Dict with per-component quality scores + overall
        """
        stt_score = QUALITY_SCORES["stt"].get(config.stt_backend, 80)
        llm_score = QUALITY_SCORES["llm"].get(config.llm_backend, 85)
        tts_score = QUALITY_SCORES["tts"].get(config.tts_backend, 75)

        # Weighted average: STT 30%, LLM 40%, TTS 30%
        overall = (stt_score * 0.3) + (llm_score * 0.4) + (tts_score * 0.3)

        return {
            "stt_score": stt_score,
            "llm_score": llm_score,
            "tts_score": tts_score,
            "overall": overall,
        }

    def compare_quality(self, configs: List[PipelineConfig]) -> List[Dict[str, any]]:
        """
        Compare quality across multiple configs.

        Args:
            configs: List of PipelineConfig instances

        Returns:
            List sorted by overall quality (highest first)
        """
        results = []
        for config in configs:
            scores = self.get_quality_scores(config)
            results.append({
                "config": f"{config.stt_backend}/{config.llm_backend}/{config.tts_backend}",
                "overall": scores["overall"],
                "stt": scores["stt_score"],
                "llm": scores["llm_score"],
                "tts": scores["tts_score"],
            })

        return sorted(results, key=lambda x: x["overall"], reverse=True)

    def get_language_quality(self, backend: str, language: str) -> Dict[str, any]:
        """
        Get language-specific quality assessment.

        Args:
            backend: Backend name
            language: Language code (e.g., "en", "zh")

        Returns:
            Dict with quality score and notes
        """
        base_scores = {**QUALITY_SCORES["stt"], **QUALITY_SCORES["tts"]}
        base_score = base_scores.get(backend, 80)

        # Check language-specific adjustments
        lang_scores = LANGUAGE_QUALITY.get(backend, {})
        adjusted_score = lang_scores.get(language, base_score)

        notes = ""
        if backend == "paraformer" and language == "zh":
            notes = "Optimized for Chinese language"
        elif backend == "whisper":
            notes = "Strong multilingual support"
        elif backend == "facebookMMS" and language in ["ar", "hi", "sw"]:
            notes = "Better for low-resource languages"

        return {
            "backend": backend,
            "language": language,
            "quality_score": adjusted_score,
            "notes": notes,
        }

    def recommend_for_quality(
        self, target_score: float, device: str = "cuda"
    ) -> PipelineConfig:
        """
        Recommend config that meets quality target.

        Args:
            target_score: Minimum overall quality score
            device: Device type

        Returns:
            PipelineConfig meeting quality target
        """
        # Try all combinations to find best match
        best_config = None
        best_score = 0

        for stt in VALID_STT_BACKENDS:
            for llm in VALID_LLM_BACKENDS:
                for tts in VALID_TTS_BACKENDS:
                    config = PipelineConfig(
                        stt_backend=stt,
                        llm_backend=llm,
                        tts_backend=tts,
                        device=device,
                    )
                    scores = self.get_quality_scores(config)
                    if scores["overall"] >= target_score and scores["overall"] > best_score:
                        best_config = config
                        best_score = scores["overall"]

        # Fallback to highest quality combo
        if best_config is None:
            best_config = PipelineConfig(
                stt_backend="whisper",
                llm_backend="open_api",
                tts_backend="parler",
                device=device,
            )

        return best_config


class ResourcePlanner:
    """Recommend hardware requirements and plan resource allocation"""

    def __init__(self):
        self.memory_estimator = MemoryEstimator()
        self.throughput_estimator = ThroughputEstimator()
        self.quality_analyzer = QualityAnalyzer()

    def plan_resources(self, config: PipelineConfig) -> Dict[str, any]:
        """
        Plan resource requirements for pipeline.

        Args:
            config: PipelineConfig instance

        Returns:
            Dict with RAM, VRAM, CPU, disk, network requirements
        """
        peak = self.memory_estimator.estimate_peak_memory(config)
        pipeline_mem = self.memory_estimator.estimate_pipeline_memory(config)

        # RAM: 2x peak memory for safety
        min_ram_gb = peak["peak_gb"] * 1.5
        recommended_ram_gb = peak["peak_gb"] * 2

        # VRAM for GPU, else 0
        if config.device == "cuda":
            min_vram_gb = peak["peak_gb"]
            recommended_vram_gb = peak["peak_gb"] * 1.2
        else:
            min_vram_gb = 0
            recommended_vram_gb = 0

        # CPU cores: 4-8 for pipeline threading
        min_cpu_cores = 4
        recommended_cpu_cores = 8

        # Disk space for models
        disk_space_gb = pipeline_mem["total_mb"] / 1024 * 1.5

        # Network required for API backends
        network_required = config.llm_backend == "open_api"

        # Setup time: ~5 min for downloads + 2 min initialization
        estimated_setup_time_min = 7

        return {
            "min_ram_gb": min_ram_gb,
            "recommended_ram_gb": recommended_ram_gb,
            "min_vram_gb": min_vram_gb,
            "recommended_vram_gb": recommended_vram_gb,
            "min_cpu_cores": min_cpu_cores,
            "recommended_cpu_cores": recommended_cpu_cores,
            "disk_space_gb": disk_space_gb,
            "network_required": network_required,
            "estimated_setup_time_min": estimated_setup_time_min,
        }

    def compare_plans(self, configs: List[PipelineConfig]) -> List[Dict[str, any]]:
        """
        Compare resource requirements across configs.

        Args:
            configs: List of PipelineConfig instances

        Returns:
            List of resource comparisons
        """
        results = []
        for config in configs:
            plan = self.plan_resources(config)
            results.append({
                "config": f"{config.stt_backend}/{config.llm_backend}/{config.tts_backend}",
                "ram_gb": plan["recommended_ram_gb"],
                "vram_gb": plan["recommended_vram_gb"],
                "disk_gb": plan["disk_space_gb"],
                "network": plan["network_required"],
            })

        return sorted(results, key=lambda x: x["ram_gb"])

    def find_optimal_config(self, constraints: Dict[str, any]) -> PipelineConfig:
        """
        Find optimal config within constraints.

        Args:
            constraints: Dict with max_memory_gb, max_latency_ms, min_quality_score,
                        device, platform

        Returns:
            Optimal PipelineConfig
        """
        max_memory_gb = constraints.get("max_memory_gb", 16)
        max_latency_ms = constraints.get("max_latency_ms", 5000)
        min_quality_score = constraints.get("min_quality_score", 75)
        device = constraints.get("device", "cuda")

        candidates = []

        for stt in VALID_STT_BACKENDS:
            for llm in VALID_LLM_BACKENDS:
                for tts in VALID_TTS_BACKENDS:
                    config = PipelineConfig(
                        stt_backend=stt,
                        llm_backend=llm,
                        tts_backend=tts,
                        device=device,
                    )

                    # Check memory constraint
                    if not self.memory_estimator.fits_in_memory(config, max_memory_gb):
                        continue

                    # Check quality constraint
                    quality = self.quality_analyzer.get_quality_scores(config)
                    if quality["overall"] < min_quality_score:
                        continue

                    # Check latency constraint
                    throughput = self.throughput_estimator.estimate_throughput(config, 5.0)
                    latency_ms = throughput["processing_time_sec"] * 1000
                    if latency_ms > max_latency_ms:
                        continue

                    candidates.append({
                        "config": config,
                        "quality": quality["overall"],
                        "latency_ms": latency_ms,
                    })

        if not candidates:
            # Return minimal config if no candidates found
            return PipelineConfig(
                stt_backend="moonshine",
                llm_backend="open_api",
                tts_backend="pocket",
                device=device,
            )

        # Select best quality within constraints
        best = max(candidates, key=lambda x: x["quality"])
        return best["config"]

    def estimate_cost(
        self, config: PipelineConfig, hours: float = 1.0, gpu_cost_per_hour: float = 1.0
    ) -> Dict[str, float]:
        """
        Estimate compute cost.

        Args:
            config: PipelineConfig instance
            hours: Operating hours
            gpu_cost_per_hour: GPU cost per hour (e.g., $1 for RTX 3060)

        Returns:
            Dict with cost breakdown
        """
        gpu_cost = 0
        api_cost = 0

        if config.device == "cuda":
            gpu_cost = hours * gpu_cost_per_hour

        # API cost for open_api backend (~$0.01 per 1k tokens)
        if config.llm_backend == "open_api":
            tokens_per_sec = self.throughput_estimator.estimate_tokens_per_second(config)
            total_tokens = tokens_per_sec * hours * 3600
            api_cost = (total_tokens / 1000) * 0.01

        total_cost = gpu_cost + api_cost

        return {
            "gpu_cost": gpu_cost,
            "api_cost": api_cost,
            "total_cost": total_cost,
            "hours": hours,
        }

    def generate_report(self, config: PipelineConfig) -> str:
        """
        Generate formatted resource report.

        Args:
            config: PipelineConfig instance

        Returns:
            Formatted text report
        """
        plan = self.plan_resources(config)
        peak = self.memory_estimator.estimate_peak_memory(config)
        gpu_rec = self.memory_estimator.recommend_gpu(config)
        quality = self.quality_analyzer.get_quality_scores(config)
        throughput = self.throughput_estimator.estimate_throughput(config, 10.0)

        report = f"""
Resource Planning Report
========================

Configuration:
  STT Backend: {config.stt_backend}
  LLM Backend: {config.llm_backend}
  TTS Backend: {config.tts_backend}
  Device: {config.device}
  Language: {config.language}

Memory Requirements:
  Peak Memory: {peak['peak_gb']:.2f} GB
  Minimum RAM: {plan['min_ram_gb']:.2f} GB
  Recommended RAM: {plan['recommended_ram_gb']:.2f} GB
  Minimum VRAM: {plan['min_vram_gb']:.2f} GB
  Recommended VRAM: {plan['recommended_vram_gb']:.2f} GB

Recommended GPUs:
  {', '.join(gpu_rec['recommended_gpus'])}

Compute Requirements:
  Minimum CPU Cores: {plan['min_cpu_cores']}
  Recommended CPU Cores: {plan['recommended_cpu_cores']}
  Disk Space: {plan['disk_space_gb']:.2f} GB
  Network Required: {'Yes' if plan['network_required'] else 'No'}
  Setup Time: ~{plan['estimated_setup_time_min']} minutes

Performance Metrics:
  Real-Time Factor: {throughput['real_time_factor']:.2f}x
  Processing Time (10s audio): {throughput['processing_time_sec']:.2f}s
  Real-Time Capable: {'Yes' if throughput['is_realtime'] else 'No'}

Quality Scores:
  STT Quality: {quality['stt_score']}/100
  LLM Quality: {quality['llm_score']}/100
  TTS Quality: {quality['tts_score']}/100
  Overall Quality: {quality['overall']:.1f}/100
"""
        return report.strip()
