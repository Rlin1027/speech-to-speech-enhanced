# Speech-to-Speech Enhanced

Enhanced version of [HuggingFace's Speech-to-Speech](https://github.com/huggingface/speech-to-speech) with pipeline analysis, configuration management, and performance benchmarking toolkit.

The original project implements a modular speech-to-speech pipeline: Audio Input → VAD → STT → LLM → TTS → Audio Output, supporting 7 STT backends, 3 LLM backends, 6 TTS backends, and 3 connection modes.

## Enhancement Modules

### 1. Pipeline Analysis (`s2s_enhanced.analysis`)

Architecture analysis engine for understanding pipeline configurations and component interactions.

- **PipelineConfig**: Validated pipeline configuration dataclass with device/platform constraints
- **ComponentCatalog**: Registry of all 16 pipeline components with metadata (type, framework, parameters, platforms)
- **CompatibilityAnalyzer**: Device/platform compatibility checking — validates component combinations, detects conflicts (e.g., CUDA on macOS, MLX on non-Apple)
- **LatencyModeler**: Per-component latency estimation with device-specific multipliers and pipeline-level aggregation
- **PipelineComparator**: Multi-configuration comparison with ASCII table reports and ranking

```python
from s2s_enhanced import ComponentCatalog, CompatibilityAnalyzer, LatencyModeler

catalog = ComponentCatalog()
print(catalog.list_components("stt"))  # ['whisper', 'faster-whisper', 'whisper-mlx', ...]

analyzer = CompatibilityAnalyzer()
issues = analyzer.check_compatibility("whisper-mlx", "cuda")
# Returns: [Issue: MLX requires Apple Silicon with MPS]

modeler = LatencyModeler()
estimate = modeler.estimate_latency("whisper", device="cuda", audio_duration=5.0)
print(f"Estimated: {estimate.total_ms:.0f}ms")
```

### 2. Configuration Management (`s2s_enhanced.configs`)

Builder pattern and preset system for pipeline configuration.

- **PipelinePresets**: 7 ready-to-use presets — `low_latency`, `high_quality`, `mac_optimized`, `cpu_only`, `multilingual`, `lightweight`, `streaming`
- **PipelineBuilder**: Fluent builder with validation, chaining `.stt()`, `.llm()`, `.tts()`, `.device()`, `.language()`
- **DeviceOptimizer**: Platform-aware device recommendations with fallback chains (CUDA → MPS → CPU)
- **ArgumentMapper**: Bidirectional CLI argument mapping — config ↔ CLI args ↔ JSON, with diff support

```python
from s2s_enhanced import PipelinePresets, PipelineBuilder, DeviceOptimizer

# Use a preset
config = PipelinePresets.get_preset("mac_optimized")
print(config)  # stt=whisper-mlx, llm=mlx-lm, tts=kokoro, device=mps

# Build custom config
config = (PipelineBuilder()
    .stt("faster-whisper")
    .llm("transformers")
    .tts("parler")
    .device("cuda")
    .language("en")
    .build())

# Get device recommendations
optimizer = DeviceOptimizer()
rec = optimizer.recommend()  # Auto-detects platform
print(f"Best device: {rec.device}, Compatible STT: {rec.stt_options}")
```

### 3. Performance Benchmarking (`s2s_enhanced.benchmark`)

Resource estimation and capacity planning for deployment.

- **MemoryEstimator**: GPU/CPU memory estimation per component with peak usage calculation and GPU tier recommendations
- **ThroughputEstimator**: Real-time factor computation, bottleneck detection, and throughput optimization suggestions
- **QualityAnalyzer**: Quality scoring (0-100) for pipeline configurations with language-specific adjustments
- **ResourcePlanner**: Full deployment planning — RAM/VRAM/CPU/disk requirements, optimal config finder, cloud cost estimation

```python
from s2s_enhanced import MemoryEstimator, ResourcePlanner

estimator = MemoryEstimator()
mem = estimator.estimate_pipeline_memory("whisper", "transformers", "parler", device="cuda")
print(f"Total VRAM: {mem['total_gpu_mb']:.0f} MB, Recommended GPU: {mem['gpu_recommendation']}")

planner = ResourcePlanner()
plan = planner.plan_resources("whisper", "transformers", "parler", device="cuda")
print(f"Min RAM: {plan['requirements']['min_ram_gb']:.1f} GB")
print(f"Est. cost: ${plan['cost_estimate']['gpu_per_hour']}/hr")
```

## Installation

```bash
git clone https://github.com/Rlin1027/speech-to-speech-enhanced.git
cd speech-to-speech-enhanced
pip install -r requirements.txt  # Original dependencies
```

The enhanced modules (`s2s_enhanced/`) have zero additional dependencies — pure Python only.

## Testing

```bash
python3 -m pytest tests/ -v
```

170 tests covering all three modules (58 + 58 + 54).

## Project Structure

```
speech-to-speech-enhanced/
├── s2s_enhanced/           # Enhancement package (zero deps)
│   ├── __init__.py         # Public API exports
│   ├── analysis.py         # Pipeline architecture analysis
│   ├── configs.py          # Configuration management & presets
│   └── benchmark.py        # Performance benchmarking & planning
├── tests/
│   ├── test_analysis.py    # 58 tests
│   ├── test_configs.py     # 58 tests
│   └── test_benchmark.py   # 54 tests
├── s2s_pipeline.py         # Original pipeline (untouched)
├── baseHandler.py          # Original base handler (untouched)
├── connections/            # Original connection handlers
├── STT/                    # Original STT backends (7)
├── LLM/                    # Original LLM backends (3)
├── TTS/                    # Original TTS backends (6)
└── VAD/                    # Original VAD handler
```

## License

Apache 2.0 (same as original)

## Credits

- Original: [HuggingFace Speech-to-Speech](https://github.com/huggingface/speech-to-speech) (4.5k stars)
- Enhanced by: [Rlin1027](https://github.com/Rlin1027)
