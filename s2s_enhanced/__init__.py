"""
S2S Enhanced - Pipeline Analysis, Configuration Management & Performance Benchmarking
for Speech-to-Speech

Enhanced version of HuggingFace's Speech-to-Speech pipeline
Original: https://github.com/huggingface/speech-to-speech

Modules:
    - analysis: Pipeline architecture analysis, component catalog, latency modeling
    - configs: Pipeline presets, builder pattern, device optimization
    - benchmark: Memory estimation, throughput prediction, resource planning
"""

__version__ = "1.0.0"

from .analysis import (
    PipelineConfig,
    ComponentCatalog,
    CompatibilityAnalyzer,
    LatencyModeler,
    PipelineComparator,
)
from .configs import (
    PipelinePresets,
    PipelineBuilder,
    DeviceOptimizer,
    ArgumentMapper,
)
from .benchmark import (
    MemoryEstimator,
    ThroughputEstimator,
    QualityAnalyzer,
    ResourcePlanner,
)
