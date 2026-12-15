"""Публичный API пакета анализа."""

from .ai_declaration import AIDeclarationAnalyzer
from .contracts import AnalysisContext, AnalysisReport, Analyzer, Evidence
from .length import LengthAnalyzer
from .model_stub import ModelStubAnalyzer
from .registry import AnalyzerRegistry, build_default_registry
from .requirements import RequirementsAnalyzer
from .service import AnalysisService
from .template import TemplateAnalyzer

__all__ = [
    "AIDeclarationAnalyzer",
    "AnalysisContext",
    "AnalysisReport",
    "AnalysisService",
    "Analyzer",
    "AnalyzerRegistry",
    "Evidence",
    "LengthAnalyzer",
    "ModelStubAnalyzer",
    "RequirementsAnalyzer",
    "TemplateAnalyzer",
    "build_default_registry",
]
