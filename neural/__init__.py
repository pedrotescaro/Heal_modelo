"""Experimental neural layer for HEAL+.

The classic OpenCV/rule-based pipeline remains the default clinical analysis.
Neural outputs are optional geometry/proposal signals unless explicitly run in
experimental mode.
"""

CLINICAL_WARNING = (
    "Análise assistiva/experimental para apoio, validação e discussão com "
    "especialista. Não substitui avaliação clínica, diagnóstico médico ou "
    "decisão terapêutica profissional."
)
