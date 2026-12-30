"""Faz 6: analiz paketi (duyarlılık, ileride uygunluk)."""
from .sensitivity import build_problem, evaluate_matrix, sobol_analysis

__all__ = ["build_problem", "evaluate_matrix", "sobol_analysis"]
