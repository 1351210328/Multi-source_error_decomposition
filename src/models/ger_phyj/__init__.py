"""Model H (PhyJ-DGP): Physics-Informed Neural Hyper-Prior & Differentiable Joint GP Solver."""
from .basis import build_basis, chart_exp_position_and_jacobian
from .model import PhyJDGP, PhyJPredictor
from .robot_graph import KGHyperPrior, extract_robot_graph, fit_robot_graph_stats
from .solver import JointGPSolver, SolveResult

__all__ = [
    "KGHyperPrior",
    "JointGPSolver",
    "PhyJDGP",
    "PhyJPredictor",
    "SolveResult",
    "build_basis",
    "chart_exp_position_and_jacobian",
    "extract_robot_graph",
    "fit_robot_graph_stats",
]
