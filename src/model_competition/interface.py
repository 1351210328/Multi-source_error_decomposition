"""The same public request and lazy Gaussian result for baselines and neural models."""
from dataclasses import dataclass

from src.models.ger_probability import centers, condition
from src.models.ger_v0.data import VIEWS
from src.models.ger_v0.public import BUDGETS, Request


@dataclass
class Predictor:
    network: object
    stats: dict
    mode: str = "X6a"
    scheme: str = "C"

    def from_centers(self, request, support, query, factor=None):
        n = len(request.support)
        stats = None if self.scheme == "A" else self.stats[n]
        episode = condition(self.network.base, request, support, query, stats, self.mode, self.scheme)
        pair = episode.predict("A"), episode.predict("B")
        if self.network.kind == "F":
            return (*pair, self.network.system_factor(request) if factor is None else factor)
        return pair

    def __call__(self, request):
        if not isinstance(request, Request) or self.network.training:
            raise ValueError("Expected a public request and an eval-mode network")
        return self.from_centers(request, *centers(request, self.network.centers, self.mode))


def predict(model, public, view):
    if view not in VIEWS:
        raise ValueError("Unknown view")
    request = Request.parse(public)
    n = len(request.support)
    if n not in BUDGETS:
        raise ValueError("Unsupported prefix")
    if view == "no_orientation" and any(o.orientation is not None for o in request.observations):
        raise ValueError("Orientation is hidden")
    if view in ("native", "no_load") and any(row.mass is not None or row.com is not None
                                               for row in request.support + request.query):
        raise ValueError("Payload is hidden")
    if view == "no_load" and "payload_rating_kg" in public["robot_nominal"]:
        raise ValueError("Payload rating is hidden")
    if view in ("native", "no_physical"):
        allowed = {"payload_rating_kg"} if view == "no_physical" else set()
        if (set(public["robot_nominal"]) - allowed or
                any(row.flange is not None for row in request.support + request.query)):
            raise ValueError("Physical fields are hidden")
    if isinstance(model, Predictor):
        pair = model(request)
    else:
        pair = model.condition(public)
        pair = pair.predict("A"), pair.predict("B")
    result = pair[int(request.task == "B")]
    response = dict(g_mean=result.g_hat, e_mean=result.e_hat, r_mean=result.field.mean,
                    r_cov_marginal=result.field.marginal, r_cov_joint=result.field.covariance,
                    r_distribution=result.field, y_mean=result.y_hat, task_id=request.task,
                    visibility=view, support_budget=n)
    if len(pair) == 3:
        response["system_factor"] = pair[2]
    return response
