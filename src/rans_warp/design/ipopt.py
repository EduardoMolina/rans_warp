"""IPOPT as optimizer of a design problem (optional package ``cyipopt``, e.g. ``conda install -c conda-forge cyipopt``)."""

from __future__ import annotations

import numpy as np

from rans_warp.design.sqp import EvaluationError, SQPIteration, SQPResult, SQPSettings

__all__ = ["minimize_ipopt"]


def minimize_ipopt(values, gradients, s0: np.ndarray, bounds: np.ndarray, constraint_bounds: np.ndarray,
                   settings: SQPSettings | None = None, callback=None, options: dict | None = None) -> SQPResult:
    """Interior-point optimizer with the interface of :func:`rans_warp.design.sqp.minimize_sqp`.

    Parameters
    ----------
    values, gradients : callable
        As for :func:`~rans_warp.design.sqp.minimize_sqp`. A failed evaluation shortens the step.
    s0 : numpy.ndarray
        First point.
    bounds, constraint_bounds : numpy.ndarray
        Limits ``(n, 2)`` and ``(m, 2)``.
    settings : SQPSettings, optional
        ``max_iterations``, ``optimality_tol`` and ``constraint_tol`` are used; there is no trust region.
    callback : callable, optional
        Called with an :class:`~rans_warp.design.sqp.SQPIteration` for every evaluated point; ``accepted`` means that its
        gradients were computed.
    options : dict, optional
        More IPOPT options.

    Returns
    -------
    SQPResult
        The last iterate.

    Raises
    ------
    ImportError
        If ``cyipopt`` is not installed.
    """
    import cyipopt  # noqa: PLC0415

    st = settings or SQPSettings()
    bounds, limits = np.asarray(bounds, float).reshape(-1, 2), np.asarray(constraint_bounds, float).reshape(-1, 2)
    history: list[SQPIteration] = []
    cache = {}

    def value(s):
        key = s.tobytes()
        if cache.get("key") != key:
            try:
                f, c = values(s.copy())
            except EvaluationError as exc:
                history.append(SQPIteration(len(history), s.copy(), np.nan, np.nan, np.nan, np.nan, False, str(exc)))
                if callback is not None:
                    callback(history[-1])
                raise cyipopt.CyIpoptEvaluationError(str(exc)) from exc
            c = np.asarray(c, dtype=float).reshape(-1)
            cache.clear()
            cache.update(key=key, s=s.copy(), f=f, c=c, new=True)
        return cache

    def gradient(s):
        v = value(s)
        if "g" not in v:
            v["g"], v["A"] = gradients(s.copy())
            viol = np.maximum(np.maximum(limits[:, 0] - v["c"], v["c"] - limits[:, 1]), 0.0).max(initial=0.0)
            history.append(SQPIteration(len(history), v["s"], v["f"], float(viol), np.nan, np.nan, True))
            if callback is not None:
                callback(history[-1])
        return v

    class _Problem:
        objective = staticmethod(lambda s: value(s)["f"])
        constraints = staticmethod(lambda s: value(s)["c"])
        gradient = staticmethod(lambda s: gradient(s)["g"])
        jacobian = staticmethod(lambda s: gradient(s)["A"].ravel())

    inf = 1e20
    problem = cyipopt.Problem(
        n=len(bounds), m=len(limits), problem_obj=_Problem(), lb=np.clip(bounds[:, 0], -inf, inf),
        ub=np.clip(bounds[:, 1], -inf, inf), cl=np.clip(limits[:, 0], -inf, inf), cu=np.clip(limits[:, 1], -inf, inf))
    for k, v in {"hessian_approximation": "limited-memory", "max_iter": st.max_iterations, "tol": st.optimality_tol,
                 "constr_viol_tol": st.constraint_tol, "print_level": 0, "sb": "yes", **(options or {})}.items():
        problem.add_option(k, v)
    s, info = problem.solve(np.asarray(s0, dtype=float))
    message = info["status_msg"]
    return SQPResult(s, float(info["obj_val"]), np.asarray(info["g"]), -np.asarray(info["mult_g"]), info["status"] in (0, 1),
                     message.decode() if isinstance(message, bytes) else str(message), history)
