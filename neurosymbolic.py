"""Bounded local polynomial verification; never evaluate model-supplied code."""
from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import sympy as sp

SCHEMA = """Return only JSON with keys variables, lhs, differentiate, rhs.
variables: 1-3 distinct names (ASCII letters then letters/digits).
lhs and rhs: lists of at most 20 terms [integer coefficient, [nonnegative powers in variable order]].
Coefficients <= 10000 in absolute value, total degree <= 4.
differentiate: list of 0-2 variable names (differentiate lhs in order).
Claim: differentiated lhs equals rhs for all real variables.
Do not output code or change the research task to evade a counterexample."""
LIMITS = "Only the encoded real polynomial identity; no physical validation or Lean proof."


def validate(p):
    if not isinstance(p, dict) or set(p) != {"variables", "lhs", "differentiate", "rhs"}:
        raise ValueError("Invalid proposal keys")
    v = p["variables"]
    if not isinstance(v, list) or not 1 <= len(v) <= 3 or any(
        not isinstance(x, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,15}", x) for x in v
    ) or len(set(v)) != len(v):
        raise ValueError("Invalid variables")
    d = p["differentiate"]
    if not isinstance(d, list) or len(d) > 2 or any(x not in v for x in d):
        raise ValueError("Invalid derivative list")
    for key in ("lhs", "rhs"):
        terms = p[key]
        if not isinstance(terms, list) or len(terms) > 20:
            raise ValueError("Invalid terms")
        for t in terms:
            if not isinstance(t, list) or len(t) != 2 or type(t[0]) is not int or abs(t[0]) > 10000:
                raise ValueError("Invalid coefficient")
            powers = t[1]
            if not isinstance(powers, list) or len(powers) != len(v) or any(
                type(k) is not int or not 0 <= k <= 4 for k in powers
            ) or sum(powers) > 4:
                raise ValueError("Invalid powers")
    return p


def polynomial(terms, xs):
    return sum((c * sp.prod(x ** k for x, k in zip(xs, powers)) for c, powers in terms), sp.Integer(0))


def z3_check(poly, names):
    try:
        import z3
    except ImportError:
        return {"status": "unavailable"}
    xs = [z3.Real(name) for name in names]
    expr = z3.RealVal(0)
    for powers, c in poly.terms():
        term = z3.RealVal(str(c))
        for x, k in zip(xs, powers):
            for _ in range(k):
                term *= x
        expr += term
    solver = z3.Solver()
    solver.set(timeout=3000)
    solver.add(expr != 0)
    result = solver.check()
    out = {"status": str(result), "version": z3.get_version_string()}
    if result == z3.sat:
        out["model"] = str(solver.model())
    elif result == z3.unknown:
        out["reason"] = solver.reason_unknown()
    return out


def jax_check(p):
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        return {"status": "unavailable"}
    import math
    def evaluate(terms, x):
        out = jnp.zeros((), dtype=x.dtype)
        for c, powers in terms:
            term = jnp.asarray(c, dtype=x.dtype)
            for i, k in enumerate(powers):
                for _ in range(k):
                    term = term * x[i]
            out = out + term
        return out
    def lhs(x):
        return evaluate(p["lhs"], x)
    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        enable_x64 = jax.experimental.enable_x64
    with enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        fn = lhs
        for name in p["differentiate"]:
            i = p["variables"].index(name)
            previous = fn
            fn = lambda x, previous=previous, i=i: jax.jacfwd(previous)(x)[i]
        points = jnp.asarray(list(itertools.product((-2, -1, 0, 1, 2), repeat=len(p["variables"]))), dtype=jnp.float64)
        errors = jax.vmap(lambda x: jnp.abs(fn(x) - evaluate(p["rhs"], x)))(points)
        error = float(jnp.max(errors))
        return {"status": "pass" if math.isfinite(error) and error <= 1e-8 else "fail",
                "max_abs_error": error if math.isfinite(error) else None,
                "points": len(points), "dtype": str(points.dtype), "backend": "cpu",
                "version": jax.__version__, "atol": 1e-8}


def verify(proposal, use_z3=False, use_jax=False):
    p = validate(proposal)
    xs = [sp.Symbol(name, real=True) for name in p["variables"]]
    lhs = polynomial(p["lhs"], xs)
    for name in p["differentiate"]:
        lhs = sp.diff(lhs, xs[p["variables"].index(name)])
    residual = sp.Poly(lhs - polynomial(p["rhs"], xs), *xs)
    out = {"status": "identity" if residual.is_zero else "refuted",
           "residual": str(residual.as_expr()), "sympy": sp.__version__,
           "lean": "LEAN-PENDING", "scope": LIMITS}
    if not residual.is_zero:
        for point in itertools.product((-2, -1, 0, 1, 2), repeat=len(xs)):
            value = residual.eval(dict(zip(xs, point)))
            if value != 0:
                out["counterexample"] = {"point": dict(zip(p["variables"], point)), "residual": str(value)}
                break
    if use_z3:
        out["z3"] = z3_check(residual, p["variables"])
        if out["z3"]["status"] in ("sat", "unsat") and (out["z3"]["status"] == "unsat") != residual.is_zero:
            out["status"] = "inconsistent"
    if use_jax:
        out["jax"] = jax_check(p)
        if residual.is_zero and out["jax"]["status"] == "fail":
            out["status"] = "inconsistent"
    return out


def iterate(propose, task, rounds=3, use_z3=False, use_jax=False):
    """Inject a trusted proposer callback; feedback is data, never executed."""
    if type(rounds) is not int or not 1 <= rounds <= 3:
        raise ValueError("Rounds must be 1-3")
    attempts = []
    for _ in range(rounds):
        raw = propose(SCHEMA, json.dumps({"task": task, "previous": attempts}))
        try:
            if not isinstance(raw, str) or len(raw) > 16000:
                raise ValueError("Invalid response size")
            p = json.loads(raw)
            result = verify(p, use_z3, use_jax)
            attempts.append({"proposal": p, "result": result})
        except (ValueError, TypeError) as exc:
            attempts.append({"result": {"status": "invalid", "reason": str(exc)}})
        if attempts[-1]["result"]["status"] in ("identity", "inconsistent"):
            break
    return {"task": task, "attempts": attempts, "scope": LIMITS,
            "status": attempts[-1]["result"]["status"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--proposal", type=Path)
    source.add_argument("--task")
    parser.add_argument("--allow-openai", action="store_true", help="Explicit consent to send this task and feedback to OpenAI")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--z3", action="store_true")
    parser.add_argument("--jax", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.task is not None:
        if not args.allow_openai:
            parser.error("--task requires explicit --allow-openai; confidential tasks must use authorized scope")
        from runner import OpenAIClient
        client = OpenAIClient(args.model)
        report = iterate(client.generate, args.task, args.rounds, args.z3, args.jax)
        report["model"] = args.model
    else:
        raw = args.proposal.read_text(encoding="utf-8")
        report = iterate(lambda *_: raw, "Offline supplied proposal", 1, args.z3, args.jax)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["status"])
    return 0 if report["status"] == "identity" else 1


if __name__ == "__main__":
    raise SystemExit(main())
