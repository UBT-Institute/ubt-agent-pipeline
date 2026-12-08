# Shared neurosymbolic engine (v0.1)

This is a local, reusable research component, not a general theorem prover.
The first executable scope is real polynomials of total degree at most four,
up to three variables, and derivatives up to second order. The LLM supplies
structured proposals; the engine computes the exact residual, produces
counterexamples, and returns feedback to the proposer for up to three rounds.
No model-generated Python, shell commands, or Lean source is executed.

## Offline use from any authorized repository

Clone this private repository at an explicitly reviewed commit on the same
trusted machine as the research repository. Do not copy private research
inputs into this repository or into public CI.

    python -m pip install -r /path/to/ubt-agent-pipeline/requirements-symbolic.txt
    python /path/to/ubt-agent-pipeline/neurosymbolic.py --proposal /path/to/local/proposal.json --output /path/to/local/report.json

The example input is examples/polynomial_derivative.json. Add the optional
requirements-symbolic-smt.txt and/or requirements-symbolic-jax.txt and flags
--z3 and --jax for additional checks. Install in an isolated environment and
record resolved dependency versions. The report distinguishes absent tools,
exact residuals, numerical checks, and LEAN-PENDING. Z3 checks the residual
constructed by SymPy; it is not an independent derivation. JAX differentiates
the original polynomial program independently, but finite numerical samples
do not establish a general theorem. A passing result says nothing about
whether the encoded problem is the intended research claim.

To use a local agent, import iterate(propose, task, rounds=3, ...) and supply
a trusted callable returning JSON. Alternatively, with explicit per-task
authorization for OpenAI only, install the existing runner requirements and
run:

    python neurosymbolic.py --task "Differentiate x squared times y with respect to x" --allow-openai --output runs/example.json

No repository discovery or external provider calls occur in offline mode.
The optional API mode transmits only the supplied task and bounded feedback;
do not use it for confidential data without explicit authorization. Never
treat the presence of a credential as consent.

## Research adapters to build next

- Temporal Dynamics: local time-reversal null tests, finite density-matrix
  evolution, channel identities and MSTE entropy calculations with explicit
  priors, accessible observables and coarse graining. The polynomial engine
  is only an initial component; entropy and complex matrix operations are
  not implemented.
- UBT: composite action variations, Hessians, gauge constraints and exact
  noncommutative algebra; retain existing Lean and canonical governance.
- RH: exact finite algebra and certified bounds; no finite numerical result
  establishes RH.
- Theta Lab / Theta Bot: differentiable transforms and offline sensitivity
  checks; no trading or deployment.

All reports remain research evidence. Formalization, physical interpretation,
and promotion require separate review.
