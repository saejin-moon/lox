"""
Minimal Zero-Bias Single-File Gen-0 Policy Starter ("Hard Code Nothing").

Imposes zero architecture, zero gameplay heuristics, zero hardcoded lists, and
zero hidden pathing/prompt traps. Policies can remain single-file or evolve into
arbitrary `skills/` modules as complexity warrants.
"""

from __future__ import annotations

POLICY_PY = '''"""Gen-0 bare starter policy (single-file, zero-heuristic).

You are free to evolve this into any architecture (state machine, generator `run(state)`,
or modular `skills/<domain>/<mod>.py` packages).
"""

from lox.env.actions import Action, key


class Policy:
    def observe_only(self, state):
        """Optional state sync hook called during counterfactual warm-up prefixes."""
        _ = state

    def step(self, state):
        if state.waiting_for_space:
            return Action.MORE
        if state.in_menu or state.in_text_prompt or state.in_getobj_prompt or state.in_getdir_prompt:
            return Action.ESC
        if state.in_yn_prompt:
            return key("n")
        return Action.WAIT
'''


def build_clean_option_a_starter() -> tuple[str, dict[str, str]]:
    """Returns `(policy_code, skills_dict)` for a bare, zero-bias Gen-0 single-file start."""
    return POLICY_PY.strip() + "\n", {}
