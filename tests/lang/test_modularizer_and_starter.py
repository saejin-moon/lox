"""Domain-scoped tests for single-file Gen-0 starter and 2-level skill package extensibility."""

from __future__ import annotations

from lox.env.actions import Action
from lox.env.harness import NetHackHarness
from lox.lang.compiler import compile_policy_package
from lox.lang.validator import (
    normalize_skill_key,
    validate_cross_module_contracts,
)


def test_single_file_starter_bare_zero_heuristics_and_2level_skill_extensibility():
    from lox.lang.starter import build_clean_option_a_starter

    pol, skills = build_clean_option_a_starter()
    assert skills == {}
    assert "PrioritySelector" not in pol
    assert "Blackboard" not in pol
    assert "GoalRunner" not in pol
    # Zero hardcoded monster/corpse/item lists
    for forbidden in ("floating eye", "cockatrice", "food ration", "newt", "jackal"):
        assert forbidden not in pol.lower()

    validate_cross_module_contracts(pol, skills)
    compiled = compile_policy_package(pol, "", skills=skills)
    runner = compiled.create_runner()
    h = NetHackHarness(max_steps=40)
    try:
        st = h.reset(seed=42)
        runner.observe_only(st)
        for _ in range(15):
            act, fn = runner.next_action(st)
            st, done, _ = h.step(act)
            assert act is not None
            assert fn in ("step", "root")
            if done:
                break
    finally:
        h.close()

    # Verify a policy can still evolve cleanly into 2-level `skills/<domain>/<mod>.py` packages
    skills_ext = {
        "goals/explore": '''"""Custom 2-level exploration skill module."""

from lox.env.actions import Action


def explore_step(state):
    _ = state
    return Action.SEARCH
'''
    }
    pol2 = (
        "import skills.goals.explore as explore\n\n"
        "class Policy:\n"
        "    def step(self, state):\n"
        "        return explore.explore_step(state)\n"
    )
    assert normalize_skill_key("skills.goals.explore") == "goals/explore"
    validate_cross_module_contracts(pol2, skills_ext)

    compiled2 = compile_policy_package(pol2, "", skills=skills_ext)
    runner2 = compiled2.create_runner()
    h2 = NetHackHarness(max_steps=40)
    try:
        st2 = h2.reset(seed=42)
        act2, active_fn = runner2.next_action(st2)
        assert act2 == Action.SEARCH
        assert active_fn == "goals.explore.explore_step"
    finally:
        h2.close()


def test_gamestate_path_step_returns_valid_direction():
    """Verifies GameState.path_step directly on a live NLE floor without starter wrappers."""
    from lox.env.actions import DIR_DELTAS

    h = NetHackHarness(max_steps=20)
    try:
        st = h.reset(seed=42)
        mask = st.passable_mask
        target = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = st.y + dy, st.x + dx
                if 0 <= ny < 21 and 0 <= nx < 79 and mask[ny, nx]:
                    target = (ny, nx)
                    break
            if target is not None:
                break
        assert target is not None
        dy, dx = st.path_step(mask, target, no_diag=st.mem.door_mask)
        act = DIR_DELTAS.get((dy, dx))
        assert isinstance(act, Action)
        assert act != Action.WAIT
    finally:
        h.close()
