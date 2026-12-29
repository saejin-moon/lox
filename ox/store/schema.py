"""DuckDB schema SQL, changelog fact filter, and prompt schema markdown for OX."""

from __future__ import annotations

import re

DEFAULT_DB_PATH = "data/ox.duckdb"

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    cohort_id TEXT,
    generation INTEGER,
    policy_hash TEXT,
    seed INTEGER,
    depth DOUBLE,
    score DOUBLE,
    xp_level INTEGER,
    dungeons_seen INTEGER,
    steps INTEGER,
    turns INTEGER,
    osc_count INTEGER DEFAULT 0,
    terminal_reason TEXT,
    end_state_json TEXT,
    action_hist_json TEXT,
    skill_stats_json TEXT,
    exception_msg TEXT,
    action_bytes BLOB,
    step_offsets BLOB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS archive (
    slot_key TEXT PRIMARY KEY,
    policy_hash TEXT,
    policy_code TEXT,
    skills_json TEXT,
    params_json TEXT,
    vector_json TEXT,
    descriptor_json TEXT,
    total_sloc INTEGER,
    generation INTEGER,
    gens_since_promotion INTEGER DEFAULT 0,
    promotions_since_distill INTEGER DEFAULT 0,
    label TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS generations (
    gen_idx INTEGER PRIMARY KEY,
    mode TEXT,
    parent_slot TEXT,
    parent_hash TEXT,
    hypotheses_json TEXT,
    selected_summary TEXT,
    promoted BOOLEAN,
    promoted_slot TEXT,
    gate_json TEXT,
    vector_json TEXT,
    usage_json TEXT,
    bench_depth DOUBLE,
    bench_p90 DOUBLE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS snapshots (
    snap_id TEXT PRIMARY KEY,
    policy_hash TEXT,
    generation INTEGER,
    seed INTEGER,
    step INTEGER,
    dnum INTEGER,
    dlevel INTEGER,
    depth DOUBLE,
    hp_frac DOUBLE,
    hunger_state INTEGER,
    reason TEXT,
    action_bytes BLOB,
    step_offsets BLOB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS knowledge (
    fact_id TEXT PRIMARY KEY,
    text TEXT,
    evidence_run_id TEXT,
    evidence_step INTEGER,
    verified BOOLEAN,
    created_gen INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS tuning_runs (
    tune_id TEXT PRIMARY KEY,
    generation INTEGER,
    policy_hash TEXT,
    evals INTEGER,
    base_dev_score DOUBLE,
    best_dev_score DOUBLE,
    best_params_json TEXT,
    promoted BOOLEAN,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS epochs (
    epoch_idx INTEGER PRIMARY KEY,
    start_gen INTEGER,
    end_gen INTEGER,
    mode TEXT,
    policy_hash TEXT,
    total_sloc INTEGER,
    bench_depth DOUBLE,
    peak_depth DOUBLE,
    vector_json TEXT,
    action_summary TEXT,
    retro_md TEXT,
    promoted BOOLEAN,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS llm_calls (
    call_id TEXT PRIMARY KEY,
    generation INTEGER,
    role TEXT,
    provider TEXT,
    model TEXT,
    prompt_tokens INTEGER,
    cached_tokens INTEGER,
    completion_tokens INTEGER,
    reasoning_tokens INTEGER,
    cost_usd DOUBLE,
    finish_reason TEXT,
    aborted BOOLEAN DEFAULT FALSE,
    elapsed_secs DOUBLE,
    reasoning_text TEXT,
    content_text TEXT,
    tool_calls_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

_CHANGELOG_FACT_RE = re.compile(
    r"(\b(params?|options?|implemented|patched|refactored|i added|we added|now scales|now returns)\b|"
    r"[A-Za-z_]+Option\b|\.py\b|\.(step|score|can_run)\s*\()",
    re.IGNORECASE,
)


def _is_policy_changelog_note(text: str) -> bool:
    return bool(_CHANGELOG_FACT_RE.search(text))


SCHEMA_MARKDOWN = "\n".join(
    [
        "### OX v3 DuckDB Schema (`query_sql`)",
        "- `runs`: run_id, cohort_id, generation, policy_hash, seed, depth, score, xp_level, dungeons_seen, steps, turns, osc_count, terminal_reason, end_state_json, action_hist_json, skill_stats_json, exception_msg",
        "- `archive`: slot_key, policy_hash, total_sloc, generation, label, descriptor_json",
        "- `epochs`: epoch_idx, start_gen, end_gen, mode, policy_hash, total_sloc, bench_depth, peak_depth, action_summary, retro_md, promoted",
        "- `llm_calls`: call_id, generation, role, provider, model, prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens, cost_usd, finish_reason, aborted, elapsed_secs, reasoning_text, content_text, tool_calls_json",
        "- `snapshots`: snap_id, policy_hash, generation, seed, step, dnum, dlevel, depth, hp_frac, hunger_state, reason",
        "- `knowledge`: fact_id, text, evidence_run_id, evidence_step, verified, created_gen",
        "- `tuning_runs`: tune_id, generation, policy_hash, evals, base_dev_score, best_dev_score, promoted",
        "- `generations`: gen_idx, mode, parent_slot, parent_hash, promoted, promoted_slot, gate_json, vector_json, bench_depth",
    ]
)
