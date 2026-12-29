"""Behavioral MAP-Elites archive for OX v2.

Niches (zero game heuristics — keyed on behavioral descriptors + quality floors):
- `trunk`: primary best unseen-seed verified policy (updated ONLY by outer gate)
- `deepest`: highest `(mean_depth, p90_depth)`
- `explorer`: highest `(branch_coverage, mean_depth, p90_depth, action_entropy)` while `>= 0.85 * trunk`
- `fighter`: highest `(mean_xp, mean_score)` while `>= 0.75 * trunk`
- `leanest`: lowest `total_sloc` while `>= 0.85 * trunk`
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ox.store import OxStore
from ox.types import BehavioralDescriptor, PolicyBundle, VectorScore

NICHE_SLOTS: tuple[str, ...] = ("trunk", "best_bench", "deepest", "explorer", "fighter", "leanest")


@dataclass
class ArchiveEntry:
    slot_key: str
    bundle: PolicyBundle
    vector: VectorScore
    descriptor: BehavioralDescriptor
    generation: int
    label: str = ""

    @property
    def policy_hash(self) -> str:
        return self.bundle.policy_hash


class ParetoArchive:
    """Persistent behavioral MAP-Elites archive backed by DuckDB `archive` table."""

    def __init__(
        self,
        store: OxStore,
        initial_bundle: PolicyBundle,
        *,
        load_existing: bool = True,
    ) -> None:
        self.store = store
        self.slots: dict[str, ArchiveEntry] = {}
        self.gens_since_promotion: int = 0
        self.promotions_since_distill: int = 0

        if not (load_existing and self._load()):
            zero_vec = VectorScore(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, initial_bundle.total_sloc, 0)
            zero_desc = BehavioralDescriptor(0.0, 0.0, 0.0, 0.0, initial_bundle.total_sloc)
            self.slots["trunk"] = ArchiveEntry(
                slot_key="trunk",
                bundle=initial_bundle,
                vector=zero_vec,
                descriptor=zero_desc,
                generation=0,
                label="init_trunk",
            )
            self._persist()

    @property
    def trunk(self) -> ArchiveEntry:
        return self.slots["trunk"]

    def _load(self) -> bool:
        con = self.store.connect(read_only=True)
        try:
            rows = con.execute(
                """
                SELECT slot_key, policy_code, skills_json, params_json, vector_json,
                       descriptor_json, generation, gens_since_promotion, promotions_since_distill, label
                FROM archive
                """
            ).fetchall()
        finally:
            con.close()
        if not rows:
            return False
        for sk, pcode, sk_j, pr_j, v_j, d_j, gen, gsp, psd, lbl in rows:
            skills = json.loads(str(sk_j or "{}"))
            params = json.loads(str(pr_j or "{}"))
            vd = json.loads(str(v_j or "{}"))
            dd = json.loads(str(d_j or "{}"))
            bundle = PolicyBundle(policy_code=str(pcode or ""), skills=skills, params=params)
            vec = VectorScore(
                mean_depth=float(vd.get("mean_depth", 0.0)),
                p90_depth=float(vd.get("p90_depth", 0.0)),
                mean_score=float(vd.get("mean_score", 0.0)),
                mean_xp=float(vd.get("mean_xp", 0.0)),
                mean_dungeons=float(vd.get("mean_dungeons", 0.0)),
                stall_rate=float(vd.get("stall_rate", 0.0)),
                osc_rate=float(vd.get("osc_rate", 0.0)),
                exception_rate=float(vd.get("exception_rate", 0.0)),
                total_sloc=int(vd.get("total_sloc", bundle.total_sloc)),
                n_episodes=int(vd.get("n_episodes", 0)),
            )
            desc = BehavioralDescriptor(
                branch_coverage=float(dd.get("branch_coverage", vec.mean_dungeons)),
                action_entropy=float(dd.get("action_entropy", 0.0)),
                xp_per_depth=float(dd.get("xp_per_depth", 0.0)),
                osc_rate=float(dd.get("osc_rate", vec.osc_rate)),
                sloc=int(dd.get("sloc", bundle.total_sloc)),
            )
            self.slots[str(sk)] = ArchiveEntry(
                slot_key=str(sk),
                bundle=bundle,
                vector=vec,
                descriptor=desc,
                generation=int(gen),
                label=str(lbl or ""),
            )
            if str(sk) == "trunk":
                self.gens_since_promotion = int(gsp)
                self.promotions_since_distill = int(psd)
        return "trunk" in self.slots

    def _persist(self) -> None:
        con = self.store.connect(read_only=False)
        try:
            keep = list(self.slots.keys())
            if keep:
                placeholders = ",".join("?" for _ in keep)
                con.execute(f"DELETE FROM archive WHERE slot_key NOT IN ({placeholders})", keep)
            rows = [
                (
                    entry.slot_key,
                    entry.policy_hash,
                    entry.bundle.policy_code,
                    json.dumps(entry.bundle.skills),
                    json.dumps(entry.bundle.params, sort_keys=True),
                    json.dumps(entry.vector.to_dict()),
                    json.dumps(entry.descriptor.to_dict()),
                    entry.bundle.total_sloc,
                    entry.generation,
                    self.gens_since_promotion,
                    self.promotions_since_distill,
                    entry.label,
                )
                for entry in self.slots.values()
            ]
            con.executemany(
                """
                INSERT OR REPLACE INTO archive (
                    slot_key, policy_hash, policy_code, skills_json, params_json,
                    vector_json, descriptor_json, total_sloc, generation,
                    gens_since_promotion, promotions_since_distill, label
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )
        finally:
            con.close()

    def update_trunk_vector(self, vec: VectorScore, descriptor: BehavioralDescriptor) -> None:
        self.slots["trunk"].vector = vec
        self.slots["trunk"].descriptor = descriptor
        self._persist()

    def update_best_bench(
        self,
        bundle: PolicyBundle,
        vec: VectorScore,
        descriptor: BehavioralDescriptor,
        *,
        bench_depth: float,
        generation: int,
    ) -> bool:
        """Silently preserves the highest frozen-benchmark policy (read-only safety net)."""
        cur = self.slots.get("best_bench")
        cur_bd = cur.vector.mean_depth if cur is not None else -1.0
        if cur is None or float(bench_depth) > cur_bd + 1e-9:
            self.slots["best_bench"] = ArchiveEntry(
                slot_key="best_bench",
                bundle=bundle,
                vector=VectorScore(
                    mean_depth=float(bench_depth),
                    p90_depth=vec.p90_depth,
                    mean_score=vec.mean_score,
                    mean_xp=vec.mean_xp,
                    mean_dungeons=vec.mean_dungeons,
                    stall_rate=vec.stall_rate,
                    osc_rate=vec.osc_rate,
                    exception_rate=vec.exception_rate,
                    total_sloc=bundle.total_sloc,
                    n_episodes=vec.n_episodes,
                ),
                descriptor=descriptor,
                generation=generation,
                label=f"best_bench_g{generation}",
            )
            self._persist()
            return True
        return False

    def promote_trunk(
        self,
        bundle: PolicyBundle,
        vec: VectorScore,
        descriptor: BehavioralDescriptor,
        *,
        generation: int,
        mode: str,
    ) -> list[str]:
        self.slots["trunk"] = ArchiveEntry(
            slot_key="trunk",
            bundle=bundle,
            vector=vec,
            descriptor=descriptor,
            generation=generation,
            label=f"promoted_{mode}_g{generation}",
        )
        self.gens_since_promotion = 0
        if mode == "DISTILL":
            self.promotions_since_distill = 0
        else:
            self.promotions_since_distill += 1
        trunk_d = max(1.0, float(vec.mean_depth))
        if "explorer" in self.slots and self.slots["explorer"].vector.mean_depth < 0.85 * trunk_d:
            del self.slots["explorer"]
        if "fighter" in self.slots and self.slots["fighter"].vector.mean_depth < 0.75 * trunk_d:
            del self.slots["fighter"]
        if "leanest" in self.slots and self.slots["leanest"].vector.mean_depth < 0.85 * trunk_d:
            del self.slots["leanest"]
        inserted = self.maybe_insert_niches(bundle, vec, descriptor, generation=generation, persist=False)
        self._persist()
        return inserted

    def maybe_insert_niches(
        self,
        bundle: PolicyBundle,
        vec: VectorScore,
        descriptor: BehavioralDescriptor,
        *,
        generation: int,
        persist: bool = True,
    ) -> list[str]:
        if vec.exception_rate > 0.0:
            return []
        trunk_d = max(1.0, float(self.trunk.vector.mean_depth))
        inserted: list[str] = []

        def _try(slot: str, better: bool) -> None:
            if better:
                self.slots[slot] = ArchiveEntry(
                    slot_key=slot,
                    bundle=bundle,
                    vector=vec,
                    descriptor=descriptor,
                    generation=generation,
                    label=f"niche_{slot}_g{generation}",
                )
                inserted.append(slot)

        cur_deep = self.slots.get("deepest")
        _try(
            "deepest",
            cur_deep is None
            or (vec.mean_depth, vec.p90_depth, -vec.total_sloc)
            > (cur_deep.vector.mean_depth, cur_deep.vector.p90_depth, -cur_deep.vector.total_sloc),
        )

        if vec.mean_depth >= 0.85 * trunk_d:
            cur_exp = self.slots.get("explorer")
            _try(
                "explorer",
                cur_exp is None
                or (descriptor.branch_coverage, vec.mean_depth, vec.p90_depth, descriptor.action_entropy)
                > (
                    cur_exp.descriptor.branch_coverage,
                    cur_exp.vector.mean_depth,
                    cur_exp.vector.p90_depth,
                    cur_exp.descriptor.action_entropy,
                ),
            )
        if vec.mean_depth >= 0.75 * trunk_d:
            cur_fgt = self.slots.get("fighter")
            _try(
                "fighter",
                cur_fgt is None
                or (vec.mean_xp, vec.mean_score) > (cur_fgt.vector.mean_xp, cur_fgt.vector.mean_score),
            )

        if vec.mean_depth >= 0.85 * trunk_d and vec.stall_rate <= 0.05:
            cur_ln = self.slots.get("leanest")
            _try(
                "leanest",
                cur_ln is None
                or vec.total_sloc < cur_ln.vector.total_sloc
                or (
                    vec.total_sloc == cur_ln.vector.total_sloc
                    and vec.mean_depth > cur_ln.vector.mean_depth
                ),
            )

        if inserted and persist:
            self._persist()
        return inserted

    def record_no_promotion(self, *, mode: str = "PATCH") -> None:
        self.gens_since_promotion += 1
        if mode == "DISTILL":
            self.promotions_since_distill = 0
        self._persist()

    def choose_parent(self, slot_name: str | None = None) -> ArchiveEntry:
        if slot_name and slot_name in self.slots:
            cand = self.slots[slot_name]
            if (
                cand.slot_key == "trunk"
                or cand.vector.mean_depth >= 0.75 * max(1.0, self.trunk.vector.mean_depth)
            ):
                return cand
        return self.trunk

    def format_summary(self) -> str:
        lines = [
            f"Stalled gens: {self.gens_since_promotion} | Promotions since distill: {self.promotions_since_distill}"
        ]
        seen_hashes: dict[str, str] = {}
        for slot in NICHE_SLOTS:
            e = self.slots.get(slot)
            if e is None:
                continue
            v = e.vector
            d = e.descriptor
            dup = f" (same as `{seen_hashes[e.policy_hash]}`)" if e.policy_hash in seen_hashes else ""
            seen_hashes.setdefault(e.policy_hash, slot)
            lines.append(
                f"- `{slot}` (g{e.generation}, `{e.policy_hash[:8]}`, {v.total_sloc} SLOC, params={len(e.bundle.params)}){dup}: "
                f"d={v.mean_depth:.2f} p90={v.p90_depth:.1f} xp={v.mean_xp:.2f} sc={v.mean_score:.0f} "
                f"br={d.branch_coverage:.2f} ent={d.action_entropy:.2f} osc={d.osc_rate:.3f} stall={v.stall_rate:.1%}"
            )
        return "\n".join(lines)
