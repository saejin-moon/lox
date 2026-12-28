"""True multi-slot Pareto / MAP-Elites archive for OX.

Niches (zero game heuristics — derived purely from `VectorScore`):
- `trunk`: primary best verified policy (updated ONLY on outer-gate promotion)
- `deepest`: highest `mean_depth` (with `exception_rate == 0`)
- `highest_xp_score`: highest `(mean_xp, mean_score)` (rewards survival + progression, not suicidal diving!)
- `broadest`: highest `mean_dungeons` while keeping `>= 0.75 * trunk.mean_depth`
- `leanest`: lowest `total_sloc` while keeping `>= 0.85 * trunk.mean_depth`
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ox.store import OxStore
from ox.types import PolicyBundle, VectorScore

NICHE_SLOTS: tuple[str, ...] = ("trunk", "deepest", "highest_xp_score", "broadest", "leanest")


@dataclass
class ArchiveEntry:
    slot_key: str
    bundle: PolicyBundle
    vector: VectorScore
    generation: int
    label: str = ""

    @property
    def policy_hash(self) -> str:
        return self.bundle.policy_hash


class ParetoArchive:
    """Persistent multi-niche Pareto archive backed by DuckDB `archive` table."""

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
            zero_vec = VectorScore(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, initial_bundle.total_sloc, 0)
            self.slots["trunk"] = ArchiveEntry(
                slot_key="trunk",
                bundle=initial_bundle,
                vector=zero_vec,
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
                SELECT slot_key, policy_code, skills_json, vector_json,
                       generation, gens_since_promotion, promotions_since_distill, label
                FROM archive
                """
            ).fetchall()
        finally:
            con.close()
        if not rows:
            return False
        for sk, pcode, sk_j, v_j, gen, gsp, psd, lbl in rows:
            skills = json.loads(str(sk_j or "{}"))
            vd = json.loads(str(v_j or "{}"))
            bundle = PolicyBundle(policy_code=str(pcode or ""), skills=skills)
            vec = VectorScore(
                mean_depth=float(vd.get("mean_depth", 0.0)),
                p90_depth=float(vd.get("p90_depth", 0.0)),
                mean_score=float(vd.get("mean_score", 0.0)),
                mean_xp=float(vd.get("mean_xp", 0.0)),
                mean_dungeons=float(vd.get("mean_dungeons", 0.0)),
                stall_rate=float(vd.get("stall_rate", 0.0)),
                exception_rate=float(vd.get("exception_rate", 0.0)),
                total_sloc=int(vd.get("total_sloc", bundle.total_sloc)),
                n_episodes=int(vd.get("n_episodes", 0)),
            )
            self.slots[str(sk)] = ArchiveEntry(
                slot_key=str(sk),
                bundle=bundle,
                vector=vec,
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
                con.execute(
                    f"DELETE FROM archive WHERE slot_key NOT IN ({placeholders})",
                    keep,
                )
            rows = [
                (
                    entry.slot_key,
                    entry.policy_hash,
                    entry.bundle.policy_code,
                    json.dumps(entry.bundle.skills),
                    json.dumps(entry.vector.to_dict()),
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
                    slot_key, policy_hash, policy_code, skills_json, vector_json,
                    total_sloc, generation, gens_since_promotion, promotions_since_distill, label
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )
        finally:
            con.close()

    def update_trunk_vector(self, vec: VectorScore) -> None:
        self.slots["trunk"].vector = vec
        self._persist()

    def promote_trunk(
        self, bundle: PolicyBundle, vec: VectorScore, *, generation: int, mode: str
    ) -> list[str]:
        self.slots["trunk"] = ArchiveEntry(
            slot_key="trunk",
            bundle=bundle,
            vector=vec,
            generation=generation,
            label=f"promoted_{mode}_g{generation}",
        )
        self.gens_since_promotion = 0
        if mode == "DISTILL":
            self.promotions_since_distill = 0
        else:
            self.promotions_since_distill += 1
        # Prune stale non-trunk niches that fell below their quality floor vs new trunk.
        trunk_d = max(1.0, float(vec.mean_depth))
        if (
            "broadest" in self.slots
            and self.slots["broadest"].vector.mean_depth < 0.75 * trunk_d
        ):
            del self.slots["broadest"]
        if (
            "leanest" in self.slots
            and self.slots["leanest"].vector.mean_depth < 0.85 * trunk_d
        ):
            del self.slots["leanest"]
        inserted = self.maybe_insert_niches(bundle, vec, generation=generation, persist=False)
        self._persist()
        return inserted

    def maybe_insert_niches(
        self, bundle: PolicyBundle, vec: VectorScore, *, generation: int, persist: bool = True
    ) -> list[str]:
        """Inserts an exception-free policy into any Pareto niche it strictly improves."""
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

        cur_xp = self.slots.get("highest_xp_score")
        _try(
            "highest_xp_score",
            cur_xp is None
            or (vec.mean_xp, vec.mean_score) > (cur_xp.vector.mean_xp, cur_xp.vector.mean_score),
        )

        if vec.mean_depth >= 0.75 * trunk_d:
            cur_br = self.slots.get("broadest")
            _try(
                "broadest",
                cur_br is None
                or (vec.mean_dungeons, vec.mean_depth)
                > (cur_br.vector.mean_dungeons, cur_br.vector.mean_depth),
            )

        if vec.mean_depth >= 0.85 * trunk_d:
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
        """Selects parent slot cleanly, refusing low-quality stale slots (< 0.75 * trunk)."""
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
        for slot in NICHE_SLOTS:
            e = self.slots.get(slot)
            if e is None:
                continue
            v = e.vector
            lines.append(
                f"- `{slot}` (g{e.generation}, `{e.policy_hash[:8]}`, {v.total_sloc} SLOC): "
                f"depth={v.mean_depth:.2f} p90={v.p90_depth:.1f} xp={v.mean_xp:.2f} "
                f"score={v.mean_score:.0f} dnums={v.mean_dungeons:.2f} stall={v.stall_rate:.1%}"
            )
        return "\n".join(lines)
