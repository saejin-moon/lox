"""Direct, pure 1-to-1 NLE harness wrapper with EventDelta, clean death cutoff, and snapshot replay."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from ox.actions import Action, encode_action, format_action_bytes
from ox.env.luts import (
    _LOCKED_DOOR_RE,
    _MOVE_DELTA_BY_BYTE,
    BL_DLEVEL,
    BL_DNUM,
    BL_HP,
    BL_TIME,
    BL_X,
    BL_Y,
    OBS_IDX,
    _decode_cstr,
    _extract_death_cause,
    _prompt_type_of,
    nh,
)
from ox.env.memory import MapMemory
from ox.env.obs import Obs
from ox.types import EventDelta


class NetHackEnv:
    """Direct, pure 1-to-1 NLE wrapper with EventDelta, clean death cutoff, and snapshot replay."""

    def __init__(self, *, role: str = "val-hum-law-fem", max_steps: int = 10_000) -> None:
        self.role = role
        self.max_steps = int(max_steps)
        opts = (
            "noautopickup",
            "color",
            "lit_corridor",
            "showexp",
            "time",
            "number_pad:0",
            "hilite_pet",
            "runmode:teleport",
        )
        self.nh = nh.Nethack(
            playername=f"Agent-{self.role}",
            fix_moon_phase=True,
            options=opts,
        )
        self.mem = MapMemory()
        self.done = False
        self.step_count = 0
        self.action_bytes = bytearray()
        self.step_offsets: list[int] = [0]
        self._last_tuple: tuple[Any, ...] | None = None
        self._last_turn = 0
        self._last_hp = 0
        self._last_pos = (0, 0)
        self._last_dlevel = 1
        self._last_dnum = 0
        self._last_inv_n = 0
        self._last_msg = ""
        self._recent_msgs: deque[str] = deque(maxlen=12)

    def close(self) -> None:
        self.nh.close()

    def _split_seed(self, seed: int) -> tuple[int, int]:
        s = int(seed) & 0xFFFFFFFF
        return (s, (s ^ 0x9E3779B9) & 0xFFFFFFFF)

    def reset(self, seed: int) -> Obs:
        s1, s2 = self._split_seed(seed)
        self.nh.set_initial_seeds(s1, s2)
        tup = self.nh.reset()
        self.done = False
        for _ in range(16):
            if bool(tup[OBS_IDX["program_state"]][3]):
                break
            if bool(tup[OBS_IDX["internal"]][3]):
                tup, self.done = self.nh.step(int(Action.MORE))
            else:
                break
        self.mem = MapMemory()
        self.done = False
        self.step_count = 0
        self.action_bytes = bytearray()
        self.step_offsets = [0]
        self._last_tuple = tup
        bl = tup[OBS_IDX["blstats"]]
        self._last_turn = int(bl[BL_TIME])
        self._last_hp = int(bl[BL_HP])
        self._last_pos = (int(bl[BL_Y]), int(bl[BL_X]))
        self._last_dlevel = int(bl[BL_DLEVEL])
        self._last_dnum = int(bl[BL_DNUM])
        self._last_inv_n = int(np.count_nonzero(tup[OBS_IDX["inv_letters"]]))
        self._last_msg = _decode_cstr(tup[OBS_IDX["message"]])
        self._recent_msgs.clear()
        if self._last_msg:
            self._recent_msgs.append(self._last_msg)
        under = self.mem.update(
            level_key=(self._last_dnum, self._last_dlevel),
            y=self._last_pos[0],
            x=self._last_pos[1],
            chars=tup[OBS_IDX["chars"]],
            glyphs=tup[OBS_IDX["glyphs"]],
            turn_advanced=True,
        )
        pt = _prompt_type_of(tup)
        delta = EventDelta(new_msg=self._last_msg, prompt_type=pt, prev_pos_terrain=under)
        return Obs(tup, step_count=0, memory=self.mem, message_override=self._last_msg, delta=delta, prompt_cache=pt)

    def step(self, action: Any, *, auto_more: bool = True) -> tuple[Obs, bool, dict[str, Any]]:
        raw_bytes, act_name = encode_action(action)
        if self.done:
            assert self._last_tuple is not None
            return (
                Obs(self._last_tuple, step_count=self.step_count, memory=self.mem),
                True,
                {
                    "action_name": act_name,
                    "truncated": False,
                    "stalled_zero_turn": False,
                    "death_cause": "",
                },
            )

        msgs: list[str] = []
        tup = self._last_tuple
        prev_turn, prev_hp, prev_pos = self._last_turn, self._last_hp, self._last_pos
        prev_dlevel, prev_dnum, prev_inv_n = self._last_dlevel, self._last_dnum, self._last_inv_n

        for b in raw_bytes:
            if self.done:
                break
            self.action_bytes.append(int(b))
            try:
                tup, self.done = self.nh.step(int(b))
            except RuntimeError as err:
                if "finished NetHack" in str(err):
                    self.done = True
                    break
                raise
            m = _decode_cstr(tup[OBS_IDX["message"]])
            if m and (not msgs or msgs[-1] != m):
                msgs.append(m)
            if m and (not self._recent_msgs or self._recent_msgs[-1] != m):
                self._recent_msgs.append(m)
            # Clean game-over cutoff: stop immediately if hp<=0 and game entered post-death prompt
            bl_mid = tup[OBS_IDX["blstats"]]
            if not self.done and int(bl_mid[BL_HP]) <= 0 and _prompt_type_of(tup) == "gameover":
                self.done = True
                break
            if auto_more and not self.done and bool(tup[OBS_IDX["internal"]][3]):
                self.action_bytes.append(int(Action.MORE))
                try:
                    tup, self.done = self.nh.step(int(Action.MORE))
                except RuntimeError:
                    self.done = True
                    break
                m2 = _decode_cstr(tup[OBS_IDX["message"]])
                if m2 and (not msgs or msgs[-1] != m2):
                    msgs.append(m2)
                if m2 and (not self._recent_msgs or self._recent_msgs[-1] != m2):
                    self._recent_msgs.append(m2)
                bl_m2 = tup[OBS_IDX["blstats"]]
                if not self.done and int(bl_m2[BL_HP]) <= 0 and _prompt_type_of(tup) == "gameover":
                    self.done = True
                    break

        assert tup is not None
        self.step_count += 1
        self.step_offsets.append(len(self.action_bytes))
        self._last_tuple = tup
        bl = tup[OBS_IDX["blstats"]]
        cur_turn = int(bl[BL_TIME])
        cur_hp = int(bl[BL_HP])
        cur_pos = (int(bl[BL_Y]), int(bl[BL_X]))
        cur_dlevel = int(bl[BL_DLEVEL])
        cur_dnum = int(bl[BL_DNUM])
        cur_inv_n = int(np.count_nonzero(tup[OBS_IDX["inv_letters"]]))
        turn_adv = cur_turn > prev_turn

        # Clean cutoff if HP hit <= 0 (no wasting 100 steps on tombstone prompts).
        if not self.done and cur_hp <= 0:
            self.done = True

        self._last_turn = cur_turn
        self._last_hp = cur_hp
        self._last_pos = cur_pos
        self._last_dlevel = cur_dlevel
        self._last_dnum = cur_dnum
        self._last_inv_n = cur_inv_n

        joined_msg = " | ".join(msgs) if msgs else _decode_cstr(tup[OBS_IDX["message"]])
        self._last_msg = joined_msg

        under = self.mem.update(
            level_key=(cur_dnum, cur_dlevel),
            y=cur_pos[0],
            x=cur_pos[1],
            chars=tup[OBS_IDX["chars"]],
            glyphs=tup[OBS_IDX["glyphs"]],
            turn_advanced=turn_adv,
        )

        # Pure engine-message bookkeeping for searched tiles, locked doors, and empty floor tiles.
        if raw_bytes == b"s":
            sc = self.mem.searched_counts
            sc[cur_pos] = sc.get(cur_pos, 0) + 1
        if "nothing here" in joined_msg.lower() or "there is nothing here" in joined_msg.lower():
            self.mem.objects_by_level.get((cur_dnum, cur_dlevel), {}).pop(cur_pos, None)
        elif cur_inv_n > prev_inv_n and raw_bytes[:1] == b",":
            self.mem.objects_by_level.get((cur_dnum, cur_dlevel), {}).pop(cur_pos, None)
        if _LOCKED_DOOR_RE.search(joined_msg):
            move_d = None
            if len(raw_bytes) == 1:
                move_d = _MOVE_DELTA_BY_BYTE.get(raw_bytes[0])
            elif len(raw_bytes) == 2 and raw_bytes[0] in (ord("o"), 4):
                move_d = _MOVE_DELTA_BY_BYTE.get(raw_bytes[1])
            if move_d is not None:
                self.mem.locked_doors.add((prev_pos[0] + move_d[0], prev_pos[1] + move_d[1]))

        stalled = (not self.done) and self.mem.consecutive_stalls >= 100
        truncated = (not self.done) and (not stalled) and self.step_count >= self.max_steps
        if stalled or truncated:
            self.done = True

        death_cause = ""
        if self.done and not truncated and not stalled:
            death_cause = _extract_death_cause(
                [joined_msg, *reversed(self._recent_msgs)], hp=cur_hp
            )

        pt = _prompt_type_of(tup)
        delta = EventDelta(
            turn_delta=cur_turn - prev_turn,
            pos_delta=(cur_pos[0] - prev_pos[0], cur_pos[1] - prev_pos[1]),
            hp_delta=cur_hp - prev_hp,
            dlevel_delta=cur_dlevel - prev_dlevel,
            dnum_delta=cur_dnum - prev_dnum,
            inv_delta=cur_inv_n - prev_inv_n,
            new_msg=joined_msg,
            prompt_type=pt,
            prev_pos_terrain=under,
        )
        obs = Obs(tup, step_count=self.step_count, memory=self.mem, message_override=joined_msg, delta=delta, prompt_cache=pt)
        return obs, self.done, {
            "action_name": act_name,
            "action_bytes_label": format_action_bytes(raw_bytes),
            "turn_advanced": turn_adv,
            "truncated": truncated,
            "stalled_zero_turn": stalled,
            "death_cause": death_cause,
        }

    def replay_to_step(self, *, seed: int, action_bytes: bytes, offsets: list[int], target_step: int) -> Obs:
        obs = self.reset(seed)
        limit_step = min(max(0, int(target_step)), max(0, len(offsets) - 1))
        for s in range(limit_step):
            b0 = offsets[s]
            b1 = offsets[s + 1] if s + 1 < len(offsets) else len(action_bytes)
            if self.done or b0 >= b1:
                continue
            obs, _, _ = self.step(action_bytes[b0:b1], auto_more=False)
        return obs
