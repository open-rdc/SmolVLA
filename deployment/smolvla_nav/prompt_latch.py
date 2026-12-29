"""止まれの指示を /cross まで保持し，/cross で次の指示に切り替える(NavVLA の navigation.py から移した，2026-12-03)。

NavVLA(feat/yaw-rate-control)の navigation.py にある stop_latched / cross_override まわりの処理を，
ROS を使わないクラスに切り出したもの。中身(条件・順序)は NavVLA と同じにしてある。

- 止まれ: 自律走行中に止まれの指示("stop" の語を含む指示)が一度出たら /cross までその指示を保持する
  (停止ノードは見た目がほぼ同じで，止まりきる前に位置推定が区間を抜けると走り抜けてしまうため)。
  保持するのは指示の文だけで，動くかどうかはモデルが決める(白線で前のロボットに続いて詰める)
- /cross: 保持した止まれの区間の次の指示(横断歩道を渡る指示など)に切り替える。
  位置推定が止まれの区間を抜けたら(トポマップが無いときは止まれ以外が cross_release_sec 続いたら)地図の指示に戻す
- /cross の後，動いている時間で cross_max_sec 経っても渡る指示のままなら地図の指示に戻す(止まれの区間ならもう一度保持する)
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

STOP_RE = re.compile(r"\bstop\b", re.I)  # 止まれの指示("Stop at the white line" など言い回しは自由)
NO_PROMPT = "No language instruction"


def is_stop(prompt: Optional[str]) -> bool:
    return bool(STOP_RE.search(prompt or ""))


class PromptLatch:
    def __init__(
        self,
        node_prompts: Optional[List[str]] = None,
        cross_max_sec: float = 20.0,
        cross_release_sec: float = 3.0,
        log: Callable[[str], None] = lambda s: None,
    ) -> None:
        self.node_prompts = node_prompts  # トポマップのノード順の指示。トポマップを使わないときは None
        self.cross_max_sec = float(cross_max_sec)
        self.cross_release_sec = float(cross_release_sec)
        self.log = log
        self.latest_prompt = NO_PROMPT   # 地図(または /prompt)の今の指示
        self.index: Optional[int] = None  # 今の推定ノード
        self.autonomous = False
        self.stop_latched = False
        self.latched_prompt: Optional[str] = None
        self.latched_end: Optional[int] = None    # 保持した止まれの区間の最後のノード
        self.latched_next: Optional[str] = None   # その区間の次の指示
        self.cross_override = False
        self.cross_prompt: Optional[str] = None
        self.cross_until: Optional[int] = None
        self.crossed_end = -1      # /cross で渡った止まれの区間の最後のノード。推定が戻ってもその区間では保持し直さない
        self.crossed_next: Optional[str] = None  # その区間の次の指示(推定が戻ったときもこちらを出す)
        self.cross_moving_sec = 0.0  # /cross の後に動いていた時間[s](止まって待っている間は数えない)
        self.prev_index: Optional[int] = None
        self.non_stop_since: Optional[float] = None

    def stop_block(self, index: Optional[int]) -> Tuple[Optional[int], Optional[str]]:
        """index のノードから同じ指示が続く区間の最後のノードと，その次の指示。トポマップが無ければ (None, None)"""
        if self.node_prompts is None or index is None:
            return None, None
        p = self.node_prompts
        end = index
        while end + 1 < len(p) and p[end + 1] == p[index]:
            end += 1
        return end, (p[end + 1] if end + 1 < len(p) else None)

    def set_autonomous(self, flag: bool) -> None:
        self.autonomous = bool(flag)
        if not self.autonomous and (self.stop_latched or self.cross_override):
            # 手動に切り替えたら保持・横断をやめる(人が動かすので)
            self.stop_latched = False
            self.cross_override = False
            self.log("Stop latch / cross cleared (manual mode)")

    def forget_previous_index(self) -> None:
        """位置推定をやり直したとき: 前の推定からの飛び越し判定(止まれの区間)をしない"""
        self.index = None
        self.prev_index = None

    def set_prompt(self, prompt: str, index: Optional[int], now: float) -> None:
        """地図(または /prompt)の指示が prompt，推定ノードが index(無ければ None)。now は時刻[s]"""
        self.latest_prompt = prompt
        self.index = index
        if self.cross_override:
            if self.cross_until is not None:
                # 位置推定が保持した止まれの区間を抜けたら地図の指示に戻す
                if index is not None and index > self.cross_until:
                    self.cross_override = False
                    self.log("Cross released: passed the stop section")
            else:
                if is_stop(prompt):
                    self.non_stop_since = None
                elif self.non_stop_since is None:
                    self.non_stop_since = now
                elif now - self.non_stop_since >= self.cross_release_sec:
                    self.cross_override = False
                    self.non_stop_since = None
                    self.log("Cross released")
        prev = self.prev_index
        self.prev_index = index
        passed = index is not None and index <= self.crossed_end
        can_latch = self.autonomous and not self.cross_override and not self.stop_latched
        if is_stop(prompt) and can_latch and not passed:
            self.latch(index, prompt)
        elif can_latch and self.node_prompts is not None and index is not None and prev is not None and index > prev + 1:
            # 推定が止まれの区間を飛び越した(止まれを一度も出さずに先へ進んだ)ときも，その区間の止まれを保持する
            for k in range(max(prev + 1, self.crossed_end + 1), index):
                if is_stop(self.node_prompts[k]):
                    self.log(f"Stop section skipped by localization ({prev}->{index}): latch node {k}")
                    self.latch(k, self.node_prompts[k])
                    break

    def latch(self, index: Optional[int], prompt: str) -> None:
        self.stop_latched = True
        self.latched_prompt = prompt
        self.latched_end, self.latched_next = self.stop_block(index)
        self.log(f"Stop latched: '{prompt}' until /cross (next: '{self.latched_next}')")

    def cross(self) -> None:
        """/cross が届いた"""
        if not self.stop_latched:
            self.log("/cross ignored: no stop instruction is held")
            return
        index = self.index
        if (
            self.latched_end is not None
            and index is not None
            and index > self.latched_end
            and is_stop(self.node_prompts[index])
        ):
            # 保持していた止まれより先の止まれの区間に推定がいる(推定が遅れて保持が古いまま残った)ときは，今いる区間を渡る
            self.log(f"Latched section {self.latched_end} is behind the estimate {index}: use the current stop section")
            self.latch(index, self.node_prompts[index])
        if self.latched_end is not None and self.latched_next is not None and is_stop(self.latched_next):
            # 次も止まれ(白線の次の横断歩道など): 渡る指示にはせず，次の止まれの区間をそのまま保持する(時間でも場所でも戻さない)
            self.crossed_end = self.latched_end
            self.crossed_next = None
            self.log(f"Cross: '{self.latched_prompt}' -> hold next stop '{self.latched_next}'")
            self.latch(self.latched_end + 1, self.latched_next)
            return
        self.cross_override = True
        self.cross_prompt = self.latched_next or NO_PROMPT
        self.cross_until = self.latched_end
        self.cross_moving_sec = 0.0
        if self.latched_end is not None:
            self.crossed_end = self.latched_end
            self.crossed_next = self.cross_prompt
        self.non_stop_since = None
        self.stop_latched = False
        self.log(f"Cross: '{self.latched_prompt}' -> '{self.cross_prompt}'")

    def check_cross_timeout(self, moving: bool, dt: float, now: float) -> None:
        """/cross の後，動いている時間で cross_max_sec 経っても渡る指示のままなら地図の指示に戻す(止まれの区間ならもう一度保持する)"""
        if not self.cross_override:
            return
        if moving:  # 止まって待っている間は数えない
            self.cross_moving_sec += dt
        if self.cross_moving_sec < self.cross_max_sec:
            return
        self.cross_override = False
        self.crossed_end = -1  # 渡り切れていないとみなし，止まれの区間にいれば保持し直す
        self.crossed_next = None
        self.log(f"Cross timed out ({self.cross_max_sec:.0f}s moving): back to the map instruction")
        self.set_prompt(self.latest_prompt, self.index, now)

    def effective_prompt(self) -> str:
        """モデルに渡す指示(止まれの保持・/cross の後の指示を反映)"""
        if self.cross_override:
            return self.cross_prompt
        if self.stop_latched:
            return self.latched_prompt
        if (
            self.crossed_next is not None
            and self.index is not None
            and self.index <= self.crossed_end
            and is_stop(self.latest_prompt)
        ):
            return self.crossed_next  # 渡った区間に推定が少し戻っても止まれは出さない
        return self.latest_prompt
