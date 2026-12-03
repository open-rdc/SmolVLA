"""prompt_latch.py(止まれの指示を /cross まで保持する)の試験(2026-12-03)。deployment で `python -m pytest test_ctrl`。"""
from smolvla_nav.prompt_latch import NO_PROMPT, PromptLatch, is_stop

# ノード 0-2 直進，3-5 止まれ，6-8 渡る，9-10 止まれ(白線)，11-12 止まれ(横断歩道)，13-14 渡る
P = ["go"] * 3 + ["Stop at the crosswalk."] * 3 + ["Cross"] * 3 + ["Stop at the white line"] * 2 + ["stop at the crossing"] * 2 + ["Cross2"] * 2


def make(auto=True):
    L = PromptLatch(node_prompts=P, cross_max_sec=20.0)
    L.set_autonomous(auto)
    return L


def feed(L, i, t=0.0):
    L.set_prompt(P[i], i, t)
    return L.effective_prompt()


def test_is_stop_word():
    assert is_stop("Come to a stop when you reach the zebra crossing") and is_stop("STOP here")
    assert not is_stop("Go nonstop") and not is_stop(None)


def test_latch_holds_until_cross_then_next_instruction():
    L = make()
    assert feed(L, 1) == "go"
    assert feed(L, 3) == "Stop at the crosswalk."
    assert feed(L, 7) == "Stop at the crosswalk."      # 推定が区間を抜けても保持
    L.cross()
    assert L.effective_prompt() == "Cross"              # /cross で次の指示
    assert feed(L, 4) == "Cross"                        # 推定が止まれの区間に戻っても渡る指示のまま
    assert feed(L, 6) == "Cross"                        # 区間を抜けたら地図の指示
    assert not L.cross_override
    assert feed(L, 5) == "Cross"                        # 渡った区間に少し戻っても止まれは出さない


def test_no_latch_in_manual_and_cleared_on_manual():
    L = make(auto=False)
    assert feed(L, 3) == "Stop at the crosswalk."
    assert feed(L, 7) == "Cross"                        # 手動では保持しない
    L = make()
    feed(L, 3); feed(L, 7)
    L.set_autonomous(False)
    assert L.effective_prompt() == "Cross"              # 手動に切り替えたら保持をやめる


def test_skipped_stop_section_is_latched():
    L = make()
    feed(L, 2)
    assert feed(L, 7) == "Stop at the crosswalk."      # 2 -> 7 に飛んで止まれを一度も出さなかった


def test_cross_ignored_without_latch():
    L = make()
    feed(L, 1)
    L.cross()
    assert L.effective_prompt() == "go" and not L.cross_override


def test_next_is_also_stop_keeps_holding():
    L = make()
    feed(L, 9)
    L.cross()                                           # 白線の次も止まれ(横断歩道)
    assert L.stop_latched and L.effective_prompt() == "stop at the crossing"
    L.cross()
    assert L.effective_prompt() == "Cross2"


def test_cross_timeout_relatches_when_still_in_stop_section():
    L = make()
    feed(L, 3)
    L.cross()
    for k in range(99):
        L.check_cross_timeout(True, 0.2, k * 0.2)       # 動いて 19.8 秒
    assert L.effective_prompt() == "Cross"
    L.check_cross_timeout(False, 0.2, 20.0)             # 止まって待っている間は数えない
    assert L.effective_prompt() == "Cross"
    for k in range(2):                                  # 動いた時間が 20 秒を超えた: 地図の指示に戻し，まだ止まれの区間なので保持し直す
        L.check_cross_timeout(True, 0.2, 20.2 + k * 0.2)
    assert L.stop_latched and L.effective_prompt() == "Stop at the crosswalk."


def test_without_topomap_cross_released_by_time():
    L = PromptLatch(node_prompts=None, cross_release_sec=3.0)
    L.set_autonomous(True)
    L.set_prompt("Stop here", None, 0.0)
    L.cross()
    assert L.effective_prompt() == NO_PROMPT
    L.set_prompt("go", None, 1.0)
    L.set_prompt("go", None, 3.9)
    assert L.cross_override
    L.set_prompt("go", None, 4.1)                       # 止まれ以外が 3 秒続いた
    assert not L.cross_override and L.effective_prompt() == "go"
