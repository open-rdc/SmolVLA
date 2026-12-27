#!/usr/bin/env python3
"""トポロジカルマップ上で自己位置推定し、対応する言語指示を /prompt に配信するノード。

navigation.py (SmolVLA) はすでに /image_raw(Image) と /prompt(String) を購読しているので、
このノードを navigation.py と並行起動するだけで、現在位置に応じた言語指示が自動的に切り替わる。

NavVLA の navvla/navigation.py の init_toponav / update_toponav_goal のパターンを踏襲。

2026-12-03: NavVLA の feat/yaw-rate-control(つくばの実機)から次を移した。どれも設定(topomap_nav*.yaml)で切り替える。既定は従来どおり。
  - toponav_advance_m: 位置推定を前へ進めるのは，前に進めてからこの距離[m]以上進んだ更新だけ(観測は毎回)。距離は /cmd_vel の積分(travel_meter.py)
  - toponav_hold_when_stopped: 自律で速度 0 を出している間は位置推定を更新しない
  - stop_latch: 止まれの指示("stop" の語)を /cross まで保持し，/cross で次の指示に切り替える(prompt_latch.py)
  - /toponav_reset(std_msgs/Empty): 位置推定をその場でやり直す
  /prompt には保持・/cross を反映した指示(モデルに渡す指示)を出す。バグ取り用に NavVLA と同じ名前の
  /toponav_node・/toponav_score・/effective_prompt も出す(bag の解析の道具をそのまま使えるように)。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

# 起動を段階ごとにログに出す(2026-12-03)。ノードができる前は print
_T0 = time.monotonic()
print("[place_prompt_node] 起動 1/3: torch / PlaceNet を import 中…", flush=True)

# PlaceNet の推論も (926, 512) の内積も1回あたり数ミリ秒しかない小さな処理で、
# スレッド並列の同期コストが実処理を上回る。実測で estimate_current_node() は
# 12スレッド 212ms/回 -> 1スレッド 36ms/回 と5.9倍速くなる。
# しかも interval_ms=200 に対し1回212msかかっていたのでタイマーが飽和し、5Hz設定でも
# 実質ノンストップで6コアを占有していた。CPUを食い潰すとCPU/GPUで冷却と電力バジェットを
# 共有するノートPCではGPUクロックまで巻き添えで落ちるため、navigation_node側の
# SmolVLA推論レイテンシにも効く。
# OpenBLAS/OpenMP のスレッド数は numpy/torch の import 時に確定するので、その前に設定する。
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

# 環境変数が効くのは import 時のみなので、import 後の API でも明示的に1スレッドにする。
torch.set_num_threads(1)
cv2.setNumThreads(0)
print(f"[place_prompt_node] 起動 1/3: import 完了 ({time.monotonic() - _T0:.1f}s)", flush=True)

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Empty, Float32, Int32, String

from smolvla_nav.image_convert import image_msg_to_bgr
from smolvla_nav.prompt_latch import PromptLatch
from smolvla_nav.toponav import TopologicalNavigator
from smolvla_nav.travel_meter import TravelMeter

# THIS_DIR = smolvla_nav パッケージルート (config/, weights/ の基準)。
# colcon install 後は __file__ が site-packages 配下になり parents[1] では
# config/, weights/ を含むソースツリーのパッケージルートに届かないため、
# env_humble.sh が設定する SMOLVLA_NAV_PKG_ROOT を優先する。未設定時
# （ソースツリーから直接実行する場合）だけ従来通り __file__ から逆算する。
# navigation.py の SMOLVLA_REPO_ROOT と同じパターン。
_env_pkg_root = os.environ.get("SMOLVLA_NAV_PKG_ROOT")
THIS_DIR = Path(_env_pkg_root) if _env_pkg_root else Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class PlacePromptNode(Node):
    def __init__(self, config_path: Path) -> None:
        super().__init__("place_prompt_node")

        self.cfg = load_yaml(config_path)
        # PlaceNet は 85x85 入力の小さなモデルで、実測では forward が GPU 30.7ms/回 に対し
        # CPU 14.4ms/回 と CPU の方が速い（転送と同期のコストが計算量を上回るため）。
        # GPU を空けておけば navigation_node の SmolVLA 推論とも競合しない。
        # GPU で回したい場合は config で placenet_device: cuda を指定する。
        device_name = str(self.cfg.get("placenet_device", "cpu"))
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            device_name = "cpu"
        self.device = torch.device(device_name)

        topomap_path = self._resolve(str(self.cfg.get("topomap_path", "config/topomap/topomap.yaml")))
        image_dir = self._resolve(str(self.cfg.get("topomap_image_dir", "config/topomap/images")))
        weight_path = self._resolve(str(self.cfg.get("placenet_weight_path", "weights/placenet.pt")))

        self.toponav_min_score = float(self.cfg.get("toponav_min_score", 0.4))

        cache = topomap_path.with_name(topomap_path.name + ".cache.npz")
        self.get_logger().info(
            f"起動 2/3: トポマップを読み込み中… ({topomap_path}，"
            + ("キャッシュあり" if cache.exists() else "キャッシュなし: 初回は 20〜65 秒かかります") + ")"
        )
        t = time.monotonic()
        self.toponav = TopologicalNavigator(
            topomap_path=topomap_path,
            image_dir=image_dir,
            weight_path=weight_path,
            device=self.device,
            image_size=(85, 85),
            crop_size=int(self.cfg.get("toponav_crop_size", 288)),
            delta=float(self.cfg.get("toponav_delta", 5.0)),
            window_lower=int(self.cfg.get("toponav_window_lower", -1)),
            window_upper=int(self.cfg.get("toponav_window_upper", 1)),
            window_radius=int(self.cfg.get("toponav_window_radius", 2)),
        )
        self.get_logger().info(
            f"起動 2/3: トポマップ読み込み完了 ({time.monotonic() - t:.1f}s，{len(self.toponav.nodes)} ノード，"
            f"指示 {len({n.instruction for n in self.toponav.nodes})} 種類)"
        )

        self.latest_bgr: Optional[np.ndarray] = None
        self.last_published_instruction: Optional[str] = None
        self.toponav_current_index: Optional[int] = None

        # --- NavVLA(つくばの実機)から移した仕組み。既定は従来どおり(どれも使わない) ---
        # 位置推定を前へ進めるのは前に進めてから何 m 進んだ更新だけか(観測は毎回)。0 で従来どおり毎回。
        # 11/29 の実機で屋根付きの道の人の列で推定だけ 12 ノード先へ進んだ対策(NavVLA は 0.25)
        self.toponav_advance_m = float(self.cfg.get("toponav_advance_m", 0.0))
        self.travel = TravelMeter(scale=float(self.cfg.get("cmd_distance_scale", 0.935)))
        # 自律で速度 0 を出している間は位置推定を更新しない(遷移モデルで信念が前に流れ，停止ノードを抜けて勝手に走り出さないように)
        self.hold_when_stopped = bool(self.cfg.get("toponav_hold_when_stopped", False))
        # 止まれの指示を /cross まで保持する
        self.latch_enabled = bool(self.cfg.get("stop_latch", False))
        self.latch = PromptLatch(
            node_prompts=[n.instruction for n in self.toponav.nodes],
            cross_max_sec=float(self.cfg.get("cross_max_sec", 20.0)),
            cross_release_sec=float(self.cfg.get("cross_release_sec", 3.0)),
            log=lambda m: self.get_logger().info(m),
        )
        self.autonomous_flag = False
        self.last_linear_vel: Optional[float] = None  # 最後に出た /cmd_vel の並進速度
        self.reset_pending = False  # /toponav_reset の直後は止まっていても 1 回推定する

        # --- 十字キーの指示(NavVLA の分岐路の実験から移した，2026-12-23) ---
        # branch_buttons ノードが十字キー 左/上/右 を /branch_choice の "L"/"S"/"R" にする。branch_fixed_prompts の指示に替える。
        # toponav_prompt_from_map: false なら位置推定はするが指示は地図から決めない(指示は十字キーだけ。止まれの保持も使わない)。
        # true(既定)のまま押すと，次に地図の指示が変わるまでその指示になる
        self.prompt_from_map = bool(self.cfg.get("toponav_prompt_from_map", True))
        self.branch_fixed_prompts = {
            str(k).upper()[:1]: str(v) for k, v in (self.cfg.get("branch_fixed_prompts") or {}).items()
        }
        # 地図から指示を決めないときの，十字キーを押すまでの指示
        self.branch_prompt: Optional[str] = (
            None if self.prompt_from_map else (str(self.cfg["branch_initial_prompt"]) if self.cfg.get("branch_initial_prompt") else None)
        )
        self.last_republish_t = 0.0
        # 地図から指示を決めるとき: 押した時点の地図の指示。地図の指示がこれから変わるまで十字キーの指示を保つ
        self.branch_override_map_prompt: Optional[str] = None

        self.image_sub = self.create_subscription(Image, "/image_raw", self.image_callback, 10)
        self.autonomous_sub = self.create_subscription(Bool, "/autonomous", self.autonomous_callback, 10)
        self.cmd_sub = self.create_subscription(Twist, "/cmd_vel", self.cmd_vel_callback, 10)
        self.cross_sub = self.create_subscription(Empty, "/cross", self.cross_callback, 10)
        self.reset_sub = self.create_subscription(Empty, "/toponav_reset", self.toponav_reset_callback, 10)
        self.branch_sub = self.create_subscription(String, "/branch_choice", self.branch_choice_callback, 10)
        self.prompt_pub = self.create_publisher(String, "/prompt", 10)
        self.current_node_pub = self.create_publisher(Int32, "/toponav/current_node", 10)
        self.toponav_node_pub = self.create_publisher(Int32, "/toponav_node", 10)
        self.toponav_score_pub = self.create_publisher(Float32, "/toponav_score", 10)
        self.effective_prompt_pub = self.create_publisher(String, "/effective_prompt", 10)

        interval_ms = int(self.cfg.get("interval_ms", 100))
        self.interval_sec = interval_ms / 1000.0
        self.timer = self.create_timer(interval_ms / 1000.0, self.timer_callback)
        adv = f"{self.toponav_advance_m:.2f} m 進むごと" if self.toponav_advance_m > 0 else "毎回(従来どおり)"
        self.get_logger().info(
            f"起動 3/3: 準備完了 (起動から {time.monotonic() - _T0:.1f}s)。位置推定を前へ進めるのは {adv}，"
            f"止まっている間は更新{'しない' if self.hold_when_stopped else 'する'}，"
            f"止まれの指示を /cross まで保持{'する' if self.latch_enabled else 'しない'}。/image_raw を待っています"
        )
        if self.branch_fixed_prompts:
            self.get_logger().info(
                f"十字キーの指示: {self.branch_fixed_prompts}，"
                + ("押すと次に地図の指示が変わるまでその指示" if self.prompt_from_map
                   else f"指示は十字キーだけ(地図からは決めない)。押すまでは \"{self.branch_prompt}\"")
            )
        self._seen_image = False
        self._last_log_t: Optional[float] = None

    def _resolve(self, raw_path: str) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else THIS_DIR / path

    def image_callback(self, msg: Image) -> None:
        bgr = image_msg_to_bgr(msg)
        if bgr is None:
            self.get_logger().warn(
                f"unsupported encoding: {msg.encoding} (h={msg.height} w={msg.width} step={msg.step})",
                throttle_duration_sec=5.0,
            )
            return
        if not self._seen_image:
            self._seen_image = True
            self.get_logger().info(f"最初の画像を受け取りました ({msg.width}x{msg.height} {msg.encoding})。位置推定を始めます")
        self.latest_bgr = bgr

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def autonomous_callback(self, msg: Bool) -> None:
        self.autonomous_flag = bool(msg.data)
        # 保持は自律走行中だけ(手動に切り替えたら保持・横断をやめる)
        self.latch.set_autonomous(self.autonomous_flag and self.latch_enabled)

    def cmd_vel_callback(self, msg: Twist) -> None:
        self.last_linear_vel = float(msg.linear.x)
        self.travel.on_cmd(self._now(), msg.linear.x)

    def cross_callback(self, msg: Empty) -> None:
        self.latch.cross()
        self._publish_prompt()

    def toponav_reset_callback(self, msg: Empty) -> None:
        """位置推定をその場でやり直す。信念を捨て，次の画像で全ノードとの近さから推定し直す"""
        prev = self.toponav_current_index
        self.toponav.reset()
        self.toponav_current_index = None
        self.latch.forget_previous_index()
        self.reset_pending = True
        self.get_logger().info(f"位置推定をやり直します(/toponav_reset): 今のノード {prev} を捨て，次の画像で全ノードから推定し直します")

    def branch_choice_callback(self, msg: String) -> None:
        """十字キー: /branch_choice の L/S/R を branch_fixed_prompts の指示に替える"""
        c = str(msg.data).strip().upper()[:1]
        prompt = self.branch_fixed_prompts.get(c)
        if not prompt:
            self.get_logger().warn(f"/branch_choice '{msg.data}': branch_fixed_prompts に指示が無い(設定 {self.branch_fixed_prompts})")
            return
        self.get_logger().info(f"十字キー {c}: \"{prompt}\"")
        if self.prompt_from_map:
            self.branch_override_map_prompt = self.latch.latest_prompt if self.branch_override_map_prompt is None else self.branch_override_map_prompt
            self.latch.set_prompt(prompt, self.toponav_current_index, self._now())
        else:
            self.branch_prompt = prompt
        self._publish_prompt()

    def _publish_prompt(self) -> None:
        """モデルに渡す指示(止まれの保持・/cross の後の指示を反映)を，変わったときだけ /prompt に出す"""
        if not self.prompt_from_map:
            # 十字キーだけで指示を出す。navigation が後から起動しても受け取れるよう 1 秒ごとに出し直す
            if self.branch_prompt is None:
                return
            prompt = self.branch_prompt
            self.effective_prompt_pub.publish(String(data=prompt))
            now = time.monotonic()
            if prompt == self.last_published_instruction and now - self.last_republish_t < 1.0:
                return
            self.last_republish_t = now
            changed = prompt != self.last_published_instruction
            self.last_published_instruction = prompt
            self.prompt_pub.publish(String(data=prompt))
            if changed:
                self.get_logger().info(f"[branch] node={self.toponav_current_index} /prompt <- \"{prompt}\"")
            return
        prompt = self.latch.effective_prompt()
        self.effective_prompt_pub.publish(String(data=prompt))
        if prompt == self.last_published_instruction:
            return
        self.last_published_instruction = prompt
        self.prompt_pub.publish(String(data=prompt))
        self.get_logger().info(f"[toponav] node={self.toponav_current_index} /prompt <- \"{prompt}\"")

    def timer_callback(self) -> None:
        obs_bgr = self.latest_bgr
        if obs_bgr is None:
            return

        # 止まっていて位置推定を進めない間も /cross の後の時間は見る
        self.latch.check_cross_timeout(bool(self.last_linear_vel), self.interval_sec, self._now())
        stopped = self.hold_when_stopped and self.autonomous_flag and self.last_linear_vel == 0.0
        if not self.prompt_from_map:
            self._publish_prompt()  # 十字キーの指示(押すまでは branch_initial_prompt)
        if stopped and not self.reset_pending:
            if self.last_published_instruction is not None:
                self._publish_prompt()
            return
        was_reset, first = self.reset_pending, self.toponav_current_index is None
        self.reset_pending = False

        current_index, score = self.toponav.estimate_current_node(
            obs_bgr, advance=self.travel.take(self.toponav_advance_m)
        )
        current_node = self.toponav.nodes[current_index]
        if was_reset or first:  # 最初の推定と，やり直した直後の推定は結果を必ず出す(どこにいると思っているかが分かるように)
            self.get_logger().info(
                f"{'やり直した' if was_reset else '最初の'}位置推定: ノード {current_index}/{len(self.toponav.nodes) - 1}，"
                f"一致度 {score:.2f}{'(低い: 指示は切り替えません)' if score < self.toponav_min_score else ''}，指示 \"{current_node.instruction}\"",
                throttle_duration_sec=1.0,
            )
        self.current_node_pub.publish(Int32(data=int(current_node.node_id)))
        self.toponav_node_pub.publish(Int32(data=int(current_index)))
        self.toponav_score_pub.publish(Float32(data=float(score)))

        below = score < self.toponav_min_score
        self.get_logger().debug(
            f"[toponav] current_id={current_node.node_id} instruction=\"{current_node.instruction}\" "
            f"wmass={score:.3f} thr={self.toponav_min_score:.3f}{' BELOW' if below else ''}",
            throttle_duration_sec=1.0,
        )

        # 信頼度が低いときは instruction の切り替えを見送る（推定値のpublishは上で実施済み）
        if below:
            if self.last_published_instruction is not None:
                self._publish_prompt()
            return
        self.toponav_current_index = current_index
        if not self.prompt_from_map:
            return  # 指示は十字キーだけ(位置推定の結果は上で出している)
        if self.branch_override_map_prompt is not None:
            if current_node.instruction == self.branch_override_map_prompt:
                self._publish_prompt()
                return  # 地図の指示が変わるまで十字キーの指示を保つ
            self.get_logger().info(f"地図の指示が変わったので十字キーの指示をやめる: \"{current_node.instruction}\"")
            self.branch_override_map_prompt = None
        self.latch.set_prompt(current_node.instruction, current_index, self._now())
        self._publish_prompt()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(THIS_DIR / "config" / "topomap_nav.yaml"),
        help="topomap_nav.yaml のパス",
    )
    # ros2 run/launch は --ros-args -r __node:=... 等を付与してくるため、
    # argparseに渡す前にROS固有の引数を取り除く。
    args = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    parsed = parser.parse_args(args)

    # 空なら既定，相対パスなら deployment(THIS_DIR)基準(launch の toponav_config から渡すため)
    config_path = Path(parsed.config).expanduser() if parsed.config else THIS_DIR / "config" / "topomap_nav.yaml"
    if not config_path.is_absolute():
        config_path = THIS_DIR / config_path

    rclpy.init()
    node = PlacePromptNode(config_path)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
