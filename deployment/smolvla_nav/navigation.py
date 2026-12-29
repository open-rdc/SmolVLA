#!/usr/bin/env python3
"""SmolVLA navigation inference node.

NavVLA の deployment/navvla/navigation.py を参考にした SmolVLA 版の推論スクリプト。
OmniVLA との違い（このチェックポイントの仕様）:

  - 入力画像は同一カメラの時系列 3 枚（camera1=現在 / camera2=1秒前 / camera3=2秒前）。
    SmolVLA の 3 視点スロットを時間軸に転用しているので front キーは使わない。
  - observation.state = [v, omega]   (2 次元, body frame の並進速度と角速度)
  - task = 言語指示の文字列（内部で tokenize される）
  - 出力 action = [dx_body, dyaw]    (chunk_size=50 の行動列を内部キューで管理)
  - 学習は FPS=5 => dt=0.2s。よって v = dx_body/dt, omega = dyaw/dt。

正規化(mean/std)・rename・tokenize は保存済みの preprocessor/postprocessor が
自動でやってくれるので、こちらが用意するのは「生の」観測 dict だけでよい。

2026-12-03: NavVLA の feat/yaw-rate-control(つくばの実機)から次を移した。パラメータ nav_config に渡した yaml で切り替える
(渡さなければどれも使わず従来どおり)。キーの名前と意味は NavVLA の nav.yaml と同じ。
  - stop_path_m: 予測した経路(4.8 秒ぶん)が今の位置からこの距離[m]以内なら止める
  - stop_hold_sec / go_confirm_sec: 止まる予測を保つ(stop_hold.py)
  - yaw_ctrl_enable: ω 優先の減速＋カメラで測った回る速さの PI(yaw_rate_control.py)。目標の ω は行動の dyaw/DT をそのまま使う(倍率なし)
  これらは /smolvla_cmd_vel_raw に出す (v, ω) に掛かる。path_follower_node の Pure Pursuit は ω を置き換えるので，
  回る速さの制御を使うときは use_pure_pursuit:=false にする(launch/smolvla_nav.launch.py の既定)。
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Optional

# 起動が長いので段階ごとにログを出す(2026-12-03，NavVLA と同じ書き方)。ノードができる前は rclpy のロガーが使えないので print
_T0 = time.monotonic()
print("[smolvla_navigation] 起動 1/4: torch / lerobot(SmolVLA)を import 中…", flush=True)

import cv2
import numpy as np
import torch
import yaml

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

print(f"[smolvla_navigation] 起動 1/4: import 完了 ({time.monotonic() - _T0:.1f}s)", flush=True)

import threading

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Path as NavPath
from sensor_msgs.msg import Image

from smolvla_nav.image_convert import image_msg_to_bgr
from smolvla_nav.pure_pursuit import integrate_path
from smolvla_nav.stop_hold import StopHold
from smolvla_nav.yaw_rate_control import VisualGyro, YawRateController, strip_of
from std_msgs.msg import Bool, String


# 学習時と揃える定数（training/data/lerobot_dataset.py と一致させること）
FPS = 5
DT = 1.0 / FPS
# camera2/camera3 に入れる過去の画像の時刻[秒前]。学習データ(lerobot_dataset.py)の 5 フレーム前・10 フレーム前と同じ
CONTEXT_SEC = (5 * DT, 10 * DT)
IMG_H, IMG_W = 224, 224

# --- 経路追従モードの既定値（既定は OFF = 従来どおり生の dyaw をそのまま流す）---
# 実機で「コース端に寄ると中央に戻れない」問題の切り分け/対策用。モデルの計画は
# 「1〜2秒まっすぐ → その後ゆるやかに戻る」形をしているが、推論が ~1.2s かかるため
# chunk の先頭6ステップ程度しか実行されず、曲がり始める部分に到達しない。
# 実験中に ros2 param set で切り替えたいので ROS2 パラメータにしてある。
# 注意: Pure Pursuit による操舵の置き換えは path_follower.py（別ノード）が
# /smolvla_pred_path を購読して行う。ここでは publish しない（決定: pred_path が
# 正しく cmd_vel に反映されていなかったバグ修正で分離した）。
DEFAULT_STEP_LOOKAHEAD = 0          # chunk の何ステップ先の行動を使うか（不感帯の実測用）

# デノイズのステップ数。0 ならポリシー側の既定（num_steps=4）に従う。
#
# 積分は Heun法（2段2次）で固定されており、1ステップにつき速度場を2回評価する。
# 推論時間は「ステップ数」ではなく「評価回数 = 2 × num_steps」に比例するので、
# 既定の 4 は評価8回。以前の陽的オイラー法 num_steps=10（評価10回）より速く、
# 実測では誤差も約半分になる。
#
# ⚠ 2 以下に下げると、ステップ幅が大きすぎて修正子が割に合わない領域に入る
#   （実測では評価4回で互角、2回では1次のオイラー法のほうが正確）。
#   オイラー法に戻したい場合は feat/heun-solver 以前のブランチを使うこと。
DEFAULT_NUM_STEPS = 4               # 0 なら上書きしない。チェックポイントのconfig.jsonの値(10)より優先

# colcon install 後は __file__ が site-packages 配下になり parents[2] ではリポジトリルートに
# 届かないため、env_humble.sh が設定する SMOLVLA_REPO_ROOT を優先する。未設定時（ソースツリーから
# 直接実行する場合）だけ従来通り __file__ から逆算する。
_env_repo_root = os.environ.get("SMOLVLA_REPO_ROOT")
_REPO_ROOT = Path(_env_repo_root) if _env_repo_root else Path(__file__).resolve().parents[2]

# nav_config の相対パスの基準(config/ のあるパッケージルート)。place_prompt_node.py の THIS_DIR と同じ決め方
_env_pkg_root = os.environ.get("SMOLVLA_NAV_PKG_ROOT")
_PKG_ROOT = Path(_env_pkg_root) if _env_pkg_root else Path(__file__).resolve().parents[1]


def chunk_reach(chunk: np.ndarray, horizon_sec: float) -> float:
    """行動列の先頭 horizon_sec 秒ぶんを経路に直したとき，今の位置から一番遠い点までの距離[m]。

    NavVLA(OmniVLA-edge)の stop_path_m は「予測した 8 点(4.8 秒)が全部この距離以内なら止める」。
    SmolVLA は 0.2 秒ごとの [dx_body, dyaw] なので，同じ 4.8 秒ぶん(24 ステップ)を積分して同じ量を出す。
    """
    n = max(1, int(round(horizon_sec / DT)))
    poses = integrate_path(np.asarray(chunk)[:n])
    return float(np.hypot(poses[:, 0], poses[:, 1]).max())


# チェックポイントの場所（tar.gz を展開した先）
# 旧: smolvla_orne_tc_ms_rec5_ckpt (残置してあるので戻す場合はここを書き換えるだけでよい)
DEFAULT_CKPT = _REPO_ROOT / "training" / "data" / "weight" / "smolvla_rec5_v2_ckpt" / "pretrained_model"


# ══════════════════════════════════════════════════════════════════
#  SmolVLA ラッパー
# ══════════════════════════════════════════════════════════════════
class SmolVLAModel:
    """学習済み SmolVLA をロードし、1 枚の画像+状態+指示から action を返す。"""

    def __init__(
        self,
        ckpt_dir: Path = DEFAULT_CKPT,
        device: Optional[str] = None,
        num_steps: int = DEFAULT_NUM_STEPS,
    ) -> None:
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

        # 1) ポリシー本体（重み込み）をロード。config.json / model.safetensors を読む。
        self.policy = SmolVLAPolicy.from_pretrained(str(ckpt_dir))

        # 2) デノイズのステップ数の上書き。推論時にしか効かないので重みは取り直さない。
        #    チェックポイントの config.json に num_steps=10 が保存されていても、
        #    ここで上書きすれば新しい既定を使える。
        if num_steps > 0:
            self.policy.config.num_steps = num_steps
        self.num_steps = self.policy.config.num_steps
        # 推論時間はステップ数ではなく速度場の評価回数に比例する。Heun は1ステップ2評価。
        # 回帰(action_head=regression)は行動側の計算が 1 回だけで，num_steps は使わない。
        self.regression = getattr(self.policy.config, "action_head", "flow") == "regression"
        self.nfe = 1 if self.regression else self.num_steps * 2

        self.policy.to(self.device).eval()

        # vision encoder(SigLIP)を torch.compile でカーネル融合させる案は無効化。
        # RTX 2070 Max-Q だと "Not enough SMs to use max_autotune_gemm mode" /
        # "does not support bfloat16 compilation natively" という警告が出るほど
        # 相性が悪く、コンパイルが非常に長時間かかる(またはハングする)ため
        # /smolvla_pred_path が全く出ない状態になった。効果も575ms→450ms程度と
        # 大きくなかったため、いったん無効化して切り分ける。

        # 2) 保存済みの前処理/後処理パイプラインをロード。
        #    preprocessor : rename(front->camera1) -> batch化 -> tokenize -> device転送 -> 正規化
        #    postprocessor: action の逆正規化（mean/std を戻す）
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=str(ckpt_dir),
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )

        # 行動キューを空に。エピソード（自律走行）を開始するたびに reset() を呼ぶ。
        self.policy.reset()

        # フレームid -> 画像埋め込みtensor のキャッシュ。時系列3枚(camera1/2/3)は履歴バッファの
        # スライドにより後続の呼び出しで同じ物理フレームを指すことが多いため、vision encoderの
        # 再計算を避けられる。呼び出し側(SmolVLANavigationNode)がフレームごとに安定したidを
        # 割り当てて infer_chunk() に渡す。
        self._image_embed_cache: dict[int, torch.Tensor] = {}

    def reset(self) -> None:
        """自律走行を開始/再開するたびに呼ぶ（内部の action chunk キューを空にする）。"""
        self.policy.reset()
        self._image_embed_cache.clear()

    def prune_image_embed_cache(self, valid_ids: set[int]) -> None:
        """もう履歴バッファに残っていないフレームのキャッシュを捨てる（無限に増えないように）。"""
        stale = [k for k in self._image_embed_cache if k not in valid_ids]
        for k in stale:
            del self._image_embed_cache[k]

    def _build_batch(self, images_rgb: list[np.ndarray], state: np.ndarray, task: str) -> dict:
        """時系列3枚+状態+指示から観測 dict を組み立てる（正規化前の「生の」batch）。

        camera1=現在(t) / camera2=1秒前 / camera3=2秒前 の順に入れる。学習時の
        build_features() と同じ割り当てにすること。
        VISUAL は IDENTITY 正規化なので [0,1] で渡す（内部の prepare_images が [-1,1] に変換する）。
        """
        if len(images_rgb) != 3:
            raise ValueError(f"images_rgb must have 3 frames (t, t-1s, t-2s), got {len(images_rgb)}")

        batch: dict = {
            # HWC uint8 [0,255] -> CHW float [0,1]
            f"observation.images.camera{i + 1}": torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
            for i, im in enumerate(images_rgb)
        }
        batch["observation.state"] = torch.from_numpy(np.asarray(state, np.float32))  # (2,)
        batch["task"] = task
        return batch

    @torch.no_grad()
    def infer(self, images_rgb: list[np.ndarray], state: np.ndarray, task: str) -> np.ndarray:
        """1 ステップ推論して action [dx_body, dyaw] を返す。

        Args:
            images_rgb: [現在(t), 1つ前(t-1), 2つ前(t-2)] の3枚。各 HWC, uint8, RGB。
                        (IMG_H, IMG_W にリサイズ済み想定)
            state:     [v, omega] の float 配列 (shape (2,))。
            task:      言語指示（例: "go straight along the road"）。

        Returns:
            action: np.ndarray shape (2,) = [dx_body, dyaw]（逆正規化済みの実スケール）。
        """
        batch = self._build_batch(images_rgb, state, task)
        batch = self.preprocessor(batch)          # 正規化・tokenize・device 転送
        # GPU では fp16 autocast で推論（Turing のテンソルコアで約3倍速、精度低下は実質なし）。
        # 誤差の出やすい演算は autocast が自動で fp32 に保つ。CPU 時は従来どおり fp32。
        if self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                action = self.policy.select_action(batch)  # (1, action_dim) 内部キューから1手
        else:
            action = self.policy.select_action(batch)
        action = self.postprocessor(action)        # 逆正規化して実スケールへ

        return action.squeeze(0).float().cpu().numpy()  # (2,) = [dx_body, dyaw]

    @torch.no_grad()
    def infer_chunk(
        self,
        images_rgb: list[np.ndarray],
        state: np.ndarray,
        task: str,
        image_ids: Optional[list[int]] = None,
    ) -> np.ndarray:
        """3枚の時系列観測から 50 ステップ分の行動列をまとめて返す（非同期先読み用）。

        select_action は内部キューから1手ずつ返すが、こちらは chunk 全体を返すので
        呼び出し側で自前キューを管理できる。

        Args:
            images_rgb: [現在(t), 1つ前(t-1), 2つ前(t-2)] の3枚。infer() と同じ形式。
            image_ids: images_rgb の各フレームに対応する安定したid（省略時はキャッシュ無効）。
                       同じidが渡された画像は前回計算した埋め込みを再利用する。

        Returns:
            actions: np.ndarray shape (chunk_size, 2) = [[dx_body, dyaw], ...]
        """
        batch = self._build_batch(images_rgb, state, task)
        batch = self.preprocessor(batch)
        kwargs = {"image_ids": image_ids, "image_embed_cache": self._image_embed_cache}
        if self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                chunk = self.policy.predict_action_chunk(batch, **kwargs)  # (1, chunk_size, action_dim)
        else:
            chunk = self.policy.predict_action_chunk(batch, **kwargs)
        chunk = self.postprocessor(chunk)
        return chunk.squeeze(0).float().cpu().numpy()  # (chunk_size, 2)


# ══════════════════════════════════════════════════════════════════
#  ROS2 ノード
# ══════════════════════════════════════════════════════════════════


def weights_summary(ckpt_dir: Path) -> str:
    """どの重みで動いているかを取り違えないための 1 行(2026-12-03)。学習の名前・ステップ・学習データ・大きさ・更新日時・md5 の先頭"""
    ckpt_dir = ckpt_dir.resolve()
    f = ckpt_dir / "model.safetensors"
    parts = [f"重み: SmolVLA {ckpt_dir}"]
    # outputs/train/<学習の名前>/checkpoints/<ステップ>/pretrained_model の形なら，名前とステップを出す
    if ckpt_dir.parent.parent.name == "checkpoints":
        parts.append(f"学習 {ckpt_dir.parent.parent.parent.name}・ステップ {ckpt_dir.parent.name}")
    try:
        cfg = json.loads((ckpt_dir / "train_config.json").read_text())
        parts.append(f"学習データ {cfg.get('dataset', {}).get('repo_id', '?')}")
    except Exception:
        pass
    if f.exists():
        st = f.stat()
        h = hashlib.md5()
        with f.open("rb") as fp:
            for b in iter(lambda: fp.read(1 << 24), b""):
                h.update(b)
        parts.append(
            f"model.safetensors {st.st_size / 1e6:.0f} MB・更新 {time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))}・md5 {h.hexdigest()[:8]}…"
        )
    return "，".join(parts)


class SmolVLANavigationNode(Node):
    def __init__(self) -> None:
        super().__init__("smolvla_navigation")

        # --- モデル（実装済み）---
        # ステップ数は起動時にだけ効く（推論スレッドが走り出す前にモデルを作るため）。
        # 変えたい場合はノードを立て直すこと。
        self.declare_parameter("num_steps", DEFAULT_NUM_STEPS)
        # 重み(pretrained_model ディレクトリ)。空なら DEFAULT_CKPT(旧カメラ)。
        self.declare_parameter("ckpt_dir", "")
        ckpt_dir = str(self.get_parameter("ckpt_dir").value) or str(DEFAULT_CKPT)
        self.get_logger().info(f"起動 2/4: モデルと重みを読み込み中… ({ckpt_dir})")
        t = time.monotonic()
        self.model = SmolVLAModel(ckpt_dir=Path(ckpt_dir), num_steps=int(self.get_parameter("num_steps").value))
        method = (
            "回帰(行動側の計算 1 回/推論，num_steps は使わない)"
            if self.model.regression
            else f"Heun 法 {self.model.num_steps} ステップ(速度場の評価 {self.model.nfe} 回/推論)"
        )
        self.get_logger().info(
            f"起動 2/4: モデル読み込み完了 ({time.monotonic() - t:.1f}s, device={self.model.device})。"
            f"{method}"
        )
        self.get_logger().info(weights_summary(Path(ckpt_dir)))

        # --- 状態変数 ---
        self.autonomous_flag = False
        self.latest_image: Optional[np.ndarray] = None   # RGB, (IMG_H, IMG_W, 3)
        self.latest_prompt = "go straight along the road"
        self.state = np.zeros(2, dtype=np.float32)        # [v, omega]

        # --- 時系列コンテキストフレーム ---
        # 元は学習データのフレーム間隔(dt=0.2s)に厳密に揃えて「1秒前」「2秒前」を
        # tick単位で取り出していた（決定3、smolvla-temporal-context-architecture.md）。
        # だが推論レイテンシ(650〜950ms)が1秒未満になったことで、tick基準の1秒前/2秒前
        # フレームは呼び出しのたびに新規フレームとなり、画像埋め込みキャッシュが
        # 実質ヒットしなかった（詳細はコミット時のやり取り参照）。
        # ここでは「1秒前/2秒前」を実時間ではなく「前回/前々回の推論で"今"として使った
        # フレーム」と定義し直す。こうすると camera2/camera3 は必ず既に埋め込み済みに
        # なりキャッシュが確実にヒットする代わりに、実際の時間間隔は推論レイテンシに
        # 依存して変動する(厳密に1秒/2秒ではない)。レイテンシ計測用途では許容できる
        # 近似だが、実走行の精度に使う場合は実データで要検証。
        # 2026-10-24: 推論が約0.27秒まで速くなり、「前回/前々回」だと実際は約0.27/0.55秒前になって
        # 学習(1秒前/2秒前)とずれていた。推論のたびに"今"のフレームを撮影時刻つきで残し、
        # その中から「今-1秒」「今-2秒」に最も近いものを選ぶ。新規エンコードは今の1枚のままで、
        # 選ばれるフレームの時刻のずれは推論周期の半分(約±0.14秒)以内になる。
        # (オフラインでは学習どおり(5,10フレーム前)と(4,9)/(6,11)フレーム前の差はほぼ無かった)
        self._context_frames: collections.deque[tuple[int, np.ndarray, float]] = collections.deque()
        self._frame_counter = 0

        # --- パラメータ（速度上限・制御周期）---
        self.linear_max_vel = 1.0
        self.angular_max_vel = 1.0
        self.interval_ms = 200                 # 制御周期 = DT(200ms) と揃える

        # --- NavVLA(つくばの実機)から移した制御。nav_config の yaml で切り替える(空なら全部使わない) ---
        self.declare_parameter("nav_config", "")
        self.init_nav_config(str(self.get_parameter("nav_config").value))

        # --- 経路追従モード（復帰動作の実験用。既定は OFF = 従来の挙動）---
        # step_lookahead: chunk の K ステップ先の行動を使う。計画の先頭にある
        #   「まっすぐな前置き（不感帯）」を飛ばせるので、K を 0→5→10→15 と振ると
        #   不感帯の長さがステップ数で実測できる。0 = 従来どおり現在stepの行動。
        # Pure Pursuit による操舵の置き換えは path_follower.py が担当する。
        self.declare_parameter("step_lookahead", DEFAULT_STEP_LOOKAHEAD)

        # 画像の前処理。旧カメラの学習データ(create_data.py)は中央を正方形に切り出してから縮めている。
        # 魚眼(640x480)の学習データ(lerobot_dataset.py)は切り出さずに縮めているので false にする。
        self.declare_parameter("center_crop", True)
        self.center_crop = bool(self.get_parameter("center_crop").value)

        # 重複区間の集約関数（lerobot async_inference の weighted_average と同じ）。
        # 新旧chunkの同じ時刻の行動を 0.2*旧 + 0.8*新 で混ぜて滑らかに繋ぐ。
        self.aggregate_fn = lambda old, new: 0.2 * old + 0.8 * new

        # --- 非同期用: 絶対タイムステップ付きの行動辞書 + Lock ---
        # lerobot 同様、各行動を絶対時刻(step)で管理する。推論スレッドは新chunkを
        # 時刻でそろえて既存キューに集約し、制御スレッドは現在stepの行動を取り出す。
        self._step = 0                              # 次に実行する行動の絶対index
        self._actions: dict[int, np.ndarray] = {}   # {step: action(2,)}
        self._queue_lock = threading.Lock()

        # --- 経路可視化用: 直近に推論したchunk(今後10秒の予測)をそのままPathとして publish ---
        # 過去は蓄積せず、新しいchunkが来るたびに置き換える。base_link基準（=常に現在位置からの相対軌跡）。
        self.path_frame_id = "base_link"

        # --- 購読と publish ---
        self.image_sub = self.create_subscription(Image, "/image_raw", self.image_callback, 10)
        self.autonomous_sub = self.create_subscription(Bool, "/autonomous", self.autonomous_callback, 10)
        self.prompt_sub = self.create_subscription(String, "/prompt", self.prompt_callback, 10)
        # 最終的な /cmd_vel は path_follower.py が publish する。ここでは v(linear.x)と
        # フォールバック用の生 dyaw(angular.z) だけを "raw" として出す。
        self.cmd_vel_pub = self.create_publisher(Twist, "/smolvla_cmd_vel_raw", 10)
        self.pred_path_pub = self.create_publisher(NavPath, "/smolvla_pred_path", 10)

        # --- タイマーを別々のコールバックグループに分ける ---
        # MultiThreadedExecutor と併用し、重い推論(~1.2s)が制御ループを止めないようにする。
        # 各グループは MutuallyExclusive なので、推論の二重起動も防げる。
        self._control_group = MutuallyExclusiveCallbackGroup()
        self._infer_group = MutuallyExclusiveCallbackGroup()
        self.control_timer = self.create_timer(
            self.interval_ms / 1000.0, self.control_timer_callback, callback_group=self._control_group
        )
        self.infer_timer = self.create_timer(
            self.interval_ms / 1000.0, self.inference_timer_callback, callback_group=self._infer_group
        )
        # 最初の 1 回だけ出すログの印(画像・指示・推論が来たか，どこで待っているかが分かるように)
        self._seen_image = self._seen_prompt = self._seen_infer = False
        self.get_logger().info(
            f"起動 4/4: 準備完了 (起動から {time.monotonic() - _T0:.1f}s)。/image_raw・/prompt・/autonomous を待っています"
        )


    def init_nav_config(self, path: str) -> None:
        """止まる判定・止まる予測の保持・回る速さの制御の設定を読む(キーは NavVLA の nav.yaml と同じ)"""
        cfg: dict = {}
        if path:
            p = Path(path).expanduser()
            if not p.is_absolute():
                p = _PKG_ROOT / p
            with p.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            self.get_logger().info(f"nav_config: {p}")
        self.linear_max_vel = float(cfg.get("linear_max_vel", self.linear_max_vel))
        self.angular_max_vel = float(cfg.get("angular_max_vel", self.angular_max_vel))
        # 予測した経路(stop_path_sec 秒ぶん)が今の位置からこの距離[m]以内なら止める。0 で無効
        self.stop_path_m = float(cfg.get("stop_path_m", 0.0))
        self.stop_path_sec = float(cfg.get("stop_path_sec", 4.8))
        # 止まる予測を保つ。止まる予測が出たら stop_hold_sec 秒は止め，進む予測が go_confirm_sec 秒以上続いたときだけ動き出す。どちらも 0 で無効
        self.stop_hold = StopHold(float(cfg.get("stop_hold_sec", 0.0)), float(cfg.get("go_confirm_sec", 0.0)))
        self._stop_pred = False   # 直近の推論の経路が止まる予測か(推論スレッドが書き，制御スレッドが読む)
        # ω 優先の減速＋カメラで測った回る速さの PI。false で従来どおり
        self.yaw_ctrl: Optional[YawRateController] = None
        self.visual_gyro: Optional[VisualGyro] = None
        if bool(cfg.get("yaw_ctrl_enable", False)):
            self.yaw_ctrl = YawRateController(
                kp=float(cfg.get("yaw_ctrl_kp", 0.5)),
                ki=float(cfg.get("yaw_ctrl_ki", 1.0)),
                i_max=float(cfg.get("yaw_ctrl_i_max", 0.3)),
                err_max=math.radians(float(cfg.get("yaw_ctrl_err_max_deg", 15.0))),
                wheel_max=float(cfg.get("yaw_ctrl_wheel_max", 0.98)),
                tread=float(cfg.get("yaw_ctrl_tread", 0.4615)),
                w_max=self.angular_max_vel,
            )
            self.visual_gyro = VisualGyro(min_resp=float(cfg.get("yaw_ctrl_min_resp", 0.2)))
        self.latest_bgr: Optional[np.ndarray] = None    # 元の大きさの画像(回る速さを測る帯を切り出す)
        self.latest_stamp: Optional[float] = None       # その画像のヘッダの時刻[s]
        yc = (f"入(Kp {self.yaw_ctrl.kp}・Ki {self.yaw_ctrl.ki})" if self.yaw_ctrl is not None else "切")
        self.get_logger().info(
            f"起動 3/4: 制御の設定 — 止まる判定 {self.stop_path_sec} 秒先まで {self.stop_path_m} m 以内"
            f"{'(無効)' if self.stop_path_m <= 0 else ''}，止まる予測の保持 {self.stop_hold.hold_sec} 秒・"
            f"進む確認 {self.stop_hold.go_confirm_sec} 秒，回る速さの制御 {yc}"
        )

    # ---- callbacks ----------------------------------------------------
    def autonomous_callback(self, msg: Bool) -> None:
        self.stop_hold.reset()  # 自律を入れ直したら前の停止を持ち越さない
        self._stop_pred = False
        if self.yaw_ctrl is not None:  # 回る速さの制御のためた分・前の画像も持ち越さない
            self.yaw_ctrl.reset()
            self.visual_gyro.reset()
        if bool(msg.data) != bool(self.autonomous_flag):
            self.get_logger().info(
                "自律走行 開始" + ("" if self._seen_image else "(まだ画像が来ていません)") if msg.data else "自律走行 停止(手動)"
            )
        # 自律 OFF -> ON の立ち上がりで行動キューをリセット（前エピソードの残りを捨てる）。
        if msg.data and not self.autonomous_flag:
            self.model.reset()
            with self._queue_lock:
                self._actions.clear()
                self._step = 0
            # 前回走行のコンテキストフレームを持ち越さない（行動キューのクリアと同じ理由）。
            self._context_frames.clear()
        self.autonomous_flag = msg.data

    def prompt_callback(self, msg: String) -> None:
        if not self._seen_prompt:
            self._seen_prompt = True
            self.get_logger().info(f"最初の指示を受け取りました: \"{msg.data}\"")
        self.latest_prompt = msg.data

    def image_callback(self, msg: Image) -> None:
        # ROS Image -> numpy(HWC) -> RGB -> (center_crop なら中央正方形クロップ) -> 224x224 -> self.latest_image
        bgr = image_msg_to_bgr(msg)
        if bgr is None:
            self.get_logger().warn(
                f"unsupported encoding: {msg.encoding} (h={msg.height} w={msg.width} step={msg.step})",
                throttle_duration_sec=5.0,
            )
            return
        if self.yaw_ctrl is not None:
            self.latest_bgr = bgr
            self.latest_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # 3) 学習時と同じ形にして 224x224 に縮小する。center_crop なら先に中央を正方形にクロップ。
        if self.center_crop:
            h, w = rgb.shape[:2]
            side = min(h, w)
            top = (h - side) // 2
            left = (w - side) // 2
            rgb = rgb[top : top + side, left : left + side]
        resized = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)

        # infer() が期待する HWC・uint8・RGB・(224,224,3) の形で保存。
        self.latest_image = np.ascontiguousarray(resized)
        if not self._seen_image:
            self._seen_image = True
            self.get_logger().info(f"最初の画像を受け取りました ({msg.width}x{msg.height} {msg.encoding})")


    # ---- 制御ループ（軽量・絶対に止めない）---------------------------
    def control_timer_callback(self) -> None:
        """200ms ごとに現在 step の行動を取り出して /smolvla_cmd_vel_raw を発行する。推論はしない。

        ここで出す angular.z は「生の dyaw（フォールバック値）」でしかない。実際に
        走行で使う最終的な /cmd_vel の操舵は、/smolvla_pred_path を見て Pure Pursuit
        で計算する path_follower.py（別ノード）が担当する。
        """
        if not self.autonomous_flag:
            return  # 非自律時は publish しない（他コントローラに任せる）

        # 走行中に ros2 param set で切り替えられるよう毎tick読み直す（5Hzなので負荷は無視できる）。
        step_lookahead = max(int(self.get_parameter("step_lookahead").value), 0)

        # 現在 step の行動を取り出し、時刻を1つ進める（行動が無くても step は進める）。
        with self._queue_lock:
            step = self._step
            current = self._actions.get(step)      # 「今」の行動（並進速度はこれを使う）
            selected = current                     # フォールバック操舵に使う行動
            if step_lookahead:
                # K ステップ先の行動を使う。まだ届いていなければ現在stepにフォールバック。
                ahead = self._actions.get(step + step_lookahead)
                if ahead is not None:
                    selected = ahead
            self._actions.pop(step, None)          # 消化（辞書が無限に伸びないように）
            self._step += 1

        if current is None and selected is None:
            # まだ chunk が用意できていない（起動直後など）→ 安全のため停止指令。
            self.cmd_vel_pub.publish(Twist())
            return

        speed_src = current if current is not None else selected
        v = float(np.clip(float(speed_src[0]) / DT, -self.linear_max_vel, self.linear_max_vel))
        omega = float(selected[1]) / DT if selected is not None else 0.0
        omega = float(np.clip(omega, -self.angular_max_vel, self.angular_max_vel))
        v, omega = self.apply_stop_and_yaw_ctrl(v, omega)

        cmd_vel = Twist()
        cmd_vel.linear.x = v
        cmd_vel.angular.z = omega
        self.cmd_vel_pub.publish(cmd_vel)

    def apply_stop_and_yaw_ctrl(self, v: float, omega: float) -> tuple[float, float]:
        """止まる判定(stop_path_m)・止まる予測の保持・回る速さの制御を (v, ω) に掛ける。どれも無効ならそのまま返す"""
        stop_pred = self.stop_path_m > 0 and self._stop_pred
        if self.stop_hold.update(self.get_clock().now().nanoseconds * 1e-9, stop_pred):
            v, omega = 0.0, 0.0  # 止まる予測，または進む予測だが止まる予測を保っている間
        if self.yaw_ctrl is None:
            return v, omega
        # カメラ画像の帯の横ずれから，前回の周期からの回る速さ[rad/s]を出す(測れないときは None)。止めるときも帯は更新する
        w_meas = None
        if self.latest_bgr is not None and self.latest_stamp is not None:
            w_meas = self.visual_gyro.update(self.latest_stamp, strip_of(self.latest_bgr))
        if v == 0.0 and omega == 0.0:
            self.yaw_ctrl.reset()  # 止まる予測: そのまま止める
            return 0.0, 0.0
        return self.yaw_ctrl.step(v, omega, w_meas, DT)

    def _publish_pred_path(self, chunk: np.ndarray) -> None:
        """直近に推論したchunk（今後10秒分の予測）をそのまま base_link 基準の Path として publish。

        過去は蓄積しない。新しいchunkが来るたびに置き換え（毎回 poses を作り直す）。
        base_link 基準 = 常に「現在のロボット位置」からの相対軌跡として解釈される。
        """
        stamp = self.get_clock().now().to_msg()
        x = y = theta = 0.0
        poses: list[PoseStamped] = []
        for dx_body, dyaw in chunk:
            x += float(dx_body) * math.cos(theta)
            y += float(dx_body) * math.sin(theta)
            theta += float(dyaw)

            pose = PoseStamped()
            pose.header.stamp = stamp
            pose.header.frame_id = self.path_frame_id
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.orientation.z = math.sin(theta / 2.0)
            pose.pose.orientation.w = math.cos(theta / 2.0)
            poses.append(pose)

        path_msg = NavPath()
        path_msg.header.stamp = stamp
        path_msg.header.frame_id = self.path_frame_id
        path_msg.poses = poses
        self.pred_path_pub.publish(path_msg)

    # ---- 推論ループ（重い・別スレッド）-------------------------------
    def inference_timer_callback(self) -> None:
        """残量に関係なく、最新観測で毎回 chunk を計算し、
        絶対時刻でそろえて既存キューに集約する（lerobot _aggregate_action_queues 相当）。

        以前は g=0.7（30%消費で再推論、SmolVLA論文 3.3節）の閾値で間引いていたが、
        常に推論し続けて行動を更新し続けるようにするため閾値を撤廃した。
        MutuallyExclusiveCallbackGroup なので ~1.2s ブロックしても制御タイマーは
        別スレッドで回り続け、推論の二重起動もしない（前回の推論が終わり次第、即座に次の推論が始まる）。
        """
        if not self.autonomous_flag or self.latest_image is None:
            return

        with self._queue_lock:
            base_step = self._step   # この観測が予測する行動列の起点となる絶対時刻

        # 「今」は常に最新フレームを新規エンコードする。「1秒前」「2秒前」は、過去の推論で"今"として
        # 使ったフレーム(埋め込みはキャッシュ済み)のうち、撮影時刻が今-1秒/今-2秒に最も近いものを使う。
        # 起動直後で2秒分たまっていないときは、ある中で最も近いもの(無ければ現在フレーム)で埋める。
        current_image = self.latest_image     # 参照代入は GIL 下で原子的
        now_sec = self.get_clock().now().nanoseconds / 1e9
        self._frame_counter += 1
        current_id = self._frame_counter

        def nearest(target_sec: float) -> tuple[int, np.ndarray]:
            if not self._context_frames:
                return current_id, current_image
            fid, img, _ = min(self._context_frames, key=lambda f: abs(f[2] - target_sec))
            return fid, img

        cam2_id, cam2_img = nearest(now_sec - CONTEXT_SEC[0])
        cam3_id, cam3_img = nearest(now_sec - CONTEXT_SEC[1])

        image_ids = [current_id, cam2_id, cam3_id]
        images = [current_image, cam2_img, cam3_img]

        self._context_frames.append((current_id, current_image, now_sec))
        # 次の推論で今-2秒に最も近いものを選べるよう、2秒より少し古いものまで残す
        while self._context_frames and self._context_frames[0][2] < now_sec - CONTEXT_SEC[1] - 1.0:
            self._context_frames.popleft()

        # もうcamera2/camera3として参照されえないフレームの画像埋め込みキャッシュを捨てる。
        valid_ids = {current_id, cam2_id, cam3_id} | {fid for fid, _, _ in self._context_frames}
        self.model.prune_image_embed_cache(valid_ids)

        # 参照代入は GIL 下で原子的なので、最新値をスナップショットして使う。
        prompt = self.latest_prompt
        # state = [v, omega]。暫定ゼロ固定（copycat 対策で現在指令は入れない）。
        state = np.zeros(2, dtype=np.float32)

        # ここが重い（~1.2s想定）。制御ループとは別スレッドなので停止しない。
        # chunk[i] は絶対時刻 base_step + i の行動に対応する。
        # レイテンシを計測して毎回ログに出す（path_follower の path_timeout_sec を
        # 実測値に合わせて調整するための材料。5Hzで回るのでスパム防止に1秒間隔で間引く）。
        infer_start = self.get_clock().now()
        chunk = self.model.infer_chunk(images, state, prompt, image_ids=image_ids)  # (chunk_size, 2)
        latency_sec = (self.get_clock().now() - infer_start).nanoseconds / 1e9
        # VRAM も併せて出す。allocated=実際に使用中 / reserved=PyTorchがOSから確保済み。
        # 両方増える            -> リーク
        # allocated は平坦で reserved だけ増える -> アロケータの断片化
        # どちらも平坦なのに latency だけ伸びる   -> GPU外（電力制限・熱・CPU競合）
        if self.model.device.type == "cuda":
            vram = (
                f" | VRAM alloc {torch.cuda.memory_allocated() / 2**20:.0f} MiB"
                f" / reserved {torch.cuda.memory_reserved() / 2**20:.0f} MiB"
            )
        else:
            vram = ""
        self.get_logger().info(
            f"[latency] infer_chunk: {latency_sec * 1000:.0f} ms{vram}", throttle_duration_sec=1.0
        )

        # 今回のchunk(=今後10秒の予測、クリップ前の生値)をそのままRViz可視化用に publish。
        if not self._seen_infer:
            self._seen_infer = True
            self.get_logger().info(
                f"最初の推論が終わりました ({latency_sec * 1000:.0f} ms，指示 \"{prompt}\")。以後は [latency] を 1 秒おきに出します"
            )
        self._publish_pred_path(chunk)
        # 止まる予測か: 先頭 stop_path_sec 秒ぶんの経路が今の位置から stop_path_m 以内(NavVLA の stop_path_m と同じ考え方)
        if self.stop_path_m > 0:
            self._stop_pred = chunk_reach(chunk, self.stop_path_sec) <= self.stop_path_m

        # 絶対時刻でそろえて集約（lerobot と同じロジック）:
        #  - 既に実行済み(ts < 現在step)は捨てる（推論中に経過したぶん）
        #  - 未来で既存に無い時刻はそのまま追加
        #  - 既存にある時刻(=重複区間)は aggregate_fn(旧,新)=0.2旧+0.8新 で混ぜて滑らかに繋ぐ
        with self._queue_lock:
            cur_step = self._step
            for i, a in enumerate(chunk):
                ts = base_step + i
                if ts < cur_step:
                    continue
                if ts in self._actions:
                    self._actions[ts] = self.aggregate_fn(self._actions[ts], a)
                else:
                    self._actions[ts] = a


def main() -> int:
    rclpy.init()
    node = SmolVLANavigationNode()
    # 制御タイマー・推論タイマー・I/O を別スレッドで並列に回す。
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
