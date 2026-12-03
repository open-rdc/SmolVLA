"""つくば(魚眼)用: smolvla_nav.launch.py を，NavVLA(feat/yaw-rate-control)から移した制御を入れた設定で起動する(2026-12-03)。

  ros2 launch smolvla_nav smolvla_nav_tsukuba.launch.py ckpt_dir:=<重みの pretrained_model>

smolvla_nav.launch.py との違い(どれもここで上書きできる):
  nav_config:=config/nav_tsukuba.yaml              止まる判定・止まる予測の保持・回る速さの制御
  toponav_config:=config/topomap_nav_tsukuba.yaml  つくばのトポマップ・0.25 m ごとに進める位置推定・止まれの保持
  center_crop:=false                               魚眼は切り出さない
  use_pure_pursuit:=false                          ω は行動の dyaw/DT をそのまま使い，回る速さの制御(PI)で実際の回り方を合わせる
                                                   (Pure Pursuit は ω を置き換えるので，true にすると回る速さの制御が効かない)
言い換えの地図で走るときは toponav_config:=config/topomap_nav_tsukuba_para.yaml のように別の yaml を渡す。
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

DEFAULTS = {
    "nav_config": "config/nav_tsukuba.yaml",
    "toponav_config": "config/topomap_nav_tsukuba.yaml",
    "center_crop": "false",
    "use_pure_pursuit": "false",
    "ckpt_dir": "",
    "num_steps": "4",
    "use_toponav": "true",
}


def generate_launch_description() -> LaunchDescription:
    base = os.path.join(get_package_share_directory("smolvla_nav"), "launch", "smolvla_nav.launch.py")
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in DEFAULTS.items()]
    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(base),
        launch_arguments={k: LaunchConfiguration(k) for k in DEFAULTS}.items(),
    )
    return LaunchDescription(args + [include])
