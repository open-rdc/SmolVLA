"""SmolVLA本体 + トポロジカルマップ自己位置推定(place_prompt_node) + 経路追従(path_follower_node)を起動する。

  source <ROS2ワークスペース>/env_humble.sh   # conda ros_humble (Python3.12) に切り替え
  ros2 launch smolvla_nav smolvla_nav.launch.py

use_toponav:=false で place_prompt_node を止め、navigation.py の固定プロンプトのみで動かせる。

既定は魚眼・津田沼(2026-12-23，旧 smolvla_nav_tsukuba.launch.py の既定をここに移した):
  ckpt_dir       回帰 v6 の 7 ep 目(smolvla_fisheye_tsudanuma_v6_reg_e7_step229404，2026-12-27〜)。行動側の計算は 1 回で num_steps は使わない
                 旧: フローマッチング v6 の 13 ep 目(smolvla_fisheye_tsudanuma_v6_e13_step426036)。戻すときは ckpt_dir:= で渡す
  nav_config     config/nav_tsudanuma.yaml           止まる予測の保持・回る速さの制御(止まる判定は切る)
  toponav_config config/topomap_nav_tsudanuma_para.yaml   津田沼の言い換えの指示の地図(2026-12-29〜。元の最頻の指示は config/topomap_nav_tsudanuma.yaml)
  center_crop:=false        魚眼は切り出さない
  use_pure_pursuit:=false   ω は行動の dyaw/DT をそのまま使い，回る速さの制御(PI)で実際の回り方を合わせる
                            (Pure Pursuit は ω を置き換えるので，true にすると回る速さの制御が効かない)
つくば: nav_config:=config/nav_tsukuba.yaml toponav_config:=config/topomap_nav_tsukuba_seen.yaml ckpt_dir:=<つくばの重み>
十字キーは既定では効かない(2026-12-29)。use_branch_buttons:=true で 左/上/右 が "turn left"/"go straight"/"turn right" の指示になる(次に十字キーを押すまで保つ。地図の指示には戻らない)。
  指示を十字キーだけで出す(分岐路の実験): use_branch_buttons:=true toponav_config:=config/topomap_nav_tsudanuma_branch.yaml
旧カメラ: ckpt_dir:="" center_crop:=true nav_config:="" toponav_config:=config/topomap_nav.yaml use_pure_pursuit:=true

カメラはこのlaunchでは起動しない。/image_raw は icart_driver 側の usb_cam_node が配信する
(smolvla_navとicart_driverで別々にカメラを持つと同じデバイスを取り合って衝突するため)。
navigation単体でテストしたい場合は、別途 v4l2_camera_node 等を手動起動すること。

navigation_node は /cmd_vel を直接 publish しない。v とフォールバック用の生 dyaw を
/smolvla_cmd_vel_raw に出し、path_follower_node が /smolvla_pred_path を Pure Pursuit で
追従して最終的な /cmd_vel を publish する（決定: pred_path が正しく cmd_vel に反映され
ていなかったバグ修正で、操舵の決定を別ノードに分離した）。
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    use_toponav_arg = DeclareLaunchArgument(
        "use_toponav",
        default_value="true",
        description="true: place_prompt_node で自己位置推定して /prompt を自動更新する",
    )
    use_toponav = LaunchConfiguration("use_toponav")

    # --- navigation_node 側（速度計算・不感帯の実測用）---
    step_lookahead_arg = DeclareLaunchArgument(
        "step_lookahead",
        default_value="0",
        description="chunk の何ステップ先の行動をフォールバック操舵に使うか。0=従来",
    )

    num_steps_arg = DeclareLaunchArgument(
        "num_steps",
        default_value="4",
        description="デノイズのステップ数。0=ポリシー側の既定(4)。"
        "積分は Heun法(2段2次)固定で1ステップ2評価なので、推論時間は 2*num_steps に比例する",
    )

    ckpt_dir_arg = DeclareLaunchArgument(
        "ckpt_dir",
        default_value="/home/orne/ornebox_ws/src/SmolVLA/training/data/weight/smolvla_fisheye_tsudanuma_v6_reg_e7_step229404/pretrained_model",
        description="SmolVLA の重み(pretrained_model ディレクトリ)。空なら旧カメラの既定",
    )

    center_crop_arg = DeclareLaunchArgument(
        "center_crop",
        default_value="false",
        description="true: 中央を正方形に切り出してから縮める(旧カメラ)。魚眼の重みは false",
    )

    # --- NavVLA(つくばの実機)から移した制御の設定(2026-12-03)。空なら従来どおり ---
    nav_config_arg = DeclareLaunchArgument(
        "nav_config",
        default_value="config/nav_tsudanuma.yaml",
        description="navigation_node の止まる判定・止まる予測の保持・回る速さの制御の yaml(deployment 基準，例 config/nav_tsukuba.yaml)。"
        "空なら使わない。回る速さの制御を使うときは use_pure_pursuit:=false にすること",
    )
    toponav_config_arg = DeclareLaunchArgument(
        "toponav_config",
        default_value="config/topomap_nav_tsudanuma_para.yaml",
        description="place_prompt_node の設定 yaml(deployment 基準，例 config/topomap_nav_tsukuba.yaml)",
    )

    # --- 十字キーの指示(2026-12-23，NavVLA の branch_buttons を移した) ---
    use_branch_buttons_arg = DeclareLaunchArgument(
        "use_branch_buttons",
        default_value="false",  # 2026-12-29: 十字キーは使わないので切る(本人)
        description="true: 十字キー 左/上/右 を /branch_choice にする branch_buttons_node を起動する。"
        "指示は toponav_config の branch_fixed_prompts(無ければ押しても効かない)",
    )

    # --- path_follower_node 側（経路追従）---
    use_pure_pursuit_arg = DeclareLaunchArgument(
        "use_pure_pursuit",
        default_value="false",
        description="true: /smolvla_pred_path を Pure Pursuit で追従して操舵する。"
        "false: navigation_node の生dyawをそのまま使う",
    )
    lookahead_distance_arg = DeclareLaunchArgument(
        "lookahead_distance",
        default_value="2.5",
        description="前方注視距離[m]。不感帯(約1〜2m)より長く取ること",
    )
    path_timeout_sec_arg = DeclareLaunchArgument(
        "path_timeout_sec",
        default_value="5.0",
        description="/smolvla_pred_path がこれより古ければ生dyawにフォールバックする[s]。"
        "navigation_node の [latency] ログの infer_chunk 時間より大きくすること",
    )

    place_prompt_node = Node(
        package="smolvla_nav",
        executable="place_prompt_node",
        name="place_prompt_node",
        output="screen",
        emulate_tty=True,
        arguments=["--config", LaunchConfiguration("toponav_config")],
        condition=IfCondition(use_toponav),
    )

    branch_buttons_node = Node(
        package="smolvla_nav",
        executable="branch_buttons_node",
        name="branch_buttons",
        output="screen",
        emulate_tty=True,
        condition=IfCondition(LaunchConfiguration("use_branch_buttons")),
    )

    navigation_node = Node(
        package="smolvla_nav",
        executable="navigation_node",
        name="navigation",
        output="screen",
        emulate_tty=True,
        parameters=[
            {
                # LaunchConfiguration は文字列なので、宣言した型に明示的に変換する。
                "step_lookahead": ParameterValue(
                    LaunchConfiguration("step_lookahead"), value_type=int
                ),
                "num_steps": ParameterValue(
                    LaunchConfiguration("num_steps"), value_type=int
                ),
                "ckpt_dir": ParameterValue(
                    LaunchConfiguration("ckpt_dir"), value_type=str
                ),
                "center_crop": ParameterValue(
                    LaunchConfiguration("center_crop"), value_type=bool
                ),
                "nav_config": ParameterValue(
                    LaunchConfiguration("nav_config"), value_type=str
                ),
            }
        ],
    )

    path_follower_node = Node(
        package="smolvla_nav",
        executable="path_follower_node",
        name="path_follower",
        output="screen",
        emulate_tty=True,
        parameters=[
            {
                "use_pure_pursuit": ParameterValue(
                    LaunchConfiguration("use_pure_pursuit"), value_type=bool
                ),
                "lookahead_distance": ParameterValue(
                    LaunchConfiguration("lookahead_distance"), value_type=float
                ),
                "path_timeout_sec": ParameterValue(
                    LaunchConfiguration("path_timeout_sec"), value_type=float
                ),
            }
        ],
    )

    return LaunchDescription(
        [
            use_toponav_arg,
            step_lookahead_arg,
            num_steps_arg,
            ckpt_dir_arg,
            center_crop_arg,
            nav_config_arg,
            toponav_config_arg,
            use_pure_pursuit_arg,
            lookahead_distance_arg,
            path_timeout_sec_arg,
            use_branch_buttons_arg,
            place_prompt_node,
            branch_buttons_node,
            navigation_node,
            path_follower_node,
        ]
    )
