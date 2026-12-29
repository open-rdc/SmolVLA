"""toponav.py が NavVLA 形式のトポマップを読めること・advance=False で信念を前へ進めないことの試験(2026-12-03)。
PlaceNet の重みは読み込まない(読み込み・更新の関数だけを呼ぶ)。"""
import numpy as np
import yaml

from smolvla_nav.toponav import TopologicalNavigator


def write_navvla_map(path, n=6):
    rng = np.random.default_rng(0)
    nodes = [{"id": i, "image": f"img{i:05d}.png", "prompt": "Stop at the crosswalk." if i == 3 else "go",
              "feature": [float(v) for v in rng.normal(size=8)], "edges": [{"target": min(i + 1, n - 1)}]} for i in range(n)]
    path.write_text(yaml.safe_dump({"nodes": nodes}))


def test_load_navvla_format_and_cache(tmp_path):
    p = tmp_path / "topomap.yaml"
    write_navvla_map(p)
    nodes, feats = TopologicalNavigator._load_topomap(p)
    assert [n.instruction for n in nodes][3] == "Stop at the crosswalk." and len(nodes) == 6
    assert feats.shape == (6, 8) and np.allclose(np.linalg.norm(feats, axis=1), 1.0, atol=1e-5)
    assert (tmp_path / "topomap.yaml.cache.npz").exists()
    nodes2, feats2 = TopologicalNavigator._load_topomap(p)      # 2 回目はキャッシュから
    assert [n.instruction for n in nodes2] == [n.instruction for n in nodes] and np.allclose(feats, feats2)
    assert nodes2[0].edges == nodes[0].edges


def test_advance_false_skips_prediction():
    t = object.__new__(TopologicalNavigator)
    t.window_lower, t.window_upper = 0, 2
    t.transition = np.ones(2, dtype=np.float32)
    t.feature_matrix = np.eye(5, dtype=np.float32)
    t.lambda1 = 0.0                                              # 観測の尤度を一様にして，予測の効果だけを見る
    q = np.zeros(5, dtype=np.float32)
    t.belief = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    t._update_belief(q, advance=False)
    assert np.allclose(t.belief, [0, 1, 0, 0, 0])               # 進めない
    t._update_belief(q, advance=True)
    assert t.belief[2] > 0 and np.isclose(t.belief.sum(), 1.0)   # とどまる/1 ノード進む
