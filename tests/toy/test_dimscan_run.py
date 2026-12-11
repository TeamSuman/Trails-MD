import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("dimscan_run", ROOT / "benchmarks" / "toy" / "dimscan_run.py")
dr = importlib.util.module_from_spec(spec)
sys.modules["dimscan_run"] = dr  # workers pickle _run_one by module name
spec.loader.exec_module(dr)


def test_matrix_sizes_and_arms():
    a, b = dr.build("A"), dr.build("B")
    assert len(b) == 27 * 18 * 10 and {t[2] for t in b} == set(range(10))
    assert {t[0] for t in a} == {"hidden_barrier_mb", "mechanism_switch", "many_basin"}
    assert len(dr.build("B", ds=(2, 3))) > len(b)
    arms_b = {t[1] for t in b}
    for need in ("plain_md", "pbmetad_bf10_h1", "opes_tica", "wtmetad_cv_all_bf30_h2", "wtmetad_cv_true_bf10_h1", "trailsmd_density_gen"):
        assert need in arms_b
    arms_a = {t[1] for t in a if t[0] == "many_basin"}
    assert "trailsmd_density_pca_start" in arms_a and "trailsmd_density_partial" not in arms_a  # no partial CV for many_basin
    from trails_md.toy.baselines import ALL_METHODS

    assert {t[1] for t in a} | arms_b <= set(ALL_METHODS)


def test_shards_partition_tasks(tmp_path, capsys):
    outs = []
    for i in range(3):
        dr.main(["--stage", "pilot", "--shard", f"{i}/3", "--print-config", "--out", str(tmp_path)])
        outs.append(json.loads(capsys.readouterr().out)["n"])
    assert sum(outs) == len(dr.build("pilot"))


def test_run_is_resumable_and_stores_pathway(tmp_path, capsys):
    argv = ["--stage", "B", "--landscapes", "slowfast_d2_D3_a", "--arms", "plain_md", "least_counts_gen", "--seeds", "0",
            "--budget", "20000", "--workers", "1", "--out", str(tmp_path)]
    dr.main(argv)
    runs = sorted((tmp_path / "B" / "runs").glob("*.json"))
    assert len(runs) == 2
    r = json.loads(runs[0].read_text())
    assert r["pathway"]["stitched_edge_recall"] is not None and r["budget"] == 20000 and r["tuning_seed"] is True
    capsys.readouterr()
    dr.main(argv)
    assert "0 runs to do (2 done)" in capsys.readouterr().out
