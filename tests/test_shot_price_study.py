"""File names, stored configurations and cache identity of the study script."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "shot_price_study.py"
SMALL = ["--n-sites", "5", "--layout", "1,3", "--kinds", "opposite", "--T", "200", "--washout", "50", "--shots", "1e2,1e4"]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("shot_price_study", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def call(study, monkeypatch, out, *args):
    monkeypatch.setattr(sys, "argv", ["shot_price_study.py", str(out), *args])
    study.main()


def test_default_names_and_configuration_are_those_of_the_main_study(study, monkeypatch, tmp_path):
    call(study, monkeypatch, tmp_path, "--stage", "grid", "--lams", "0.03", *SMALL)
    f = tmp_path / "grid_N5_1-3_s0_T200_f0_opposite.json"
    cfg = json.loads(f.read_text())["config"]
    assert set(cfg) == {"stage", "n_sites", "field_site", "lams", "shots", "h", "T", "washout", "Delta", "tau", "theta", "memoryless",
                        "both_signs", "n_train", "n_test", "draws", "confirmatory", "layout", "seed", "kind"}
    z = np.load(tmp_path / "cache" / "N5_1-3_s0_T200_f0_zero.npz")
    assert set(z.files) == {"F", "V", "sec", "params"}


def test_model_enters_names_configuration_and_cache(study, monkeypatch, tmp_path):
    grid = ["--stage", "grid", "--lams", "0.03", *SMALL]
    call(study, monkeypatch, tmp_path, *grid, "--model", "tfim")
    call(study, monkeypatch, tmp_path, *grid, "--model", "tfim", "--tfim-g", "0.5")
    names = sorted(p.name for p in tmp_path.glob("grid_*"))
    assert names == ["grid_N5_1-3_s0_T200_f0_tfim-g0.5_opposite.json", "grid_N5_1-3_s0_T200_f0_tfim_opposite.json"]
    for name in names:                                              # the tag is recovered from the stored configuration alone
        cfg = json.loads((tmp_path / name).read_text())["config"]
        a = argparse.Namespace(**{k: v for k, v in cfg.items() if k not in ("layout", "seed", "kind")})
        assert name == f"grid_{study.tag(a, cfg['layout'], cfg['seed'])}_{cfg['kind']}.json"
    # a cache file of the other field value under this name is refused
    c = tmp_path / "cache"
    (c / "N5_1-3_s0_T200_f0_tfim_zero.npz").write_bytes((c / "N5_1-3_s0_T200_f0_tfim-g0.5_zero.npz").read_bytes())
    (tmp_path / names[1]).unlink()
    with pytest.raises(SystemExit, match="another model"):
        call(study, monkeypatch, tmp_path, *grid, "--model", "tfim")


def test_registered_sizes_need_the_flag(study, monkeypatch, tmp_path):
    for args in (["--model", "tfim", "--n-sites", "7", "--layout", "1,3,5"], ["--model", "brickwork", "--n-sites", "8", "--layout", "1,3,4,6"],
                 ["--model", "brickwork", "--n-sites", "5", "--layout", "1,3"]):
        with pytest.raises(SystemExit):
            call(study, monkeypatch, tmp_path, "--stage", "grid", *args)
    assert not list(tmp_path.iterdir())


def test_bound_stage(study, monkeypatch, tmp_path):
    call(study, monkeypatch, tmp_path, "--stage", "sld", "--lams", "0.03,0.3", *SMALL)
    r = json.loads((tmp_path / "sld_N5_1-3_s0_T200_f0_opposite.json").read_text())["result"]
    assert not any(r["meta"]["violations"].values()) and len(r["rows"]) == 4
    for q in r["rows"]:
        assert q["gain_over_even_block"] <= q["bound_unlock_shared"] and q["total"] <= q["bound_total_truncated"] <= 19
        assert q["bound_odd_truncated"] <= q["bound_odd_refined"]
        assert [len(q["targets"][d]["C"]) for d in ("d1", "d2")] == [8, 36]


def test_charge_stage(study, monkeypatch, tmp_path):
    call(study, monkeypatch, tmp_path, "--stage", "u1", "--n-sites", "5", "--layout", "1,3", "--T", "100")
    r = json.loads((tmp_path / "u1_N5_1-3_s0_T100_f0_enc-z_transverse.json").read_text())["result"]
    assert r["ok"] and r["rms_zero_field"] > 0.01 and r["rms_response"] > 0.01
    assert min(v["response_if_invariant"] for v in r["shifts"].values()) > 0.1


def test_zero_field_cache_does_not_depend_on_the_field_kind(study, monkeypatch, tmp_path):
    """The file ..._zero.npz is shared by all field kinds, so every kind must make it with the same propagator."""
    args = ["--stage", "grid", "--lams", "0.03", "--n-sites", "5", "--layout", "1,3", "--T", "60", "--washout", "50", "--shots", "1e2"]
    call(study, monkeypatch, tmp_path / "a", *args, "--kinds", "transverse")
    call(study, monkeypatch, tmp_path / "b", *args, "--kinds", "opposite")
    za, zb = (np.load(tmp_path / d / "cache" / "N5_1-3_s0_T60_f0_zero.npz") for d in "ab")
    assert np.array_equal(za["F"], zb["F"]) and np.array_equal(za["V"], zb["V"])
    a = argparse.Namespace(n_sites=5, field_site=0, Delta=0.5, tau=1.0, theta=1.0, encode_axis="x", model="xxz", tfim_g=1.0)
    assert study.reservoir_kwargs(a, (1, 3), "transverse", 0.0)["fields_x"] is None
    assert study.reservoir_kwargs(a, (1, 3), "transverse", 0.1)["fields_x"][0] == 0.1
