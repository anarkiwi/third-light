"""The batched stepper benchmark: its statistics, its worker and one interleaved run."""

import io
import sys

import numpy as np
import pytest
import yaml

import bench_batched
from thirdlight.machine import Machine

ROUNDS = 200


@pytest.fixture(name="spec", scope="module")
def fixture_spec(tmp_path_factory):
    """The example machine shrunk to a size the interpreted pass can run, on disk."""
    with open("examples/drsstc.yaml", encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)
    spec["secondary"]["turns"] = 60
    spec["sections"] = 20
    spec["top_load_sections"] = 8
    step = Machine.from_dict(spec).step
    spec["driver"].update(delay=4 * step, dead_time=3 * step, interrupter=None)
    path = tmp_path_factory.mktemp("bench") / "small.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return str(path), 40 * step


def sessions(slowdown):
    """Five sessions of two sides, the second slower by ``slowdown``.

    Each round's drift is shared by both sides; each session offsets the second
    side by its own bias of up to 3 %.
    """
    rng = np.random.default_rng(7)
    drift = rng.uniform(1.0, 1.5, (5, ROUNDS, 1))
    jitter = rng.normal(1.0, 0.01, (5, ROUNDS, 2))
    bias = np.stack([np.ones(5), np.linspace(0.97, 1.03, 5)], axis=1)[:, None]
    return drift * jitter * bias * np.array([1.0, slowdown])


def test_summarise_sides():
    """Each side's median, interquartile range and minimum, over every round."""
    out = bench_batched.summarise(
        [[[1.0, 10.0], [2.0, 30.0]], [[3.0, 20.0], [4.0, 40.0]]]
    )
    np.testing.assert_allclose(out["median"], [2.5, 25.0])
    np.testing.assert_allclose(out["iqr"], [1.5, 15.0])
    np.testing.assert_allclose(out["min"], [1.0, 10.0])
    assert out["range"] == pytest.approx((25.0 / 3.0, 12.5))


def test_summarise_finds_a_slowdown_beyond_the_session_bias():
    """A 20 % slowdown shows through shared drift and a 3 % bias per session."""
    out = bench_batched.summarise(sessions(1.2))
    assert out["differs"]
    assert out["ratio"] == pytest.approx(1.2, abs=0.005)
    assert out["range"] == pytest.approx((1.2 * 0.97, 1.2 * 1.03), abs=0.005)


@pytest.mark.parametrize("slowdown", [1.0, 1.02])
def test_summarise_leaves_what_the_session_bias_covers_in_the_noise(slowdown):
    """Sessions that disagree on the direction do not make a difference."""
    assert not bench_batched.summarise(sessions(slowdown))["differs"]


def test_summarise_needs_two_sessions_to_differ():
    """One session cannot tell its own bias from a difference."""
    out = bench_batched.summarise(sessions(1.2)[:1])
    assert out["ratio"] > 1.1
    assert not out["differs"]


def test_summarise_one_side_has_no_comparison():
    """A single side is only described."""
    assert "ratio" not in bench_batched.summarise([[[1.0], [2.0]]])


def test_designs_spread_the_bus(spec):
    """The designs differ only in bus voltage, across the stated band."""
    machine = Machine.from_yaml(spec[0])
    batch = bench_batched.designs(machine, 5)
    low, high = bench_batched.BUS
    np.testing.assert_allclose(
        [m.driver.bus for m in batch], machine.driver.bus * np.linspace(low, high, 5)
    )
    assert all(m.network is machine.network for m in batch)


def test_serve_times_each_request(spec):
    """The worker announces itself, then answers every request with a duration."""
    path, duration = spec
    replies = io.StringIO()
    bench_batched.serve(path, [1, 2], duration, io.StringIO("1\n2\n2\n"), replies)
    ready, *times = replies.getvalue().split()
    assert ready == "ready"
    assert len(times) == 3
    assert all(float(t) > 0.0 for t in times)


def test_main_compares_two_interpreters(spec, capsys):
    """Two sides of one interpreter give a line per side and a ratio per size."""
    path, duration = spec
    args = ["--python", sys.executable, sys.executable, "--labels", "before", "after"]
    args += ["--spec", path, "--duration", str(duration), "--threads", "1"]
    bench_batched.main(
        args + ["--sizes", "1", "2", "--repeats", "3", "--sessions", "2"]
    )
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6
    assert [line.split()[2] for line in lines] == [
        "before",
        "after",
        "after/before",
    ] * 2
    assert [int(line.split()[0]) for line in lines] == [1, 1, 1, 2, 2, 2]
    assert all("the noise" in line for line in lines[2::3])


def test_main_rejects_unmatched_labels(spec):
    """Every interpreter needs its label."""
    with pytest.raises(SystemExit):
        bench_batched.main(["--spec", spec[0], "--labels", "a", "b"])
