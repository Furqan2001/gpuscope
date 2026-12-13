import json
import re

from gpuscope.cli import main
from gpuscope.report import build, render_html
from synthetic import healthy_gpu, write_run


def _payload(html):
    raw = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1)
    return json.loads(raw)


def _straggler_run(tmp_path):
    write_run(tmp_path, world=3, steps=60, gpu=healthy_gpu, clock="gpu",
              local=lambda r, s: {"data": 0.004} if r == 2 and 20 <= s < 45 else {})


def test_report_has_findings_timeline_and_phases(tmp_path):
    _straggler_run(tmp_path)
    data = build(tmp_path)
    (straggler,) = [f for f in data["findings"] if f["kind"] == "straggler"]
    t0, t1 = straggler["span"]
    inside = [p for p in data["lateness"][2] if t0 < p[0] <= t1]  # points sit at step ends
    outside = [p for p in data["lateness"][2] if p[0] <= t0 or p[0] > t1]
    assert min(p[1] for p in inside) > 3 > max(p[1] for p in outside)  # shading lines up with the lag
    assert set(data["phases"]) == {0, 1, 2} and set(data["gpu"]["sm_clock_mhz"]) == {0, 1, 2}
    assert [a["outcome"] for lanes in data["lifecycle"].values() for a in lanes] == ["finished"] * 3
    assert data["summary"]["findings"]["warning"] == 1


def test_failed_attempt_shows_how_each_rank_exited(tmp_path):
    write_run(tmp_path, world=2, steps=12)
    for r in range(2):  # the attempt ended without clean shutdowns
        p = tmp_path / f"rank{r}.jsonl"
        p.write_text("".join(l + "\n" for l in p.read_text().splitlines() if '"close"' not in l))
    with open(tmp_path / "rank0.jsonl", "a") as f:
        f.write(json.dumps({"type": "event", "event": "exit", "rank": 0, "attempt": 0, "ts": 2000.0,
                            "reason": "SIGTERM", "step": 12, "phase": "backward", "since": 0.1}) + "\n")
    data = build(tmp_path)
    assert data["lifecycle"][0][0]["outcome"] == "SIGTERM"
    assert data["lifecycle"][1][0]["outcome"] == "no exit record"
    (crash,) = [f for f in data["findings"] if f["kind"] == "crash"]
    assert crash["span"] is not None


def test_log_text_cannot_break_out_of_the_page(tmp_path):
    write_run(tmp_path, world=2, steps=12)
    with open(tmp_path / "rank1.jsonl", "a") as f:
        f.write(json.dumps({"type": "event", "event": "exit", "rank": 1, "attempt": 0, "ts": 2000.0,
                            "reason": "exception", "error": "</script><script>alert(1)</script>",
                            "step": 5, "phase": "forward", "since": 0.0}) + "\n")
    html = render_html(build(tmp_path))
    assert "<script>alert" not in html
    assert "__GPUSCOPE_DATA__" not in html
    assert _payload(html)["lifecycle"]["1"][0]["error"] == "</script><script>alert(1)</script>"


def test_cli_writes_report_next_to_the_logs(tmp_path, capsys):
    _straggler_run(tmp_path)
    main(["report", str(tmp_path)])
    assert (tmp_path / "report.html").exists()
    assert "report.html" in capsys.readouterr().out
