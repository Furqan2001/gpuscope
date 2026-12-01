from gpuscope.telemetry.clock import (
    DATA_READY, DATA_REQUEST, FWD_END, FWD_START, OPT_END, OPT_START, StepClock,
)


class FakeTimer:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def run_step(clock, timer, durations):
    """Record one step; ``durations`` is seconds spent after each marker."""
    for name, dt in zip([DATA_REQUEST, DATA_READY, FWD_START, FWD_END, OPT_START], durations):
        clock.mark(name)
        timer.now += dt
    clock.mark(OPT_END)
    return clock.end_step()


def test_phases_are_attributed_to_the_opening_marker():
    timer = FakeTimer()
    clock = StepClock(use_cuda=False, timer=timer)
    assert run_step(clock, timer, [0.1, 0.01, 0.2, 0.3, 0.05]) == []  # held back one step
    run_step(clock, timer, [0.1, 0.01, 0.2, 0.3, 0.05])
    (record,) = clock.flush()
    assert record["step"] == 1
    assert record["wall"] == {
        "data": 0.1, "prep": 0.01, "forward": 0.2, "backward": 0.3, "optimizer": 0.05, "other": 0.0,
    }


def test_step_records_emitted_in_order_and_flush_drains_all():
    timer = FakeTimer()
    clock = StepClock(use_cuda=False, timer=timer)
    emitted = []
    for _ in range(5):
        emitted += run_step(clock, timer, [0.1] * 5)
    emitted += clock.flush()
    assert [r["step"] for r in emitted] == [0, 1, 2, 3, 4]
    assert all(abs(r["step_time"] - 0.5) < 1e-9 for r in emitted)


def test_gradient_accumulation_sums_repeated_phases():
    timer = FakeTimer()
    clock = StepClock(use_cuda=False, timer=timer)
    for _ in range(2):  # two micro-batches, one optimizer step
        for name, dt in [(DATA_REQUEST, 0.1), (DATA_READY, 0.0), (FWD_START, 0.2), (FWD_END, 0.3)]:
            clock.mark(name)
            timer.now += dt
    clock.mark(OPT_START)
    timer.now += 0.05
    clock.mark(OPT_END)
    clock.end_step()
    (record,) = clock.flush()
    assert record["wall"]["data"] == 0.2
    assert record["wall"]["forward"] == 0.4
    assert record["wall"]["backward"] == 0.6


def test_log_after_optimizer_step_attaches_to_that_step():
    timer = FakeTimer()
    clock = StepClock(use_cuda=False, timer=timer)
    records = run_step(clock, timer, [0.1] * 5)
    clock.log({"loss": 1.5})  # called after optimizer.step(), as in a normal loop
    records += run_step(clock, timer, [0.1] * 5)
    clock.log({"loss": 1.2})
    records += clock.flush()
    assert [r["extra"]["loss"] for r in records] == [1.5, 1.2]
