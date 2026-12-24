

from scripts.run_final_only_shards import stop_reason


def test_an_unattested_fingerprint_stops_the_queue():
    log = ("app.services.trajectory_evaluator.EvaluatorMismatch: Arena does not attest "
           "to a valid evaluator fingerprint (HTTP 409)")
    assert stop_reason(log) == "evaluator_mismatch"


def test_a_healthy_shard_log_does_not_stop_the_queue():
    assert stop_reason("cp1 created\ncp1 pending\ncp1 judging\n") is None


def test_a_drift_warning_does_not_stop_the_batch():
    """warn mode promises "continuing"; its text also matches the fatal fingerprint markers."""
    from scripts.run_final_only_shards import stop_reason
    warning = (
        "WARNING evaluator drift (ARENA_EVALUATOR_DRIFT=warn, continuing): "
        "Evaluator code mismatch: expected 7be08bc2, Arena loaded c8bba6a2. "
        "Start Arena from the same release checkout as the evaluator.\n"
        "cp1 created 66e235b7\ncp1 judging\ncp1 completed\n")
    assert stop_reason(warning) is None


def test_a_real_fingerprint_failure_still_stops_the_batch():
    from scripts.run_final_only_shards import stop_reason
    fatal = ("httpx.HTTPStatusError: Arena does not attest to a valid evaluator fingerprint; "
             "it attests to c8bba6a2.\n")
    assert stop_reason(fatal) == "evaluator_mismatch"


def test_a_fatal_marker_beside_a_drift_warning_still_stops():
    from scripts.run_final_only_shards import stop_reason
    both = ("WARNING evaluator drift (ARENA_EVALUATOR_DRIFT=warn, continuing): "
            "Evaluator code mismatch: expected 7be08bc2\n"
            "EvaluatorMismatch: Arena does not attest to a valid evaluator fingerprint\n")
    assert stop_reason(both) == "evaluator_mismatch"


def test_a_hung_runner_is_killed_and_left_retryable(tmp_path, monkeypatch):
    """A runner that never exits must not hold a worker forever."""
    import scripts.run_final_only_shards as driver
    monkeypatch.setenv(driver.SHARD_TIMEOUT_ENV, "1")
    assert driver.shard_timeout() == 1

    shard = tmp_path / "taskA" / "modelA" / "parent_shards" / "parent_shard_X1"
    (shard / "prepared").mkdir(parents=True)
    (shard / "prepared" / "trajectory.json").write_text("{}")
    report = shard / "report_p1" / "parent_shard_X1_p1.json"
    report.parent.mkdir(parents=True)
    report.write_text('{"rounds": [{"task_status": null}]}')

    def hang(*args, **kwargs):
        raise driver.subprocess.TimeoutExpired(cmd="runner", timeout=kwargs.get("timeout"))

    monkeypatch.setattr(driver.subprocess, "run", hang)
    outcome = driver.run(shard, "http://127.0.0.1:1", tmp_path / "logs", provider="p1",
                         harness="deepseek-api+step-5-preview")
    assert outcome["status"] == "timeout"
    assert outcome["exit"] is None
    # The unfinished report is dropped so the shard stays retryable.
    assert not report.is_file()


def test_an_invalid_timeout_falls_back_to_the_default(monkeypatch):
    import scripts.run_final_only_shards as driver
    monkeypatch.setenv(driver.SHARD_TIMEOUT_ENV, "not-a-number")
    assert driver.shard_timeout() == driver.DEFAULT_SHARD_TIMEOUT
    monkeypatch.setenv(driver.SHARD_TIMEOUT_ENV, "-5")
    assert driver.shard_timeout() == driver.DEFAULT_SHARD_TIMEOUT
