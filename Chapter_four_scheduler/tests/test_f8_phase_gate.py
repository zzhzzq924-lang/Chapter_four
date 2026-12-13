import json
import pytest

from formal_benchmark.run_f8_training_refinement import main


def test_plan_is_pure_and_reports_exact_budget(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["--plan"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["formal_execution"] is False
    assert payload["total"] == 180
    assert not list(tmp_path.iterdir())


def test_formal_phase_requires_explicit_authorization(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--train-lower"])
    assert exc.value.code == 2
    assert "code-only" in capsys.readouterr().err

