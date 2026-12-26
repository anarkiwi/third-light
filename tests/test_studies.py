"""What the study scripts share."""

import pytest
import studies


@pytest.mark.parametrize(
    "words, expected", [([], ["one", "two"]), (["two"], ["two"])], ids=["all", "named"]
)
def test_the_command_line_runs_what_it_names_or_everything(
    monkeypatch, words, expected
):
    monkeypatch.setattr("sys.argv", ["script", *words, "--workers", "3"])
    args = studies.chosen("doc", ["one", "two"], workers=2)
    assert args.study == expected and args.workers == 3


def test_an_unknown_study_is_refused_by_name(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["script", "three"])
    with pytest.raises(SystemExit):
        studies.chosen("doc", ["one", "two"])
    assert "unknown study three" in capsys.readouterr().err
