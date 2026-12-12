# Tests for the rule: when the model is not sure and the words on the page clearly say
# another type, the words win.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "extraction"))

from router import text_overrules_model   # noqa: E402


def scores(**values):
    result = {"invoice": 0, "form": 0, "resume": 0, "id_card": 0, "certificate": 0}
    result.update(values)
    return result


def test_unsure_model_and_clear_words_change_the_type():
    assert text_overrules_model("form", 0.48, "id_card", scores(id_card=4, form=1)) is True


def test_sure_model_is_trusted():
    assert text_overrules_model("form", 0.90, "id_card", scores(id_card=6, form=0)) is False


def test_unknown_confidence_is_not_overruled():
    assert text_overrules_model("form", None, "id_card", scores(id_card=6)) is False


def test_weak_words_do_not_change_the_type():
    assert text_overrules_model("form", 0.40, "id_card", scores(id_card=2, form=0)) is False


def test_words_must_beat_the_model_type_by_two():
    assert text_overrules_model("form", 0.40, "id_card", scores(id_card=4, form=3)) is False


def test_same_type_is_not_a_change():
    assert text_overrules_model("invoice", 0.40, "invoice", scores(invoice=5)) is False


def test_no_text_guess_is_not_a_change():
    assert text_overrules_model("invoice", 0.40, None, scores()) is False
