"""Tests for the old-Keras compatibility copy. They need no TensorFlow: the model file is a small fake zip."""
import json
import zipfile

from api import classifier, config


def make_fake_model(path):
    """A zip with the same three file names as a real .keras file."""
    settings = {
        "config": {"layers": [{"class_name": "Dense", "config": {"units": 5, "quantization_config": None}},
                              {"class_name": "Dropout", "config": {"rate": 0.25}}]},
        "quantization_config": None,
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("metadata.json", '{"keras_version": "3.13.2"}')
        archive.writestr("config.json", json.dumps(settings))
        archive.writestr("model.weights.h5", b"pretend these are the learned numbers")


def test_remove_quantization_setting_removes_it_everywhere():
    settings = {"a": {"quantization_config": None, "keep": 1}, "b": [{"quantization_config": None, "x": 2}]}
    classifier.remove_quantization_setting(settings)
    assert settings == {"a": {"keep": 1}, "b": [{"x": 2}]}


def test_copy_has_clean_config_and_untouched_weights(tmp_path, monkeypatch):
    model_path = tmp_path / "model.keras"
    make_fake_model(model_path)
    monkeypatch.setattr(config, "MODEL_PATH", model_path)

    copy_path = classifier.make_old_keras_copy()

    with zipfile.ZipFile(copy_path) as copy:
        assert sorted(copy.namelist()) == ["config.json", "metadata.json", "model.weights.h5"]
        assert "quantization_config" not in copy.read("config.json").decode()
        assert json.loads(copy.read("config.json"))["config"]["layers"][0]["config"]["units"] == 5
        assert copy.read("model.weights.h5") == b"pretend these are the learned numbers"

    # the original file is not changed
    with zipfile.ZipFile(model_path) as original:
        assert "quantization_config" in original.read("config.json").decode()


def test_copy_is_reused_when_it_is_up_to_date(tmp_path, monkeypatch):
    model_path = tmp_path / "model.keras"
    make_fake_model(model_path)
    monkeypatch.setattr(config, "MODEL_PATH", model_path)

    first = classifier.make_old_keras_copy()
    first_time = open(first, "rb").read()
    second = classifier.make_old_keras_copy()
    assert second == first
    assert open(second, "rb").read() == first_time
