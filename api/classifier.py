"""Step 1 of the pipeline: look at the picture and guess the document type with the CNN."""
import json
import os
import zipfile

import numpy as np
from PIL import Image

from api import config

# The model is large, so we load it once, the first time it is needed, and keep it.
_model = None


def model_exists():
    """True if the trained model file is on disk."""
    return os.path.exists(config.MODEL_PATH)


def remove_quantization_setting(value):
    """Delete every 'quantization_config' entry inside the model settings.

    Newer Keras versions write this setting into the model file (it is always empty here).
    Older Keras versions do not know it and refuse to load the file, so we remove it.
    """
    if isinstance(value, dict):
        value.pop("quantization_config", None)
        for inner in value.values():
            remove_quantization_setting(inner)
    elif isinstance(value, list):
        for item in value:
            remove_quantization_setting(item)


def make_old_keras_copy():
    """Make a copy of the model file that older Keras versions can read. Return its path.

    A .keras file is a zip with three files. We copy all of them unchanged,
    except config.json, from which we remove the setting above.
    The weights (the learned numbers) are not touched.
    """
    original_path = str(config.MODEL_PATH)
    copy_path = original_path.replace(".keras", "") + "_oldkeras.keras"

    if os.path.exists(copy_path) and os.path.getmtime(copy_path) >= os.path.getmtime(original_path):
        return copy_path     # made earlier, still up to date

    with zipfile.ZipFile(original_path) as original, zipfile.ZipFile(copy_path, "w", zipfile.ZIP_DEFLATED) as copy:
        for name in original.namelist():
            content = original.read(name)
            if name == "config.json":
                settings = json.loads(content)
                remove_quantization_setting(settings)
                content = json.dumps(settings).encode("utf-8")
            copy.writestr(name, content)
    return copy_path


def get_model():
    """Load the Keras model (only the first time)."""
    global _model
    if _model is None:
        import tensorflow as tf   # imported here so the API starts quickly

        try:
            _model = tf.keras.models.load_model(config.MODEL_PATH)
        except Exception as error:
            # An older Keras cannot read the file. Try the cleaned copy. Any other problem is a real error.
            if "quantization_config" not in str(error):
                raise
            _model = tf.keras.models.load_model(make_old_keras_copy())
    return _model


def load_class_names():
    """Return the class names in the order the model uses them.

    class_indices.json looks like {"certificate": 0, "form": 1, ...}.
    We turn it into a list where the position is the number: ["certificate", "form", ...].
    """
    with open(config.CLASS_INDICES_PATH) as file:
        name_to_number = json.load(file)

    names = [""] * len(name_to_number)
    for name, number in name_to_number.items():
        names[number] = name
    return names


def open_first_page(file_path):
    """Open an image file, or the first page of a PDF, as a Pillow image."""
    if str(file_path).lower().endswith(".pdf"):
        from pdf2image import convert_from_path

        pages = convert_from_path(str(file_path), first_page=1, last_page=1,
                                  poppler_path=os.environ.get("POPPLER_PATH"))
        return pages[0]
    return Image.open(file_path)


def prepare_image(file_path):
    """Turn the file into the array the model expects: 1 picture, 320 x 320, 3 colours."""
    import tensorflow as tf

    picture = open_first_page(file_path).convert("RGB")
    numbers = np.array(picture, dtype="float32")   # values 0 to 255
    # The same resize call that was used when the model was trained.
    numbers = tf.image.resize(numbers, (config.IMAGE_SIZE, config.IMAGE_SIZE)).numpy()
    return numbers.reshape(1, config.IMAGE_SIZE, config.IMAGE_SIZE, 3)


def classify(file_path):
    """Return (document type, confidence between 0 and 1).

    If the model file is missing, return (None, None) so the rest of the
    pipeline can still run (the extractor then guesses the type from the text).
    """
    if not model_exists():
        return None, None

    model = get_model()
    scores = model.predict(prepare_image(file_path), verbose=0)[0]   # 5 numbers that add up to 1

    best_number = int(np.argmax(scores))
    class_names = load_class_names()
    return class_names[best_number], float(scores[best_number])
