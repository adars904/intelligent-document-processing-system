"""Small helpers shared by the API tests."""
import io

from PIL import Image


def fake_classify(path):
    """Pretend the CNN looked at the picture and said 'invoice'."""
    return "invoice", 0.93


def fake_process_document(path, predicted_class=None, filename=None, mask_aadhaar=True, classifier_confidence=None):
    """Pretend the OCR and extraction ran. Returns a result like the real one."""
    if predicted_class == "id_card":
        fields = {"name": "Isha Kulkarni", "id_number": "XXXX XXXX 6599"}
        return {"document_type": "id_card", "extraction_status": "success", "fields": fields,
                "warnings": [], "missing_required_fields": [], "ocr_confidence": 96.0, "ocr_agreement": 0.99}

    fields = {"invoice_number": "INV-1", "gstin": "07BNDCS7688P1ZK", "total": 1000.0}
    return {"document_type": "invoice", "extraction_status": "needs_review", "fields": fields,
            "warnings": ["gstin:ocr_disagreement"], "missing_required_fields": [],
            "ocr_confidence": 94.1, "ocr_agreement": 0.976}


def make_test_png(colour="white"):
    """A tiny but real PNG picture, as bytes. A different colour gives a different file."""
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def upload(client, colour="white", filename="invoice.png", **extra):
    """Upload a small PNG and return the reply."""
    files = {"file": (filename, make_test_png(colour), "image/png")}
    return client.post("/process", files=files, data=extra)


def raising_classify(path):
    """Pretend the model failed with a very long error message, like the Keras one."""
    raise ValueError("model could not be deserialized. " + "very long text " * 200)
