"""Pemrosesan RGB dan pemeringkatan S1 sesuai notebook Machine_learning_Final_Pro."""

import json
import os
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CODE_ROOT = Path(__file__).resolve().parent.parent
CAPSULE_ROOT = CODE_ROOT.parent
DATA_ROOT = CAPSULE_ROOT / "data"
RESULTS_ROOT = CAPSULE_ROOT / "results"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


LABELS = read_json(DATA_ROOT / "models/class_names.json")
GALLERY = read_json(DATA_ROOT / "assets/gallery.json")
TEST = read_json(DATA_ROOT / "assets/test.json")
TYPES = {"M1": "GAP · backbone beku", "M2": "GAP · fine-tuning", "M3": "GeM · fine-tuning"}


def sample(image_id):
    with zipfile.ZipFile(DATA_ROOT / "assets/images.zip") as z:
        return z.read(f"{int(image_id):04d}.jpg")


def check_image(raw):
    with Image.open(BytesIO(raw)) as im:
        if im.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError("Gunakan format JPG, PNG, atau WebP.")
        if im.width * im.height > 18000000:
            raise ValueError("Resolusi terlalu tinggi. Pilih foto hingga 18 megapiksel.")
        if getattr(im, "is_animated", False):
            raise ValueError("Pilih satu gambar diam.")
        use_pil = im.format == "WEBP" or im.getexif().get(274, 1) != 1
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    return rgb, use_pil


def load(code):
    if code not in TYPES:
        raise ValueError("Model tidak dikenal.")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    from core import gem  # noqa: F401  Mendaftarkan layer GeM untuk M3
    import tensorflow as tf

    model = tf.keras.models.load_model(
        DATA_ROOT / f"models/MobileNetV2_{code}_S1.keras", compile=False, safe_mode=True
    )
    net = tf.keras.Model(model.inputs[0], [model.output, model.get_layer("embedding_1280").output])
    features = np.load(DATA_ROOT / f"assets/{code}.npy", allow_pickle=False)
    if features.shape != (len(GALLERY), 1280) or not np.isfinite(features).all():
        raise ValueError("Indeks tidak sesuai dengan galeri.")
    return net, features


def analyze(bundle, raw, rgb, use_pil):
    import tensorflow as tf

    net, features = bundle
    im = (
        tf.convert_to_tensor(np.asarray(rgb))
        if use_pil
        else tf.io.decode_image(raw, channels=3, expand_animations=False)
    )
    im = tf.image.resize(tf.cast(im, tf.float32), (224, 224), method="bilinear")
    x = tf.keras.applications.mobilenet_v2.preprocess_input(im)
    p, v = net(x[None, ...], training=False)
    q = v.numpy()[0]
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    scores = features @ q
    order = np.argsort(-scores, kind="stable")[:5]
    hits = [dict(GALLERY[i], cosine=float(scores[i])) for i in order]
    return p.numpy()[0], hits
