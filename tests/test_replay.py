"""Tests for octtrust.replay (core tests run without TensorFlow; TF tests skip if absent)."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from octtrust.integrity import compute_sha256
from octtrust.load import CLASSES, load_model_predictions
from octtrust.replay import (
    _import_tensorflow,
    _load_keras_split_and_predict,
    compare_replayed_test_predictions,
    replay_models,
    verify_checkpoint_hashes,
    verify_dataset_splits_against_manifest,
    write_predictions_csv,
)


def test_verify_checkpoint_hashes_valid_and_mismatch(tmp_path: Path) -> None:
    cnn_ckpt = tmp_path / "best_cnn_only.keras"
    hyb_ckpt = tmp_path / "best_hybrid.keras"
    cnn_ckpt.write_bytes(b"cnn-weights")
    hyb_ckpt.write_bytes(b"hybrid-weights")

    eval_complete = {
        "models": {
            "cnn": {"checkpoint_sha256": compute_sha256(cnn_ckpt)},
            "hybrid": {"checkpoint_sha256": compute_sha256(hyb_ckpt)},
        }
    }
    res = verify_checkpoint_hashes(cnn_ckpt, hyb_ckpt, eval_complete)
    assert res["passed"] is True

    cnn_ckpt.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Checkpoint SHA-256 mismatch"):
        verify_checkpoint_hashes(cnn_ckpt, hyb_ckpt, eval_complete)

    cnn_ckpt.unlink()
    with pytest.raises(FileNotFoundError):
        verify_checkpoint_hashes(cnn_ckpt, hyb_ckpt, eval_complete)


def test_verify_dataset_splits_against_manifest(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    manifest: dict[str, str] = {}
    for split in ("val", "test"):
        for cls_name in CLASSES:
            cls_dir = dataset_dir / split / cls_name
            cls_dir.mkdir(parents=True)
            img = cls_dir / f"{cls_name.lower()}_0.jpg"
            img.write_bytes(f"{split}-{cls_name}".encode("utf-8"))
            manifest[f"{split}/{cls_name}/{img.name}"] = compute_sha256(img)

    res = verify_dataset_splits_against_manifest(dataset_dir, manifest)
    assert res["passed"] is True
    assert res["verified_images"] == 16
    assert res["split_counts"] == {"val": 8, "test": 8}

    # Tampered image fails.
    tamper_img = dataset_dir / "test" / "AMD" / "amd_0.jpg"
    tamper_img.write_bytes(b"altered-bytes")
    with pytest.raises(ValueError, match="do not match kept_manifest.json"):
        verify_dataset_splits_against_manifest(dataset_dir, manifest)


def test_write_and_compare_predictions_csv(tmp_path: Path) -> None:
    paths = ["test/CNV/b.jpg", "test/AMD/a.jpg"]
    targets = np.array([1, 0], dtype=np.int64)
    probs = np.array(
        [
            [0.05, 0.90, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.85, 0.05, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    saved_csv = write_predictions_csv(tmp_path / "saved.csv", paths, targets, probs)
    loaded = load_model_predictions(saved_csv, "cnn")
    assert list(loaded.image_paths) == ["test/AMD/a.jpg", "test/CNV/b.jpg"]

    # Slightly perturbed probabilities (< 1e-4) with identical argmax labels.
    replayed_probs = probs.copy()
    replayed_probs[0, 1] -= 1e-5
    replayed_probs[0, 0] += 1e-5
    cmp_res = compare_replayed_test_predictions(paths, replayed_probs, saved_csv)
    assert cmp_res["test_images"] == 2
    assert cmp_res["label_mismatches"] == 0
    assert cmp_res["max_abs_prob_diff"] == pytest.approx(1e-5, abs=1e-12)
    assert cmp_res["replayed_correct"] == 2


def test_import_tensorflow_missing_raises_helpful_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_missing(name: str) -> object:
        raise ImportError(f"No module named {name}")

    monkeypatch.setattr(importlib, "import_module", _raise_missing)
    with pytest.raises(ImportError, match=r"pip install -e '\.\[replay\]'"):
        _import_tensorflow()


def test_replay_models_synthetic_with_tensorflow(tmp_path: Path) -> None:
    tf = pytest.importorskip("tensorflow")
    from PIL import Image
    from tensorflow import keras

    # Build tiny synthetic models matching the expected architecture names/param counts?
    # Note: replay_models checks exact param counts (238888, 521768), so test _load_keras_split_and_predict
    # and replay_models (with EXPECTED_MODEL_SPECS monkeypatched to tiny synthetic models).
    dataset_dir = tmp_path / "dataset"
    manifest: dict[str, str] = {}
    for split in ("val", "test"):
        for idx, cls_name in enumerate(CLASSES):
            cls_dir = dataset_dir / split / cls_name
            cls_dir.mkdir(parents=True)
            img_path = cls_dir / f"{cls_name.lower()}_0.png"
            arr = np.full((32, 32, 3), fill_value=idx * 25, dtype=np.uint8)
            Image.fromarray(arr).save(img_path)
            manifest[f"{split}/{cls_name}/{img_path.name}"] = compute_sha256(img_path)

    def _make_tiny_model(name: str, seed: int) -> tuple[Path, int]:
        tf.keras.utils.set_random_seed(seed)
        inp = keras.Input(shape=(224, 224, 3))
        x = keras.layers.Rescaling(1.0 / 255.0)(inp)
        x = keras.layers.GlobalAveragePooling2D()(x)
        out = keras.layers.Dense(len(CLASSES), activation="softmax")(x)
        m = keras.Model(inp, out, name=name)
        ckpt = tmp_path / f"{name}.keras"
        m.save(ckpt)
        return ckpt, m.count_params()

    cnn_ckpt, cnn_params = _make_tiny_model("OCT_CNN_Only", 1)
    hyb_ckpt, hyb_params = _make_tiny_model("OCT_CNN_Transformer", 2)

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "kept_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Populate expected saved test predictions and validation accuracy using _load_keras_split_and_predict.
    models_meta = {}
    for key, ckpt, mname, params in (
        ("cnn", cnn_ckpt, "OCT_CNN_Only", cnn_params),
        ("hybrid", hyb_ckpt, "OCT_CNN_Transformer", hyb_params),
    ):
        loaded = keras.models.load_model(ckpt, compile=False)
        t_paths, t_targets, t_probs = _load_keras_split_and_predict(
            loaded, keras, dataset_dir, "test"
        )
        v_paths, v_targets, v_probs = _load_keras_split_and_predict(
            loaded, keras, dataset_dir, "val"
        )
        mdir = bundle_dir / key
        mdir.mkdir()
        write_predictions_csv(mdir / "predictions.csv", t_paths, t_targets, t_probs)
        val_acc = float(np.mean(np.argmax(v_probs, axis=1) == v_targets))
        models_meta[key] = {
            "checkpoint_sha256": compute_sha256(ckpt),
            "validation_replay": {"accuracy": val_acc},
        }
        del loaded
        keras.backend.clear_session()

    (bundle_dir / "evaluation_complete.json").write_text(
        json.dumps({"models": models_meta}), encoding="utf-8"
    )

    import octtrust.replay as replay_mod

    orig_specs = replay_mod.EXPECTED_MODEL_SPECS
    replay_mod.EXPECTED_MODEL_SPECS = {
        "cnn": {"model_name": "OCT_CNN_Only", "parameters": cnn_params},
        "hybrid": {"model_name": "OCT_CNN_Transformer", "parameters": hyb_params},
    }
    try:
        derived_dir = tmp_path / "derived"
        out_json = tmp_path / "replay_report.json"
        report = replay_models(
            bundle_dir=bundle_dir,
            dataset_dir=dataset_dir,
            cnn_checkpoint=cnn_ckpt,
            hybrid_checkpoint=hyb_ckpt,
            derived_dir=derived_dir,
            output_json=out_json,
        )
        assert report["overall_passed"] is True
        assert report["models"]["cnn"]["test_replay"]["label_mismatches"] == 0
        assert report["models"]["hybrid"]["test_replay"]["label_mismatches"] == 0
        assert (derived_dir / "val_predictions_cnn.csv").is_file()
        assert (derived_dir / "val_predictions_hybrid.csv").is_file()
        assert out_json.is_file()
    finally:
        replay_mod.EXPECTED_MODEL_SPECS = orig_specs
