"""Tests for octtrust.gradcam."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from octtrust.gradcam import (
    blend_heatmap_overlay,
    build_contact_sheet,
    case_slug_from_path,
    compute_gradcam_heatmap,
    find_target_conv_layer_name,
    generate_gradcam_outputs,
    select_gradcam_cases,
)
from octtrust.load import CLASSES
from octtrust.replay import IMAGE_SIZE, write_predictions_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"


def test_case_slug_from_path() -> None:
    assert case_slug_from_path("test/AMD/amd_test_1001.jpg") == "test__AMD__amd_test_1001"


def test_select_gradcam_cases_real_bundle_counts_and_seed() -> None:
    df_a = select_gradcam_cases(REAL_BUNDLE, seed=42, per_class_correct=20, conf_threshold=0.95)
    df_b = select_gradcam_cases(REAL_BUNDLE, seed=42, per_class_correct=20, conf_threshold=0.95)
    assert df_a.equals(df_b)
    assert df_a["image_path"].is_unique
    assert int(df_a["in_both_wrong"].sum()) == 57
    assert int(df_a["in_high_conf_errors"].sum()) == 35
    assert int(df_a["in_correct_sample"].sum()) == 160
    assert len(df_a) == 229

    # Verify 20 sampled correctly classified scans per class.
    sampled = df_a[df_a["in_correct_sample"]]
    for cls_name in CLASSES:
        assert int((sampled["true_class"] == cls_name).sum()) == 20

    with pytest.raises(ValueError, match="per_class_correct"):
        select_gradcam_cases(REAL_BUNDLE, per_class_correct=0)


def test_compute_gradcam_heatmap_and_blend() -> None:
    # Activations (2, 2, 2), gradients: channel 0 mean=1.0, channel 1 mean=0.0.
    act = np.array(
        [[[1.0, 10.0], [2.0, 20.0]], [[-1.0, 30.0], [0.0, 40.0]]], dtype=np.float64
    )
    grad = np.array(
        [[[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]]], dtype=np.float64
    )
    hm = compute_gradcam_heatmap(act, grad)
    # ReLU([1, 2; -1, 0]) / 2 = [0.5, 1.0; 0.0, 0.0].
    assert np.allclose(hm, np.array([[0.5, 1.0], [0.0, 0.0]]), atol=1e-12)

    zero_hm = compute_gradcam_heatmap(act, np.zeros_like(grad))
    assert np.all(zero_hm == 0.0)

    rgb = np.full((2, 2, 3), 100, dtype=np.uint8)
    assert np.array_equal(blend_heatmap_overlay(rgb, hm, alpha=0.0), rgb)
    blended = blend_heatmap_overlay(rgb, hm, alpha=0.4)
    assert blended.shape == (2, 2, 3) and blended.dtype == np.uint8

    with pytest.raises(ValueError, match="alpha"):
        blend_heatmap_overlay(rgb, hm, alpha=1.5)


def test_build_contact_sheet_renders_png(tmp_path: Path) -> None:
    (tmp_path / "overlays" / "cnn").mkdir(parents=True)
    (tmp_path / "overlays" / "hybrid").mkdir(parents=True)
    dummy_img = np.zeros((*IMAGE_SIZE, 3), dtype=np.uint8)
    plt.imsave(tmp_path / "overlays" / "cnn" / "case1.png", dummy_img)
    plt.imsave(tmp_path / "overlays" / "hybrid" / "case1.png", dummy_img)

    group_df = pd.DataFrame(
        [
            {
                "true_class": "AMD",
                "cnn_pred": "AMD",
                "cnn_confidence": 0.99,
                "cnn_correct": True,
                "hybrid_pred": "AMD",
                "hybrid_confidence": 0.99,
                "hybrid_correct": True,
                "cnn_overlay": "overlays/cnn/case1.png",
                "hybrid_overlay": "overlays/hybrid/case1.png",
            }
        ]
    )
    out = build_contact_sheet(group_df, tmp_path, "Test Group", tmp_path / "sheet.jpg")
    assert out.is_file()
    assert out.read_bytes()[:3] == b"\xff\xd8\xff"
    assert out.stat().st_size <= 3 * 1024 * 1024


def test_find_target_layer_and_generate_gradcam_with_tensorflow(tmp_path: Path) -> None:
    tf = pytest.importorskip("tensorflow")
    from PIL import Image
    from tensorflow import keras

    # Create synthetic test split with 2 images per class (16 total):
    # ensure >=1 both-wrong, >=1 high-conf error, and >=1 correct per class.
    dataset_dir = tmp_path / "dataset"
    test_paths: list[str] = []
    test_targets: list[int] = []
    for idx, cls_name in enumerate(CLASSES):
        cls_dir = dataset_dir / "test" / cls_name
        cls_dir.mkdir(parents=True)
        for sample_i in range(2):
            img_path = cls_dir / f"{cls_name.lower()}_{sample_i}.png"
            arr = np.full((32, 32, 3), fill_value=idx * 25 + sample_i * 5, dtype=np.uint8)
            Image.fromarray(arr).save(img_path)
            test_paths.append(f"test/{cls_name}/{img_path.name}")
            test_targets.append(idx)

    # Synthetic CNN and Hybrid (with Transformer branch after shared conv activation).
    tf.keras.utils.set_random_seed(42)
    inp_c = keras.Input(shape=(224, 224, 3))
    xc = keras.layers.Conv2D(8, 3, strides=16, padding="same", activation="gelu", name="last_cnn_act")(
        keras.layers.Rescaling(1.0 / 255.0)(inp_c)
    )
    xc = keras.layers.GlobalAveragePooling2D(name="cnn_feature_pool")(xc)
    out_c = keras.layers.Dense(len(CLASSES), activation="softmax")(xc)
    cnn_model = keras.Model(inp_c, out_c, name="OCT_CNN_Only")
    cnn_ckpt = tmp_path / "cnn.keras"
    cnn_model.save(cnn_ckpt)

    inp_h = keras.Input(shape=(224, 224, 3))
    xh = keras.layers.Conv2D(8, 3, strides=16, padding="same", activation="gelu", name="shared_conv_act")(
        keras.layers.Rescaling(1.0 / 255.0)(inp_h)
    )
    pooled_cnn = keras.layers.GlobalAveragePooling2D(name="cnn_feature_pool")(xh)
    tokens = keras.layers.Reshape((196, 8))(xh)
    attn = keras.layers.MultiHeadAttention(num_heads=2, key_dim=4)(tokens, tokens)
    pooled_tr = keras.layers.GlobalAveragePooling1D()(attn)
    fused = keras.layers.Concatenate()([pooled_cnn, pooled_tr])
    out_h = keras.layers.Dense(len(CLASSES), activation="softmax")(fused)
    hyb_model = keras.Model(inp_h, out_h, name="OCT_CNN_Transformer")
    hyb_ckpt = tmp_path / "hybrid.keras"
    hyb_model.save(hyb_ckpt)

    assert find_target_conv_layer_name(cnn_model, keras) == "last_cnn_act"
    assert find_target_conv_layer_name(hyb_model, keras) == "shared_conv_act"

    # Build synthetic bundle where sample 0 is both-wrong & >0.95, and samples 1 per class are both-correct.
    bundle_dir = tmp_path / "bundle"
    probs_c = np.zeros((16, 8), dtype=np.float64)
    probs_h = np.zeros((16, 8), dtype=np.float64)
    for i, t in enumerate(test_targets):
        if i == 0:
            wrong_cls = 1
            probs_c[i, wrong_cls] = 0.99
            probs_c[i, t] = 0.01
            probs_h[i, wrong_cls] = 0.99
            probs_h[i, t] = 0.01
        else:
            probs_c[i, t] = 0.98
            probs_c[i, (t + 1) % 8] = 0.02
            probs_h[i, t] = 0.98
            probs_h[i, (t + 1) % 8] = 0.02
    for key, pr in (("cnn", probs_c), ("hybrid", probs_h)):
        mdir = bundle_dir / key
        mdir.mkdir(parents=True)
        write_predictions_csv(mdir / "predictions.csv", test_paths, np.array(test_targets), pr)

    out_dir = tmp_path / "gradcam_out"
    manifest = generate_gradcam_outputs(
        bundle_dir=bundle_dir,
        dataset_dir=dataset_dir,
        cnn_checkpoint=cnn_ckpt,
        hybrid_checkpoint=hyb_ckpt,
        output_dir=out_dir,
        seed=42,
        per_class_correct=1,
        conf_threshold=0.95,
    )
    assert manifest["case_count"] == 9
    assert manifest["cnn_overlay_count"] == manifest["case_count"]
    assert manifest["hybrid_overlay_count"] == manifest["case_count"]
    assert manifest["target_layers"]["cnn"]["layer_name"] == "last_cnn_act"
    assert manifest["target_layers"]["hybrid"]["layer_name"] == "shared_conv_act"
    assert (out_dir / "contact_sheet_both_wrong.jpg").is_file()
    assert (out_dir / "contact_sheet_high_conf_errors.jpg").is_file()
    assert (out_dir / "contact_sheet_correct_sample.jpg").is_file()
    assert (out_dir / "gradcam_manifest.json").is_file()
