"""Grad-CAM overlays and group contact sheets for hard and reference OCT cases."""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from octtrust.load import CLASSES, load_aligned_bundle
from octtrust.replay import IMAGE_SIZE, _import_tensorflow

HIGH_CONF_THRESHOLD = 0.95
PER_CLASS_CORRECT_DEFAULT = 20
DEFAULT_SEED = 42


def case_slug_from_path(image_path: str) -> str:
    """Convert a POSIX relative image path into a safe filename stem."""
    stem = image_path.rsplit(".", maxsplit=1)[0]
    return stem.replace("/", "__")


def select_gradcam_cases(
    bundle_dir: Path,
    seed: int = DEFAULT_SEED,
    per_class_correct: int = PER_CLASS_CORRECT_DEFAULT,
    conf_threshold: float = HIGH_CONF_THRESHOLD,
) -> pd.DataFrame:
    """Select all both-wrong scans, all errors > conf_threshold, and seeded correct scans."""
    if per_class_correct < 1:
        raise ValueError("per_class_correct must be >= 1")
    aligned = load_aligned_bundle(bundle_dir)

    cnn_conf = np.max(aligned.cnn_probs, axis=1)
    hyb_conf = np.max(aligned.hybrid_probs, axis=1)
    cnn_ok = aligned.cnn_pred == aligned.y_true
    hyb_ok = aligned.hybrid_pred == aligned.y_true

    both_wrong = (~cnn_ok) & (~hyb_ok)
    high_conf_err = ((~cnn_ok) & (cnn_conf > conf_threshold)) | (
        (~hyb_ok) & (hyb_conf > conf_threshold)
    )
    both_correct = cnn_ok & hyb_ok

    rng = np.random.default_rng(seed)
    correct_sample = np.zeros(len(aligned.image_paths), dtype=bool)
    for cls_idx in range(len(aligned.classes)):
        eligible = np.flatnonzero(both_correct & (aligned.y_true == cls_idx))
        if len(eligible) < per_class_correct:
            raise ValueError(
                f"Class {aligned.classes[cls_idx]} has only {len(eligible)} "
                f"both-correct scans (< {per_class_correct})."
            )
        chosen = rng.choice(eligible, size=per_class_correct, replace=False)
        correct_sample[chosen] = True

    selected_indices = np.flatnonzero(both_wrong | high_conf_err | correct_sample)
    rows: list[dict[str, Any]] = []
    for idx in selected_indices:
        img_path = str(aligned.image_paths[idx])
        rows.append(
            {
                "image_path": img_path,
                "case_slug": case_slug_from_path(img_path),
                "true_class": aligned.classes[int(aligned.y_true[idx])],
                "cnn_pred": aligned.classes[int(aligned.cnn_pred[idx])],
                "cnn_confidence": float(cnn_conf[idx]),
                "cnn_correct": bool(cnn_ok[idx]),
                "hybrid_pred": aligned.classes[int(aligned.hybrid_pred[idx])],
                "hybrid_confidence": float(hyb_conf[idx]),
                "hybrid_correct": bool(hyb_ok[idx]),
                "in_both_wrong": bool(both_wrong[idx]),
                "in_high_conf_errors": bool(high_conf_err[idx]),
                "in_correct_sample": bool(correct_sample[idx]),
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values("image_path", kind="mergesort").reset_index(drop=True)


def compute_gradcam_heatmap(
    activations: np.ndarray,
    gradients: np.ndarray,
) -> np.ndarray:
    """Compute ReLU-weighted Grad-CAM heatmap normalized to [0, 1] from (H, W, C) arrays."""
    act = np.asarray(activations, dtype=np.float64)
    grad = np.asarray(gradients, dtype=np.float64)
    if act.ndim != 3 or act.shape != grad.shape:
        raise ValueError("activations and gradients must be 3D arrays of matching shape")

    weights = np.mean(grad, axis=(0, 1))
    cam = np.tensordot(act, weights, axes=([2], [0]))
    cam = np.maximum(cam, 0.0)
    max_val = float(np.max(cam))
    if max_val > 0.0:
        cam = cam / max_val
    return cam


def blend_heatmap_overlay(
    rgb_uint8: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.40,
) -> np.ndarray:
    """Blend a [0, 1] heatmap onto an RGB uint8 image using the jet colormap."""
    img = np.asarray(rgb_uint8, dtype=np.float64)
    hm = np.asarray(heatmap, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("rgb_uint8 must have shape (H, W, 3)")
    if hm.shape != img.shape[:2]:
        raise ValueError("heatmap spatial dimensions must match rgb_uint8")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must lie in [0, 1]")

    cmap = matplotlib.colormaps["jet"]
    colored_hm = cmap(np.clip(hm, 0.0, 1.0))[:, :, :3] * 255.0
    blended = (1.0 - alpha) * img + alpha * colored_hm
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def find_target_conv_layer_name(model: Any, keras: Any) -> str:
    """Read layer names from ``model`` and pick the last CNN feature map before pooling/Transformer."""
    pool_layers = [
        layer
        for layer in model.layers
        if isinstance(layer, keras.layers.GlobalAveragePooling2D)
    ]
    if pool_layers:
        # Both models apply GlobalAveragePooling2D directly to the final shared 14x14 CNN map
        # (before the Transformer token branch in the hybrid architecture).
        inbound = pool_layers[0].input
        history = getattr(inbound, "_keras_history", None)
        if history is not None and getattr(history, "operation", None) is not None:
            return str(history.operation.name)

    for layer in model.layers:
        if isinstance(
            layer,
            (
                keras.layers.GlobalAveragePooling2D,
                keras.layers.Reshape,
                keras.layers.MultiHeadAttention,
            ),
        ):
            break
        shape = getattr(layer.output, "shape", None)
        if shape is not None and len(shape) == 4 and not isinstance(
            layer,
            (
                keras.layers.InputLayer,
                keras.Sequential,
                keras.layers.Rescaling,
            ),
        ):
            last_name = str(layer.name)
    if "last_name" in locals():
        return last_name
    raise ValueError(f"Could not determine target convolutional layer for {model.name}")


def _resize_heatmap_bilinear(tf: Any, heatmap: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    tensor = tf.convert_to_tensor(heatmap[None, ..., None], dtype=tf.float32)
    resized = tf.image.resize(tensor, size, method="bilinear")
    return resized.numpy()[0, :, :, 0]


def _load_rgb_image_for_model(tf: Any, keras: Any, img_path: Path) -> np.ndarray:
    pil_img = keras.utils.load_img(img_path, color_mode="rgb")
    arr = keras.utils.img_to_array(pil_img)
    resized = tf.image.resize(arr, IMAGE_SIZE, method="bilinear").numpy()
    return np.clip(np.rint(resized), 0, 255).astype(np.uint8)


def _compute_model_overlays_for_cases(
    checkpoint_path: Path,
    dataset_dir: Path,
    cases_df: pd.DataFrame,
    model_key: str,
    overlays_subdir: Path,
) -> tuple[str, list[str]]:
    """Run Grad-CAM for one model over all cases and write individual overlay PNGs."""
    tf, keras = _import_tensorflow()
    overlays_subdir.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(checkpoint_path, compile=False)
    try:
        target_layer_name = find_target_conv_layer_name(model, keras)
        target_tensor = model.get_layer(target_layer_name).output
        final_dense = model.layers[-1]
        grad_model = keras.Model(
            inputs=model.inputs,
            outputs=[target_tensor, final_dense.input, model.output],
        )

        saved_rel_paths: list[str] = []
        pred_col = f"{model_key}_pred"

        for _, row in cases_df.iterrows():
            img_path = dataset_dir / str(row["image_path"])
            rgb_uint8 = _load_rgb_image_for_model(tf, keras, img_path)
            batch = tf.convert_to_tensor(rgb_uint8[None, ...].astype(np.float32))
            target_cls_idx = CLASSES.index(str(row[pred_col]))

            with tf.GradientTape() as tape:
                fmap, penult, _ = grad_model(batch, training=False)
                # Use pre-softmax logits so gradients do not vanish when softmax saturates near 1.0.
                logits = tf.linalg.matmul(penult, final_dense.kernel) + final_dense.bias
                score = logits[0, target_cls_idx]
            grads = tape.gradient(score, fmap)
            heatmap_small = compute_gradcam_heatmap(fmap[0].numpy(), grads[0].numpy())
            heatmap_full = _resize_heatmap_bilinear(tf, heatmap_small, IMAGE_SIZE)
            overlay = blend_heatmap_overlay(rgb_uint8, heatmap_full)

            out_png = overlays_subdir / f"{row['case_slug']}.png"
            plt.imsave(out_png, overlay)
            saved_rel_paths.append(f"overlays/{model_key}/{out_png.name}")

        return target_layer_name, saved_rel_paths
    finally:
        del model
        keras.backend.clear_session()


def build_contact_sheet(
    group_df: pd.DataFrame,
    gradcam_dir: Path,
    group_title: str,
    output_path: Path,
    ncols: int = 6,
    max_bytes: int = 3 * 1024 * 1024,
) -> Path:
    """Render one contact-sheet image pairing CNN (left) and Hybrid (right) overlays per scan."""
    if len(group_df) == 0:
        raise ValueError(f"Cannot build empty contact sheet for {group_title}")

    n_cases = len(group_df)
    nrows = int(np.ceil(n_cases / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 3.1, nrows * 2.15), squeeze=False
    )
    try:
        divider = np.full((IMAGE_SIZE[0], 4, 3), 255, dtype=np.uint8)

        for idx, (_, row) in enumerate(group_df.iterrows()):
            r_idx, c_idx = divmod(idx, ncols)
            ax = axes[r_idx][c_idx]
            cnn_img = plt.imread(gradcam_dir / str(row["cnn_overlay"]))
            hyb_img = plt.imread(gradcam_dir / str(row["hybrid_overlay"]))
            if cnn_img.dtype != np.uint8:
                cnn_img = np.clip(np.rint(cnn_img[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
            if hyb_img.dtype != np.uint8:
                hyb_img = np.clip(np.rint(hyb_img[:, :, :3] * 255.0), 0, 255).astype(np.uint8)

            paired = np.concatenate([cnn_img[:, :, :3], divider, hyb_img[:, :, :3]], axis=1)
            ax.imshow(paired)
            ax.set_xticks([])
            ax.set_yticks([])

            c_ok = bool(row["cnn_correct"])
            h_ok = bool(row["hybrid_correct"])
            color = (
                "#1b5e20"
                if (c_ok and h_ok)
                else ("#b71c1c" if (not c_ok and not h_ok) else "#e65100")
            )
            title = (
                f"T:{row['true_class']}\n"
                f"C:{row['cnn_pred']}({float(row['cnn_confidence']):.2f}) "
                f"H:{row['hybrid_pred']}({float(row['hybrid_confidence']):.2f})"
            )
            ax.set_title(title, fontsize=6.5, color=color, pad=2)

        for idx in range(n_cases, nrows * ncols):
            r_idx, c_idx = divmod(idx, ncols)
            axes[r_idx][c_idx].axis("off")

        fig.suptitle(
            f"{group_title} (n={n_cases} | Left: CNN, Right: Hybrid)\n"
            "Visual aid only — not proof of what the model sees",
            fontsize=11,
            y=1.002,
        )
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() in {".jpg", ".jpeg"}:
            for dpi, quality in ((150, 88), (130, 82), (110, 75), (90, 70), (75, 65)):
                fig.savefig(
                    output_path,
                    dpi=dpi,
                    bbox_inches="tight",
                    format="jpeg",
                    pil_kwargs={"quality": quality, "optimize": True},
                )
                if output_path.stat().st_size <= max_bytes:
                    break
        else:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def generate_gradcam_outputs(
    bundle_dir: Path,
    dataset_dir: Path,
    cnn_checkpoint: Path,
    hybrid_checkpoint: Path,
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    per_class_correct: int = PER_CLASS_CORRECT_DEFAULT,
    conf_threshold: float = HIGH_CONF_THRESHOLD,
) -> dict[str, Any]:
    """Generate Grad-CAM overlays, 3 group contact sheets, case CSV, and manifest JSON."""
    resolved_out = output_dir.resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    resolved_data = dataset_dir.resolve()

    cases_df = select_gradcam_cases(
        bundle_dir,
        seed=seed,
        per_class_correct=per_class_correct,
        conf_threshold=conf_threshold,
    )

    cnn_layer, cnn_overlays = _compute_model_overlays_for_cases(
        cnn_checkpoint,
        resolved_data,
        cases_df,
        "cnn",
        resolved_out / "overlays" / "cnn",
    )
    hyb_layer, hyb_overlays = _compute_model_overlays_for_cases(
        hybrid_checkpoint,
        resolved_data,
        cases_df,
        "hybrid",
        resolved_out / "overlays" / "hybrid",
    )

    cases_df["cnn_overlay"] = cnn_overlays
    cases_df["hybrid_overlay"] = hyb_overlays
    cases_csv = resolved_out / "cases.csv"
    cases_df.to_csv(cases_csv, index=False)

    groups = [
        (
            "both_wrong",
            "Both-Wrong Scans",
            cases_df[cases_df["in_both_wrong"]].reset_index(drop=True),
        ),
        (
            "high_conf_errors",
            f"Errors With Confidence > {conf_threshold}",
            cases_df[cases_df["in_high_conf_errors"]].reset_index(drop=True),
        ),
        (
            "correct_sample",
            f"Correctly Classified Sample ({per_class_correct}/class, seed={seed})",
            cases_df[cases_df["in_correct_sample"]]
            .sort_values(["true_class", "image_path"], kind="mergesort")
            .reset_index(drop=True),
        ),
    ]

    contact_sheets: dict[str, str] = {}
    group_counts: dict[str, int] = {}
    for g_key, g_title, g_df in groups:
        sheet_path = resolved_out / f"contact_sheet_{g_key}.jpg"
        build_contact_sheet(g_df, resolved_out, g_title, sheet_path)
        contact_sheets[g_key] = sheet_path.name
        group_counts[g_key] = int(len(g_df))

    manifest = {
        "bundle_dir": bundle_dir.resolve().name,
        "seed": int(seed),
        "per_class_correct": int(per_class_correct),
        "conf_threshold": float(conf_threshold),
        "target_layers": {
            "cnn": {
                "layer_name": cnn_layer,
                "rationale": "Last convolutional activation feeding GlobalAveragePooling2D.",
            },
            "hybrid": {
                "layer_name": hyb_layer,
                "rationale": (
                    "Last shared stage-4 convolutional activation feeding GlobalAveragePooling2D "
                    "before the spatial_context + Transformer branch."
                ),
            },
        },
        "case_count": int(len(cases_df)),
        "cnn_overlay_count": int(len(cnn_overlays)),
        "hybrid_overlay_count": int(len(hyb_overlays)),
        "group_counts": group_counts,
        "cases_csv": "cases.csv",
        "contact_sheets": contact_sheets,
        "caveat": "Heat maps are a visual aid only, not proof of what the model sees.",
    }
    manifest_path = resolved_out / "gradcam_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest
