"""CLI entry point — Click-based command-line interface."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import click
import yaml

from src.database.db import Database
from src.pipeline import DetectionPipeline
from src.utils.reporting import format_json, format_text


def _resolve_config(ctx_config: str | None) -> Path:
    if ctx_config:
        return Path(ctx_config)
    # Walk up from CWD looking for config.yaml
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        candidate = parent / "config.yaml"
        if candidate.exists():
            return candidate
    return cwd / "config.yaml"


def _load_cfg(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


@click.group()
@click.option("--config", "config_path", default=None, help="Path to config.yaml")
@click.pass_context
def main(ctx: click.Context, config_path: str | None) -> None:
    """Celebrity deepfake detection — 3-layer pipeline."""
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = _resolve_config(config_path)


# ── detect ───────────────────────────────────────────────────────


@main.command()
@click.argument("image", type=click.Path(exists=True))
@click.option(
    "--layers",
    default="1,2,3",
    help="Comma-separated layer numbers to run (e.g. '1,2')",
)
@click.option(
    "--output",
    "output_fmt",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format",
)
@click.pass_context
def detect(ctx: click.Context, image: str, layers: str, output_fmt: str) -> None:
    """Run deepfake detection on IMAGE."""
    layer_set = {int(x.strip()) for x in layers.split(",") if x.strip()}
    config_path = ctx.obj["config_path"]

    cfg = _load_cfg(config_path)
    db_path = cfg.get("database", {}).get("path", "deepfake_detector.db")

    with DetectionPipeline(config_path=config_path, db_path=db_path, layers=layer_set) as pipe:
        report = pipe.analyse(image)

    if output_fmt == "json":
        click.echo(format_json(report))
    else:
        click.echo(format_text(report))


# ── enroll ───────────────────────────────────────────────────────


@main.command()
@click.argument("name")
@click.argument("images", nargs=-1, required=True, type=click.Path(exists=True))
@click.pass_context
def enroll(ctx: click.Context, name: str, images: tuple[str, ...]) -> None:
    """Enroll a celebrity from one or more reference images."""
    from src.layer1_identity.enrollment import enroll_celebrity

    config_path = ctx.obj["config_path"]
    cfg = _load_cfg(config_path)
    db_path = cfg.get("database", {}).get("path", "deepfake_detector.db")
    l1_cfg = cfg.get("layer1_identity", {})

    with Database(db_path) as db:
        result = enroll_celebrity(
            name,
            list(images),
            db,
            model_name=l1_cfg.get("model_name", "buffalo_l"),
            det_size=tuple(l1_cfg.get("det_size", [640, 640])),
        )
    click.echo(
        f"Enrolled '{result['name']}' from {result['num_images']} image(s) "
        f"(embedding dim={result['embedding_dim']}, id={result['db_id']})"
    )


# ── enroll-camera ────────────────────────────────────────────────


@main.command("enroll-camera")
@click.argument("camera_name")
@click.argument("images", nargs=-1, required=True, type=click.Path(exists=True))
@click.pass_context
def enroll_camera(ctx: click.Context, camera_name: str, images: tuple[str, ...]) -> None:
    """Enroll a camera PRNU fingerprint from flat-field reference images."""
    import cv2
    import numpy as np

    from src.layer3_prnu.prnu_extractor import extract_prnu
    from src.utils.image_utils import load_image

    config_path = ctx.obj["config_path"]
    cfg = _load_cfg(config_path)
    db_path = cfg.get("database", {}).get("path", "deepfake_detector.db")
    l3_cfg = cfg.get("layer3_prnu", {})

    fingerprints: list[np.ndarray] = []
    for img_path in images:
        img = load_image(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
        fp = extract_prnu(
            gray,
            wavelet=l3_cfg.get("wavelet", "db4"),
            levels=l3_cfg.get("levels", 4),
        )
        fingerprints.append(fp)

    # Average all fingerprints (they must be the same resolution)
    avg_fp = np.mean(np.stack(fingerprints), axis=0)

    with Database(db_path) as db:
        db_id = db.add_camera(camera_name, avg_fp)

    click.echo(
        f"Enrolled camera '{camera_name}' from {len(images)} image(s) "
        f"(fingerprint shape={avg_fp.shape}, id={db_id})"
    )


# ── remove-celebrity ──────────────────────────────────────────────


@main.command("remove-celebrity")
@click.argument("name")
@click.pass_context
def remove_celebrity(ctx: click.Context, name: str) -> None:
    """Remove an enrolled celebrity by name."""
    config_path = ctx.obj["config_path"]
    cfg = _load_cfg(config_path)
    db_path = cfg.get("database", {}).get("path", "deepfake_detector.db")

    with Database(db_path) as db:
        deleted = db.delete_celebrity(name)

    if deleted:
        click.echo(f"Removed '{name}' ({deleted} record(s) deleted).")
    else:
        click.echo(f"No celebrity named '{name}' found.")


# ── list-celebrities ─────────────────────────────────────────────


@main.command("list-celebrities")
@click.pass_context
def list_celebrities(ctx: click.Context) -> None:
    """List all enrolled celebrities."""
    config_path = ctx.obj["config_path"]
    cfg = _load_cfg(config_path)
    db_path = cfg.get("database", {}).get("path", "deepfake_detector.db")

    with Database(db_path) as db:
        celebs = db.get_all_celebrities()

    if not celebs:
        click.echo("No celebrities enrolled yet.")
        return

    click.echo(f"{'ID':<6} {'Name':<30} {'Embedding dim':<15}")
    click.echo("─" * 51)
    for c in celebs:
        click.echo(f"{c['id']:<6} {c['name']:<30} {c['embedding'].shape[0]:<15}")


# ── list-cameras ─────────────────────────────────────────────────


@main.command("list-cameras")
@click.pass_context
def list_cameras(ctx: click.Context) -> None:
    """List all enrolled camera fingerprints."""
    config_path = ctx.obj["config_path"]
    cfg = _load_cfg(config_path)
    db_path = cfg.get("database", {}).get("path", "deepfake_detector.db")

    with Database(db_path) as db:
        cams = db.get_all_cameras()

    if not cams:
        click.echo("No cameras enrolled yet.")
        return

    click.echo(f"{'ID':<6} {'Camera':<30} {'Fingerprint shape':<20}")
    click.echo("─" * 56)
    for c in cams:
        click.echo(f"{c['id']:<6} {c['camera_name']:<30} {str(c['fingerprint'].shape):<20}")

if __name__ == "__main__":
    main()
