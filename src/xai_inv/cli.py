from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from xai_inv import data
from xai_inv.config import load_config
from xai_inv.explanations import explain_texts, timing_summary
from xai_inv.metrics import compute_metrics
from xai_inv.plots import create_plots
from xai_inv.quality import apply_filters
from xai_inv.report import create_report
from xai_inv.results import write_results
from xai_inv.review import export_filter_audit_sample, export_review_sample, summarize_review
from xai_inv.tracking import log_results
from xai_inv.transforms import transform_texts

app = typer.Typer(help="XAI explanation invariance under meaning-preserving text transformations.")

ConfigOption = Annotated[
    Path, typer.Option("--config", "-c", help="Path to the experiment YAML config.")
]
DEFAULT_CONFIG = Path("configs/small.yaml")

STAGES = ["prepare", "transform", "filter", "explain", "metrics", "report"]


def _not_implemented(stage: str, config: Path) -> None:
    cfg = load_config(config)
    typer.echo(f"[{cfg.name}] stage '{stage}' is not implemented yet.")


@app.command()
def prepare(config: ConfigOption = DEFAULT_CONFIG) -> None:
    cfg = load_config(config)
    out_path = data.prepare(cfg)
    typer.echo(f"[{cfg.name}] texts written to {out_path}")


@app.command()
def transform(config: ConfigOption = DEFAULT_CONFIG) -> None:
    cfg = load_config(config)
    out_path = transform_texts(cfg)
    typer.echo(f"[{cfg.name}] transformed pairs written to {out_path}")


@app.command(name="filter")
def filter_pairs(config: ConfigOption = DEFAULT_CONFIG) -> None:
    cfg = load_config(config)
    out_path = apply_filters(cfg)
    typer.echo(f"[{cfg.name}] filtered pairs written to {out_path}")


@app.command()
def review(
    config: ConfigOption = DEFAULT_CONFIG,
    force: Annotated[bool, typer.Option(help="Overwrite an existing review file.")] = False,
) -> None:
    cfg = load_config(config)
    out_path = export_review_sample(cfg, force=force)
    typer.echo(f"[{cfg.name}] pairs for manual review written to {out_path}")


@app.command(name="filter-audit-review")
def filter_audit_review(
    config: ConfigOption = DEFAULT_CONFIG,
    n_per_stratum: Annotated[int, typer.Option(min=1)] = 5,
    force: Annotated[bool, typer.Option(help="Overwrite existing audit files.")] = False,
) -> None:
    cfg = load_config(config)
    review_path, key_path = export_filter_audit_sample(cfg, n_per_stratum, force=force)
    typer.echo(f"[{cfg.name}] blind audit review written to {review_path}")
    typer.echo(f"[{cfg.name}] audit key written to {key_path}")


@app.command(name="review-summary")
def review_summary(config: ConfigOption = DEFAULT_CONFIG) -> None:
    cfg = load_config(config)
    out_path = summarize_review(cfg)
    typer.echo(f"[{cfg.name}] review summary written to {out_path}")


@app.command()
def explain(config: ConfigOption = DEFAULT_CONFIG) -> None:
    cfg = load_config(config)
    out_path = explain_texts(cfg)
    typer.echo(f"[{cfg.name}] explanations written to {out_path}")
    summary = timing_summary(pd.read_parquet(out_path))
    typer.echo(f"[{cfg.name}] seconds per explanation:\n{summary.round(2).to_string(index=False)}")


@app.command()
def metrics(config: ConfigOption = DEFAULT_CONFIG) -> None:
    cfg = load_config(config)
    out_path = compute_metrics(cfg)
    typer.echo(f"[{cfg.name}] metrics written to {out_path}")
    out_path = write_results(cfg)
    typer.echo(f"[{cfg.name}] aggregated results written to {out_path}")


@app.command()
def report(config: ConfigOption = DEFAULT_CONFIG) -> None:
    cfg = load_config(config)
    out_path = create_report(cfg)
    typer.echo(f"[{cfg.name}] report written to {out_path}")
    if log_results(cfg):
        typer.echo(f"[{cfg.name}] results logged to W&B project {cfg.wandb.project}")


@app.command()
def plots(config: ConfigOption = DEFAULT_CONFIG) -> None:
    cfg = load_config(config)
    out_path = create_plots(cfg)
    typer.echo(f"[{cfg.name}] plots written to {out_path}")


@app.command()
def run(config: ConfigOption = DEFAULT_CONFIG) -> None:
    prepare(config)
    transform(config)
    filter_pairs(config)
    explain(config)
    metrics(config)
    report(config)


if __name__ == "__main__":
    app()
