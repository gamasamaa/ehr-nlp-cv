"""`phantom` — the project's entry point.

    phantom cohort build --source demo
    phantom cohort split
    phantom embed reports --encoder random_text
    phantom check leakage

Everything the pipeline does is reachable from here. Notebooks call into this
package; nothing important lives in a notebook.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from phantom.config import EMBEDDINGS_DIR, INTERIM_DIR, cohort_config, data_paths, encoder_config

app = typer.Typer(add_completion=False, help=__doc__)
cohort_app = typer.Typer(help="Build and split the study cohort.")
embed_app = typer.Typer(help="Compute and cache embeddings.")
check_app = typer.Typer(help="Sanity checks that should fail loudly.")
app.add_typer(cohort_app, name="cohort")
app.add_typer(embed_app, name="embed")
app.add_typer(check_app, name="check")

console = Console()


def _render(df: pd.DataFrame, title: str) -> None:
    table = Table(title=title, header_style="bold")
    for col in df.columns:
        table.add_column(str(col))
    for row in df.itertuples(index=False):
        table.add_row(*[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row])
    console.print(table)


@cohort_app.command("build")
def cohort_build(
    source: str = typer.Option("demo", help="'demo' (open) or 'full' (credentialed)."),
    out_dir: Path = typer.Option(INTERIM_DIR, help="Where cohort.parquet lands."),
) -> None:
    """Assemble the cohort and report the M2 GO/NO-GO numbers."""
    from phantom.cohort.build import build_cohort, save_cohort
    from phantom.cohort.labels import label_summary

    cohort, attrition = build_cohort(source=source)
    path = save_cohort(cohort, attrition, out_dir)

    _render(attrition, f"Attrition — {source}")
    summary = label_summary(cohort)

    console.print()
    console.print(
        f"[bold]{summary['n_admissions']} admissions, "
        f"{summary['n_events']} events "
        f"({summary['event_rate']:.1%})[/bold]  "
        f"across {summary['n_patients']} patients"
    )
    if summary["event_types"]:
        breakdown = ", ".join(f"{k}: {v}" for k, v in sorted(summary["event_types"].items()))
        console.print(f"  first event: {breakdown}")
    console.print(f"\n[bold]M2 decision:[/bold] {summary['decision']}")
    console.print(f"\nwrote {path}")

    if source == "demo":
        console.print(
            "\n[yellow]Demo release.[/yellow] These counts size the *code path*, not the "
            "study — 100 patients cannot power an ablation. The GO/NO-GO decision is "
            "made on the full release."
        )


@cohort_app.command("split")
def cohort_split(
    cohort_path: Path = typer.Option(INTERIM_DIR / "cohort.parquet"),
) -> None:
    """Assign and freeze the patient-level train/val/test split."""
    from phantom.cohort.splits import assert_no_patient_overlap, assign_splits, split_summary

    config = cohort_config()["split"]
    cohort = pd.read_parquet(cohort_path)
    cohort["split"] = assign_splits(
        cohort,
        fractions=tuple(config["fractions"]),
        seed=config["seed"],
        strategy=config["strategy"],
        stratify_on=config.get("stratify_on"),
    )
    assert_no_patient_overlap(cohort)
    cohort.to_parquet(cohort_path, index=False)

    _render(split_summary(cohort).reset_index(), "Split")
    console.print(
        "\n[bold]The test set is touched once.[/bold] All development happens on val."
    )


@embed_app.command("reports")
def embed_reports_cmd(
    encoder: str = typer.Option(None, help="Key from config/encoders.yaml."),
    source: str = typer.Option("demo"),
    out_dir: Path = typer.Option(EMBEDDINGS_DIR),
    limit: int = typer.Option(0, help="Encode only the first N reports (smoke test)."),
) -> None:
    """Embed radiology reports. Defaults to the null encoder."""
    from phantom.encoders.base import get_encoder
    from phantom.features.text import embed_reports, load_openi_reports, save_embeddings

    config = encoder_config()
    key = encoder or config["default_text"]
    enc = get_encoder(key, config)

    reports = load_openi_reports(data_paths(source))
    if limit:
        reports = reports.head(limit)

    embeddings = embed_reports(reports, enc)
    path = save_embeddings(embeddings, reports[["report_id"]], out_dir, enc.name)

    console.print(f"encoded {len(reports)} reports with [bold]{enc.name}[/bold] -> {path}")
    console.print(f"shape {embeddings.shape}, dtype {embeddings.dtype}")
    if key.startswith("random"):
        console.print(
            "\n[yellow]Null encoder.[/yellow] Any arm built on these embeddings must "
            "match the structured baseline within noise. If it beats it, there is a leak."
        )


@check_app.command("data")
def check_data(source: str = typer.Option("demo")) -> None:
    """Verify every expected input file is where the config says it is."""
    paths = data_paths(source)
    rows = []
    for label, path in [
        ("hosp", paths.hosp),
        ("icu", paths.icu),
        ("ed", paths.ed),
        ("openi", paths.openi),
    ]:
        exists = path is not None and path.exists()
        n = len(list(path.glob("*"))) if exists else 0
        rows.append({"dataset": label, "path": str(path), "present": exists, "entries": n})
    _render(pd.DataFrame(rows), f"Data availability — {source}")

    if not paths.has_cxr_linkage:
        console.print(
            "\n[yellow]No MIMIC-CXR metadata.[/yellow] `inclusion.require_cxr` must stay "
            "false until the credentialed release is in place (roadmap R1)."
        )


@check_app.command("leakage")
def check_leakage(
    cohort_path: Path = typer.Option(INTERIM_DIR / "cohort.parquet"),
) -> None:
    """Assert no cohort row carries an event at or before its landmark."""
    cohort = pd.read_parquet(cohort_path)
    problems = []

    positives = cohort[cohort["label"] == 1]
    if (positives["event_time"] <= positives["admittime"]).any():
        problems.append("an outcome event is timestamped at or before its landmark")
    if cohort["subject_id"].duplicated().any() and cohort_config()["inclusion"][
        "one_admission_per_patient"
    ]:
        problems.append("a patient appears more than once despite one_admission_per_patient")
    horizon = cohort_config()["outcome"]["horizon_hours"]
    if (positives["hours_to_event"] > horizon).any():
        problems.append(f"an event falls outside the {horizon}h horizon but is labelled positive")

    if problems:
        for p in problems:
            console.print(f"[red]FAIL[/red] {p}")
        raise typer.Exit(code=1)
    console.print(f"[green]OK[/green] {len(cohort)} rows, no leakage signature found")


@app.command("config")
def show_config() -> None:
    """Print the frozen cohort contract."""
    console.print_json(json.dumps(cohort_config(), default=str))


if __name__ == "__main__":
    app()
