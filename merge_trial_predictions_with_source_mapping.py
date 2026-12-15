"""Add original trial and condition information to test prediction workbooks.

The test workbook uses ``TrialIndex`` for the sequential epoch number inside a
phase ``.set`` file.  This script joins it to ``ExportEpochIndex`` in the
consolidated phase-dataset mapping workbook and adds ``SourceTrialIndex`` and
condition information.

Example
-------
python merge_trial_predictions_with_source_mapping.py \
    --prediction-file EEGNet_segment_trial_predictions.xlsx \
    --task walk --condition-combination all --phase fix
"""

from __future__ import annotations

import argparse
import re
from copy import copy
from pathlib import Path

import pandas as pd


DEFAULT_MAPPING = Path(
    r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/Phase_Datasets_Bandpass_14_Author_Epoch_Matched_Trial_Mapping.xlsx"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge test segment/trial predictions with the original source "
            "trial number and experimental condition."
        )
    )
    prediction_group = parser.add_mutually_exclusive_group(required=True)
    prediction_group.add_argument(
        "--prediction-file", type=Path, help="Process one prediction workbook"
    )
    prediction_group.add_argument(
        "--prediction-root",
        type=Path,
        help=(
            "Process every *_segment_trial_predictions.xlsx below this folder. "
            "Task, condition combination, and phase are inferred from the path."
        ),
    )
    parser.add_argument("--mapping-file", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--task", help="For example: walk or dance")
    parser.add_argument(
        "--condition-combination",
        help="For example: all, natural, confident, sad, solo, duo, or shake",
    )
    parser.add_argument("--phase", help="For example: fix, ins, or exe")
    parser.add_argument(
        "--class-folder",
        default=None,
        help=(
            "Optional phase-dataset class folder filter. Normally unnecessary "
            "because mirrored folders are verified and collapsed."
        ),
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Default: <prediction filename>_with_source_trials.xlsx",
    )
    return parser.parse_args()


def infer_context_from_path(path: Path) -> tuple[str, str, str]:
    """Infer task/combination/phase from a .../<task>/<combination>/<phase>/... path."""
    parts = [part.strip().lower() for part in path.parts]
    tasks = {"walk", "dance"}
    phases = {"fix", "ins", "exe", "fixation", "instruction", "execution"}
    phase_alias = {
        "fixation": "fix",
        "instruction": "ins",
        "execution": "exe",
    }
    candidates = []
    for index in range(len(parts) - 2):
        if parts[index] in tasks and parts[index + 2] in phases:
            candidates.append(
                (
                    parts[index],
                    parts[index + 1],
                    phase_alias.get(parts[index + 2], parts[index + 2]),
                )
            )
    if not candidates:
        raise ValueError(
            "Cannot infer task/condition-combination/phase from path. Expected "
            "a path segment such as walk/all/fix or dance/all/ins: "
            f"{path}"
        )
    if len(set(candidates)) != 1:
        raise ValueError(f"Ambiguous dataset context in path {path}: {candidates}")
    return candidates[0]


def normalize_subject(value: object) -> str:
    text = str(value).strip().upper()
    match = re.fullmatch(r"([A-Z]+)0*(\d+)", text)
    if not match:
        return text
    return f"{match.group(1)}{int(match.group(2)):02d}"


def normalize_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def condition_from_event(event_name: object) -> str:
    text = str(event_name).strip()
    return text.split("_", 1)[1] if "_" in text else text


def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def prepare_mapping(
    args: argparse.Namespace,
    mapping: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    if mapping is None:
        mapping = pd.read_excel(args.mapping_file, sheet_name="Trial Mapping")
    require_columns(
        mapping,
        {
            "Subject",
            "Task",
            "ConditionCombination",
            "Phase",
            "ClassFolder",
            "ExportEpochIndex",
            "SourceTrialIndex",
            "EventName",
            "SourceSet",
            "SetFile",
        },
        "Trial Mapping sheet",
    )

    selected = mapping.loc[
        (normalize_text(mapping["Task"]) == args.task.strip().lower())
        & (
            normalize_text(mapping["ConditionCombination"])
            == args.condition_combination.strip().lower()
        )
        & (normalize_text(mapping["Phase"]) == args.phase.strip().lower())
    ].copy()
    if args.class_folder:
        selected = selected.loc[
            normalize_text(selected["ClassFolder"])
            == args.class_folder.strip().lower()
        ].copy()
    if selected.empty:
        raise ValueError(
            "No mapping rows matched task="
            f"{args.task!r}, condition-combination={args.condition_combination!r}, "
            f"phase={args.phase!r}, class-folder={args.class_folder!r}."
        )

    selected["SubjectKey"] = selected["Subject"].map(normalize_subject)
    selected["ExportEpochIndex"] = pd.to_numeric(
        selected["ExportEpochIndex"], errors="raise"
    ).astype(int)
    selected["SourceTrialIndex"] = pd.to_numeric(
        selected["SourceTrialIndex"], errors="raise"
    ).astype(int)
    selected["Condition"] = selected["EventName"].map(condition_from_event)

    keys = ["SubjectKey", "ExportEpochIndex"]
    identity_columns = [
        "SourceTrialIndex",
        "EventName",
        "Task",
        "ConditionCombination",
        "Phase",
        "SourceSet",
    ]
    conflicts = (
        selected.groupby(keys, dropna=False)[identity_columns]
        .nunique(dropna=False)
        .gt(1)
        .any(axis=1)
    )
    if conflicts.any():
        examples = conflicts[conflicts].index.tolist()[:10]
        raise ValueError(
            "Conflicting mapping rows exist for Subject + ExportEpochIndex. "
            f"Examples: {examples}"
        )

    mirror_rows = len(selected)
    selected["AvailableClassFolders"] = selected.groupby(keys)[
        "ClassFolder"
    ].transform(lambda values: "|".join(sorted(set(map(str, values)))))
    selected["AvailableSetFiles"] = selected.groupby(keys)["SetFile"].transform(
        lambda values: "|".join(sorted(set(map(str, values))))
    )
    collapsed = selected.drop_duplicates(keys, keep="first").copy()
    collapsed = collapsed[
        keys
        + [
            "SourceTrialIndex",
            "EventName",
            "Condition",
            "Task",
            "ConditionCombination",
            "Phase",
            "AvailableClassFolders",
            "SourceSet",
            "AvailableSetFiles",
        ]
    ]
    stats = {
        "FilteredMappingRowsIncludingMirrors": mirror_rows,
        "UniqueMappingRows": len(collapsed),
    }
    return collapsed, stats


def merge_sheet(
    frame: pd.DataFrame,
    mapping: pd.DataFrame,
    sheet_name: str,
) -> tuple[pd.DataFrame, int]:
    require_columns(frame, {"Subject", "TrialIndex"}, sheet_name)
    result = frame.copy()
    result["SubjectKey"] = result["Subject"].map(normalize_subject)
    result["TrialIndex"] = pd.to_numeric(result["TrialIndex"], errors="raise").astype(int)
    result = result.merge(
        mapping,
        how="left",
        left_on=["SubjectKey", "TrialIndex"],
        right_on=["SubjectKey", "ExportEpochIndex"],
        validate="many_to_one",
        indicator="MappingStatus",
    )
    result["MappingStatus"] = result["MappingStatus"].map(
        {"both": "Matched", "left_only": "Unmatched", "right_only": "Unused"}
    )
    unmatched = int((result["MappingStatus"] != "Matched").sum())
    result = result.drop(columns=["SubjectKey"])

    original_columns = list(frame.columns)
    insert_after = original_columns.index("TrialIndex") + 1
    added_columns = [
        "ExportEpochIndex",
        "SourceTrialIndex",
        "EventName",
        "Condition",
        "Task",
        "ConditionCombination",
        "Phase",
        "AvailableClassFolders",
        "SourceSet",
        "AvailableSetFiles",
        "MappingStatus",
    ]
    ordered = (
        original_columns[:insert_after]
        + added_columns
        + original_columns[insert_after:]
    )
    return result[ordered], unmatched


def process_prediction_file(
    args: argparse.Namespace,
    mapping_source: pd.DataFrame,
) -> tuple[Path, pd.DataFrame]:
    output_file = args.output_file or args.prediction_file.with_name(
        f"{args.prediction_file.stem}_with_source_trials.xlsx"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)

    mapping, mapping_stats = prepare_mapping(args, mapping_source)
    workbook = pd.ExcelFile(args.prediction_file)
    required_sheets = {"Segment_Predictions", "Trial_Predictions"}
    missing_sheets = sorted(required_sheets - set(workbook.sheet_names))
    if missing_sheets:
        raise ValueError(f"Prediction workbook is missing sheets: {missing_sheets}")

    output_sheets: dict[str, pd.DataFrame] = {}
    audit_rows = []
    for sheet_name in workbook.sheet_names:
        frame = pd.read_excel(args.prediction_file, sheet_name=sheet_name)
        if sheet_name in required_sheets:
            merged, unmatched = merge_sheet(frame, mapping, sheet_name)
            output_sheets[sheet_name] = merged
            audit_rows.append(
                {
                    "Sheet": sheet_name,
                    "InputRows": len(frame),
                    "OutputRows": len(merged),
                    "MatchedRows": len(merged) - unmatched,
                    "UnmatchedRows": unmatched,
                }
            )
        else:
            output_sheets[sheet_name] = frame

    audit = pd.DataFrame(audit_rows)
    audit["Task"] = args.task
    audit["ConditionCombination"] = args.condition_combination
    audit["Phase"] = args.phase
    audit["ClassFolderFilter"] = args.class_folder or "All mirrored folders collapsed"
    audit["FilteredMappingRowsIncludingMirrors"] = mapping_stats[
        "FilteredMappingRowsIncludingMirrors"
    ]
    audit["UniqueMappingRows"] = mapping_stats["UniqueMappingRows"]

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        for sheet_name, frame in output_sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
        audit.to_excel(writer, sheet_name="Mapping_Audit", index=False)

        for worksheet in writer.book.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for cell in worksheet[1]:
                header_font = copy(cell.font)
                header_font.bold = True
                header_font.color = "FFFFFF"
                cell.font = header_font
                header_fill = copy(cell.fill)
                header_fill.fill_type = "solid"
                header_fill.fgColor.rgb = "1F4E78"
                cell.fill = header_fill
            for column_cells in worksheet.columns:
                letter = column_cells[0].column_letter
                max_length = max(
                    len(str(cell.value)) if cell.value is not None else 0
                    for cell in column_cells[: min(len(column_cells), 500)]
                )
                worksheet.column_dimensions[letter].width = min(max(max_length + 2, 11), 50)

    total_unmatched = int(audit["UnmatchedRows"].sum())
    print(f"Output: {output_file}")
    print(audit.to_string(index=False))
    if total_unmatched:
        print(
            f"WARNING: {total_unmatched} prediction row(s) were unmatched. "
            "Check task, condition-combination, phase, and dataset version."
        )
    else:
        print("All segment and trial prediction rows matched successfully.")
    return output_file, audit


def main() -> None:
    args = parse_args()
    if not args.mapping_file.is_file():
        raise FileNotFoundError(args.mapping_file)
    if args.output_file and args.prediction_root:
        raise ValueError("--output-file can only be used with --prediction-file")

    mapping_source = pd.read_excel(args.mapping_file, sheet_name="Trial Mapping")
    batch_rows = []

    if args.prediction_file:
        if not args.prediction_file.is_file():
            raise FileNotFoundError(args.prediction_file)
        if not all([args.task, args.condition_combination, args.phase]):
            try:
                inferred = infer_context_from_path(args.prediction_file)
            except ValueError:
                raise ValueError(
                    "Single-file mode requires --task, --condition-combination, "
                    "and --phase when they cannot be inferred from the path."
                )
            args.task = args.task or inferred[0]
            args.condition_combination = args.condition_combination or inferred[1]
            args.phase = args.phase or inferred[2]
        process_prediction_file(args, mapping_source)
        return

    if not args.prediction_root.is_dir():
        raise NotADirectoryError(args.prediction_root)
    prediction_files = sorted(
        path
        for path in args.prediction_root.rglob("*_segment_trial_predictions.xlsx")
        if not path.name.endswith("_with_source_trials.xlsx")
    )
    if not prediction_files:
        raise FileNotFoundError(
            f"No *_segment_trial_predictions.xlsx files found under {args.prediction_root}"
        )

    for prediction_file in prediction_files:
        row = {"PredictionFile": str(prediction_file)}
        try:
            task, combination, phase = infer_context_from_path(prediction_file)
            context = argparse.Namespace(**vars(args))
            context.prediction_file = prediction_file
            context.output_file = None
            context.task = task
            context.condition_combination = combination
            context.phase = phase
            output_file, audit = process_prediction_file(context, mapping_source)
            row.update(
                {
                    "Task": task,
                    "ConditionCombination": combination,
                    "Phase": phase,
                    "OutputFile": str(output_file),
                    "SegmentRows": int(
                        audit.loc[audit["Sheet"] == "Segment_Predictions", "OutputRows"].sum()
                    ),
                    "TrialRows": int(
                        audit.loc[audit["Sheet"] == "Trial_Predictions", "OutputRows"].sum()
                    ),
                    "UnmatchedRows": int(audit["UnmatchedRows"].sum()),
                    "Status": "OK",
                    "Message": "",
                }
            )
        except Exception as exc:
            row.update(
                {
                    "Task": "",
                    "ConditionCombination": "",
                    "Phase": "",
                    "OutputFile": "",
                    "SegmentRows": 0,
                    "TrialRows": 0,
                    "UnmatchedRows": 0,
                    "Status": "ERROR",
                    "Message": str(exc),
                }
            )
            print(f"ERROR: {prediction_file}: {exc}")
        batch_rows.append(row)

    batch_summary = pd.DataFrame(batch_rows)
    summary_path = args.prediction_root / "trial_mapping_batch_summary.xlsx"
    with pd.ExcelWriter(summary_path, engine="openpyxl") as writer:
        batch_summary.to_excel(writer, sheet_name="Batch_Summary", index=False)
        worksheet = writer.book["Batch_Summary"]
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

    print(f"Batch summary: {summary_path}")
    print(
        f"Completed={int((batch_summary['Status'] == 'OK').sum())}, "
        f"Errors={int((batch_summary['Status'] == 'ERROR').sum())}, "
        f"UnmatchedRows={int(batch_summary['UnmatchedRows'].sum())}"
    )


if __name__ == "__main__":
    main()
