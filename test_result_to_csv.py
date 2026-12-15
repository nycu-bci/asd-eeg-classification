#!/usr/bin/env python3
"""Parse test_result.txt files and build per-experiment and subgroup reports."""

import os
import re
import pandas as pd


# =========================================================
# Configuration
# =========================================================

BASE_DIR = (
    "/mnt/home/2024/poshiang/ASD_v0/DeepLearning/"
    "checkpoints_results_author_15"
)

root_dirs = {
    "walk/fix": os.path.join(
        BASE_DIR, "walk/all/fix/rptFalse_xAIgrad_target1_globalZ_CW/15"
    ),
    "walk/ins": os.path.join(
        BASE_DIR, "walk/all/ins/rptFalse_xAIgrad_target1_globalZ_CW/15"
    ),
    "walk/exe": os.path.join(
        BASE_DIR, "walk/all/exe/rptFalse_xAIgrad_target1_globalZ_CW/15"
    ),
    "dance/fix": os.path.join(
        BASE_DIR, "dance/all/fix/rptFalse_xAIgrad_target1_globalZ_CW/15"
    ),
    "dance/ins": os.path.join(
        BASE_DIR, "dance/all/ins/rptFalse_xAIgrad_target1_globalZ_CW/15"
    ),
    "dance/exe": os.path.join(
        BASE_DIR, "dance/all/exe/rptFalse_xAIgrad_target1_globalZ_CW/15"
    ),
}

combined_output_dir = os.path.join(BASE_DIR, "combined_results")
os.makedirs(combined_output_dir, exist_ok=True)

combined_detailed_xlsx = os.path.join(
    combined_output_dir,
    "combined_subject_detailed_results.xlsx",
)
combined_model_summary_xlsx = os.path.join(
    combined_output_dir,
    "combined_model_summary.xlsx",
)


# =========================================================
# Parse test_result.txt
# =========================================================

def parse_test_results(root_path):
    """Read every test_result.txt below root_path."""
    all_data = []

    for subdir, _dirs, files in os.walk(root_path):
        if "test_result.txt" not in files:
            continue

        file_path = os.path.join(subdir, "test_result.txt")
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

        model_blocks = re.split(
            r"🚀 --- (.*?) Final Report ---",
            content,
        )

        for index in range(1, len(model_blocks), 2):
            model_name = model_blocks[index].strip()
            block_content = model_blocks[index + 1]

            pattern = (
                r"Subject:\s*(\w+)\s*\|\s*"
                r"True:\s*(\d+)\s*\|\s*"
                r"Pred:\s*(\d+)\s*\|\s*"
                r"Correct:\s*(\w+)\s*\|\s*"
                r"Seg-Acc:\s*([\d.]+)%\s*\|\s*"
                r"Consensus:\s*([\d.]+)%"
            )

            for match in re.findall(pattern, block_content):
                (
                    subject,
                    true_label,
                    predicted_label,
                    correct,
                    segment_accuracy,
                    _consensus,
                ) = match

                all_data.append(
                    {
                        "Model": model_name,
                        "Subject": subject,
                        "Class": int(true_label),
                        "Pred": int(predicted_label),
                        "Correct": correct == "True",
                        "Seg_Acc (%)": round(float(segment_accuracy), 1),
                    }
                )

    return pd.DataFrame(all_data)


# =========================================================
# Process one experiment folder
# =========================================================

def process_experiment(root_dir):
    detailed_csv = os.path.join(root_dir, "subject_detailed_results.csv")
    class_summary_csv = os.path.join(root_dir, "model_class_summary.csv")
    overall_summary_csv = os.path.join(root_dir, "model_overall_summary.csv")

    detailed = parse_test_results(root_dir)
    if detailed.empty:
        print(f"❌ No data found: {root_dir}")
        return None, None, None

    detailed["Sub_Acc (%)"] = detailed["Correct"].astype(float) * 100
    detailed[["Sub_Acc (%)", "Seg_Acc (%)"]] = detailed[
        ["Sub_Acc (%)", "Seg_Acc (%)"]
    ].round(1)
    detailed = detailed[
        [
            "Model",
            "Subject",
            "Class",
            "Pred",
            "Correct",
            "Sub_Acc (%)",
            "Seg_Acc (%)",
        ]
    ]
    detailed.to_csv(detailed_csv, index=False, float_format="%.1f")
    print(f"✅ Detailed results saved: {detailed_csv}")

    class_summary = (
        detailed.groupby(["Model", "Class"])
        .agg(
            Subject_Count=("Subject", "count"),
            **{
                "Avg_Sub_Acc (%)": ("Correct", lambda values: values.mean() * 100),
                "Avg_Seg_Acc (%)": ("Seg_Acc (%)", "mean"),
            },
        )
        .reset_index()
    )
    class_summary[["Avg_Sub_Acc (%)", "Avg_Seg_Acc (%)"]] = class_summary[
        ["Avg_Sub_Acc (%)", "Avg_Seg_Acc (%)"]
    ].round(1)
    class_summary.to_csv(class_summary_csv, index=False, float_format="%.1f")
    print(f"✅ Class summary saved: {class_summary_csv}")

    overall_rows = []
    for model_name, model_df in detailed.groupby("Model"):
        asd_df = model_df[model_df["Class"] == 1]
        hc_df = model_df[model_df["Class"] == 0]

        sub_sensitivity = (
            (asd_df["Pred"] == 1).mean() * 100 if not asd_df.empty else float("nan")
        )
        sub_specificity = (
            (hc_df["Pred"] == 0).mean() * 100 if not hc_df.empty else float("nan")
        )
        sub_balanced_accuracy = mean_pair(
            sub_sensitivity,
            sub_specificity,
        )

        seg_sensitivity = (
            asd_df["Seg_Acc (%)"].mean() if not asd_df.empty else float("nan")
        )
        seg_specificity = (
            hc_df["Seg_Acc (%)"].mean() if not hc_df.empty else float("nan")
        )
        seg_balanced_accuracy = mean_pair(
            seg_sensitivity,
            seg_specificity,
        )

        overall_rows.append(
            {
                "Model": model_name,
                "Subject_Count": len(model_df),
                "ASD_Count": len(asd_df),
                "HC_Count": len(hc_df),
                "Sub_Sensitivity (%)": round(sub_sensitivity, 1),
                "Sub_Specificity (%)": round(sub_specificity, 1),
                "Sub_Balanced_Acc (%)": round(sub_balanced_accuracy, 1),
                "Seg_Sensitivity (%)": round(seg_sensitivity, 1),
                "Seg_Specificity (%)": round(seg_specificity, 1),
                "Seg_Balanced_Acc (%)": round(seg_balanced_accuracy, 1),
            }
        )

    overall_summary = pd.DataFrame(overall_rows)
    overall_summary.to_csv(
        overall_summary_csv,
        index=False,
        float_format="%.1f",
    )
    print(f"✅ Overall summary saved: {overall_summary_csv}")
    print("\n--- Overall Model Summary Preview ---")
    print(overall_summary.to_string(index=False))

    return detailed, class_summary, overall_summary


def mean_pair(first, second):
    """Return the mean when both metrics exist, otherwise NaN."""
    if pd.notna(first) and pd.notna(second):
        return (first + second) / 2
    return float("nan")


def make_sheet_name(name):
    """Convert a label into a valid Excel worksheet name."""
    return re.sub(r"[\\/*?:\[\]]", "_", name)[:31]


def assign_subgroup(subject):
    """Map P/S subject identifiers to the three requested subgroups."""
    match = re.fullmatch(r"([PS])(\d+)", str(subject))
    if match is None:
        return None

    prefix = match.group(1)
    subject_number = int(match.group(2))

    if prefix == "P" and 1 <= subject_number <= 7:
        return "ASD_P1_P7"
    if prefix == "P" and 8 <= subject_number <= 14:
        return "ASD_P8_P14"
    if prefix == "S" and 1 <= subject_number <= 20:
        return "HC_S1_S20"
    return None


def build_model_subgroup_summary(detailed_df):
    """Calculate model results separately for the three subject subgroups."""
    subgroup_df = detailed_df.copy()
    subgroup_df["Subgroup"] = subgroup_df["Subject"].map(assign_subgroup)
    subgroup_df = subgroup_df[subgroup_df["Subgroup"].notna()].copy()

    subgroup_summary = (
        subgroup_df.groupby(["Model", "Subgroup"])
        .agg(
            Subject_Count=("Subject", "count"),
            **{
                "Avg_Sub_Acc (%)": ("Correct", lambda values: values.mean() * 100),
                "Avg_Seg_Acc (%)": ("Seg_Acc (%)", "mean"),
            },
        )
        .reset_index()
    )

    subgroup_summary[["Avg_Sub_Acc (%)", "Avg_Seg_Acc (%)"]] = subgroup_summary[
        ["Avg_Sub_Acc (%)", "Avg_Seg_Acc (%)"]
    ].round(1)

    subgroup_order = {
        "ASD_P1_P7": 0,
        "ASD_P8_P14": 1,
        "HC_S1_S20": 2,
    }
    subgroup_summary["_Subgroup_Order"] = subgroup_summary["Subgroup"].map(
        subgroup_order
    )
    subgroup_summary = (
        subgroup_summary.sort_values(["Model", "_Subgroup_Order"])
        .drop(columns="_Subgroup_Order")
        .reset_index(drop=True)
    )
    return subgroup_summary


def save_combined_detailed(all_detailed_results):
    """Save one detailed-results worksheet per experiment."""
    with pd.ExcelWriter(combined_detailed_xlsx, engine="openpyxl") as writer:
        for experiment_name, detailed_df in all_detailed_results.items():
            detailed_df.to_excel(
                writer,
                sheet_name=make_sheet_name(experiment_name),
                index=False,
            )

    print(f"\n✅ Combined detailed results saved: {combined_detailed_xlsx}")


def save_combined_model_summaries(
    class_results,
    subgroup_results,
    overall_results,
):
    """Save class, subgroup and overall summaries per experiment."""
    with pd.ExcelWriter(combined_model_summary_xlsx, engine="openpyxl") as writer:
        for experiment_name in root_dirs:
            if experiment_name not in class_results and experiment_name not in overall_results:
                continue

            sheet_name = make_sheet_name(experiment_name)
            next_start_row = 0

            if experiment_name in class_results:
                pd.DataFrame({"Model/Class Summary": []}).to_excel(
                    writer,
                    sheet_name=sheet_name,
                    index=False,
                    startrow=0,
                )
                class_df = class_results[experiment_name]
                class_df.to_excel(
                    writer,
                    sheet_name=sheet_name,
                    index=False,
                    startrow=2,
                )
                next_start_row = 2 + len(class_df) + 4

            if experiment_name in subgroup_results:
                pd.DataFrame({"Model/Subgroup Summary": []}).to_excel(
                    writer,
                    sheet_name=sheet_name,
                    index=False,
                    startrow=next_start_row,
                )
                subgroup_df = subgroup_results[experiment_name]
                subgroup_df.to_excel(
                    writer,
                    sheet_name=sheet_name,
                    index=False,
                    startrow=next_start_row + 2,
                )
                next_start_row = next_start_row + 2 + len(subgroup_df) + 4

            if experiment_name in overall_results:
                pd.DataFrame({"Overall Summary": []}).to_excel(
                    writer,
                    sheet_name=sheet_name,
                    index=False,
                    startrow=next_start_row,
                )
                overall_results[experiment_name].to_excel(
                    writer,
                    sheet_name=sheet_name,
                    index=False,
                    startrow=next_start_row + 2,
                )

    print(f"✅ Combined model summary saved: {combined_model_summary_xlsx}")


def main():
    all_detailed_results = {}
    all_class_summary_results = {}
    all_subgroup_summary_results = {}
    all_overall_summary_results = {}

    for experiment_name, root_dir in root_dirs.items():
        print("\n" + "=" * 80)
        print(f"Processing: {experiment_name}")
        print(f"Path      : {root_dir}")
        print("=" * 80)

        if not os.path.isdir(root_dir):
            print(f"❌ Experiment directory does not exist: {root_dir}")
            continue

        detailed, class_summary, overall_summary = process_experiment(root_dir)
        if detailed is None:
            continue

        all_detailed_results[experiment_name] = detailed
        all_class_summary_results[experiment_name] = class_summary
        all_subgroup_summary_results[experiment_name] = (
            build_model_subgroup_summary(detailed)
        )
        all_overall_summary_results[experiment_name] = overall_summary

    if all_detailed_results:
        save_combined_detailed(all_detailed_results)

    if all_class_summary_results or all_overall_summary_results:
        save_combined_model_summaries(
            all_class_summary_results,
            all_subgroup_summary_results,
            all_overall_summary_results,
        )

    print("\n✅ All processing completed.")


if __name__ == "__main__":
    main()
