import os
import mne
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import math
import re


# =========================================================
# Configuration
# =========================================================

root_dirs = {
    "walk/fix": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_author_15/walk/all/fix/rptFalse_xAIgrad_target1_globalZ_CW/15",
    "walk/ins": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_author_15/walk/all/ins/rptFalse_xAIgrad_target1_globalZ_CW/15",
    "walk/exe": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_author_15/walk/all/exe/rptFalse_xAIgrad_target1_globalZ_CW/15",

    "dance/fix": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_author_15/dance/all/fix/rptFalse_xAIgrad_target1_globalZ_CW/15",
    "dance/ins": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_author_15/dance/all/ins/rptFalse_xAIgrad_target1_globalZ_CW/15",
    "dance/exe": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_author_15/dance/all/exe/rptFalse_xAIgrad_target1_globalZ_CW/15",
}

# XAI branches written by interpretation.py. Output folders preserve these
# names exactly; no synthetic grouping folder is introduced.
NORMALIZATION_FOLDER = "global_zscore"
XAI_REPORT_SPECS = [
    {
        "name": "original_signed_gradient",
        "output_parts": ("original_normalization", "signed_gradient"),
        "topo_parts": ("original_normalization", "signed_gradient", "band_topo"),
        "topo_suffix": "original_signed_gradient_topo_values.csv",
        "topo_value": None,
        "psd_parts": ("original_normalization", "signed_gradient", "psd"),
        "psd_suffix": "original_signed_gradient_psd_values.csv",
    },
    {
        "name": "original_absolute_gradient",
        "output_parts": ("original_normalization", "absolute_gradient"),
        "topo_parts": ("original_normalization", "absolute_gradient", "band_topo"),
        "topo_suffix": "original_absolute_gradient_topo_values.csv",
        "topo_value": None,
        "psd_parts": ("original_normalization", "absolute_gradient", "psd"),
        "psd_suffix": "original_absolute_gradient_psd_values.csv",
    },
    {
        "name": "raw_signed",
        "output_parts": ("raw_attribution", "signed"),
        "topo_parts": ("raw_attribution", "signed", "band_topo"),
        "topo_suffix": "signed_raw_values.csv",
        "topo_value": "SignedRawNormalizedValue",
    },
    {
        "name": "raw_absolute",
        "output_parts": ("raw_attribution", "absolute"),
        "topo_parts": ("raw_attribution", "absolute", "band_topo"),
        "topo_suffix": "absolute_raw_values.csv",
        "topo_value": "AbsoluteRawNormalizedValue",
    },
    {
        "name": "rms_signed",
        "output_parts": ("rms_adjusted_attribution", "signed"),
        "topo_parts": ("rms_adjusted_attribution", "signed", "band_topo"),
        "topo_suffix": "signed_rms_adjusted_values.csv",
        "topo_value": "SignedNormalizedValue",
    },
    {
        "name": "rms_absolute",
        "output_parts": ("rms_adjusted_attribution", "absolute"),
        "topo_parts": ("rms_adjusted_attribution", "absolute", "band_topo"),
        "topo_suffix": "absolute_rms_adjusted_values.csv",
        "topo_value": "AbsoluteNormalizedValue",
    },
    {
        "name": "relative_psd_raw_gradient",
        "output_parts": ("relative_psd", "raw_gradient"),
        "topo_parts": ("relative_psd", "raw_gradient", "band_topo"),
        "topo_suffix": "raw_gradient_band_power_values.csv",
        "topo_value": "RelativeBandPower",
        "psd_parts": ("relative_psd", "raw_gradient", "psd"),
        "psd_suffix": "raw_gradient_psd_values.csv",
    },
    {
        "name": "relative_psd_absolute_gradient_envelope",
        "output_parts": ("relative_psd", "absolute_gradient_envelope"),
        "topo_parts": ("relative_psd", "absolute_gradient_envelope", "band_topo"),
        "topo_suffix": "absolute_gradient_envelope_band_power_values.csv",
        "topo_value": "RelativeBandPower",
        "psd_parts": ("relative_psd", "absolute_gradient_envelope", "psd"),
        "psd_suffix": "absolute_gradient_envelope_psd_values.csv",
    },
]


def get_xai_csv_paths(root_dir, subject, model_name, type_str, report_spec):
    """Return one subject's CSV paths for a configured XAI branch."""
    xai_base = os.path.join(
        root_dir, str(subject), "xai", NORMALIZATION_FOLDER
    )
    model_prefix = f"{model_name}_{type_str}"
    topo_csv = os.path.join(
        xai_base,
        *report_spec["topo_parts"],
        f"{model_prefix}_{report_spec['topo_suffix']}",
    )
    psd_csv = None
    if report_spec.get("psd_parts"):
        psd_csv = os.path.join(
            xai_base,
            *report_spec["psd_parts"],
            f"{model_prefix}_{report_spec['psd_suffix']}",
        )
    return {"topo": topo_csv, "psd": psd_csv}


def load_topo_csv(csv_path, report_spec, class_name):
    """Load either a wide original-topo CSV or a new long-format CSV."""
    topo_df = pd.read_csv(csv_path)
    if "Class" in topo_df.columns:
        class_rows = topo_df[topo_df["Class"] == class_name]
        if not class_rows.empty:
            topo_df = class_rows.copy()

    value_column = report_spec.get("topo_value")
    if value_column is None:
        return topo_df.reset_index(drop=True)

    required = {"Channel", "Band", value_column}
    missing = required - set(topo_df.columns)
    if missing:
        raise ValueError(f"Missing topo columns {sorted(missing)} in {csv_path}")

    if "AggregationLevel" in topo_df.columns:
        class_mean = topo_df[topo_df["AggregationLevel"] == "ClassMean"]
        if not class_mean.empty:
            topo_df = class_mean

    wide_df = topo_df.pivot_table(
        index="Channel", columns="Band", values=value_column, aggfunc="mean"
    ).reset_index()
    wide_df.columns.name = None
    return wide_df

freq_bands = [
    "all",
    "delta",
    "theta",
    "alpha",
    "beta",
    "gamma"
]

montage = mne.channels.make_standard_montage(
    "standard_1020"
)


# =========================================================
# Generate one model report
# =========================================================

def generate_report(
    root_dir,
    output_combined_dir,
    df_res,
    model_name,
    is_correct_type,
    report_spec
):

    is_signed = report_spec["output_parts"][-1] in {
        "signed", "signed_gradient"
    }
    topo_cmap = "RdBu_r" if is_signed else "Reds"

    type_str = (
        "correct"
        if is_correct_type
        else "error"
    )

    print(
        f"🚀 Processing model: "
        f"{model_name} "
        f"({type_str.upper()}) ..."
    )


    # =====================================================
    # Filter subjects
    # =====================================================

    model_df = df_res[
        (df_res["Model"] == model_name)
        &
        (df_res["Correct"] == is_correct_type)
    ]


    if model_df.empty:

        print(
            f"  ℹ️ Model {model_name} "
            f"has no {type_str} data."
        )

        return


    # =====================================================
    # Prepare containers
    # =====================================================

    psd_plot_data = {
        "Control": [],
        "ASD": []
    }

    classes_topo_data = {
        "Control": None,
        "ASD": None
    }

    # Store the number of subjects that actually
    # contributed valid topo data.
    topo_subject_count = {
        "Control": 0,
        "ASD": 0
    }

    f_axis = None


    # =====================================================
    # 1. Collect XAI data
    # =====================================================

    for _, row in model_df.iterrows():

        sub_id = row["Subject"]

        is_hc = (
            sub_id
            .lower()
            .startswith("s")
        )

        class_name = (
            "Control"
            if is_hc
            else "ASD"
        )


        xai_csv_paths = get_xai_csv_paths(
            root_dir, sub_id, model_name, type_str, report_spec
        )
        topo_csv = xai_csv_paths["topo"]
        psd_csv = xai_csv_paths["psd"]


        # -------------------------------------------------
        # PSD
        # -------------------------------------------------

        if psd_csv and os.path.exists(psd_csv):

            df_psd_sub = pd.read_csv(
                psd_csv
            )


            f_axis_sub = (
                df_psd_sub[
                    "Frequency_Hz"
                ].values
            )


            psd_columns = [
                c
                for c in df_psd_sub.columns
                if "PSD" in c
            ]


            if len(psd_columns) > 0:

                class_psd_column = f"{class_name}_OriginalMinMaxPSD"
                val_col = (
                    class_psd_column
                    if class_psd_column in df_psd_sub.columns
                    else psd_columns[0]
                )

                val_data = (
                    df_psd_sub[
                        val_col
                    ].values
                )


                if (
                    val_data.max()
                    -
                    val_data.min()
                    != 0
                ):

                    norm_val = (
                        val_data
                        -
                        val_data.min()
                    ) / (
                        val_data.max()
                        -
                        val_data.min()
                    )


                    psd_plot_data[
                        class_name
                    ].append(
                        norm_val
                    )


                    if f_axis is None:

                        f_axis = (
                            f_axis_sub
                        )
        elif psd_csv:
            print(f"  ⚠️ Missing subject PSD: {psd_csv}")


        # -------------------------------------------------
        # Topomap
        # -------------------------------------------------

        if os.path.exists(topo_csv):

            try:
                t_df = load_topo_csv(topo_csv, report_spec, class_name)
            except (ValueError, KeyError) as error:
                print(f"  ⚠️ Invalid subject topomap: {error}")
                continue


            if (
                classes_topo_data[
                    class_name
                ]
                is None
            ):

                classes_topo_data[
                    class_name
                ] = t_df.copy()

            else:

                classes_topo_data[
                    class_name
                ][
                    freq_bands
                ] += (
                    t_df[
                        freq_bands
                    ]
                )


            topo_subject_count[
                class_name
            ] += 1
        else:
            print(f"  ⚠️ Missing subject topomap: {topo_csv}")


    # =====================================================
    # Check whether any XAI data exists
    # =====================================================

    has_any_topo = any(
        value is not None
        for value
        in classes_topo_data.values()
    )


    has_any_psd = any(
        len(value) > 0
        for value
        in psd_plot_data.values()
    )


    if not (
        has_any_topo
        or
        has_any_psd
    ):

        print(
            f"  ⚠️ Model {model_name} "
            f"({type_str}) has no valid "
            f"XAI data. Skip plotting."
        )

        return


    # =====================================================
    # Average topomap values
    # =====================================================

    for cls in [
        "Control",
        "ASD"
    ]:

        if (
            classes_topo_data[
                cls
            ]
            is not None
        ):

            group_count = (
                topo_subject_count[
                    cls
                ]
            )


            if group_count > 0:

                classes_topo_data[
                    cls
                ][
                    freq_bands
                ] /= group_count


    # =====================================================
    # 2. Plot layout
    # =====================================================

    fig = plt.figure(
        figsize=(26, 20),
        facecolor="white"
    )


    # Remove version suffix from displayed model name.
    clean_title_name = (
        model_name
        .split("_v")[0]
    )

    # Rename AlanMultiBranch to MultiBranch for display only.
    if "AlanMultiBranch" in clean_title_name:
        clean_title_name = "MultiBranch"

    plt.suptitle(
        f"XAI Report: "
        f"{clean_title_name}",
        fontsize=36,
        fontweight="bold",
        y=0.98
    )


    # =====================================================
    # Topomaps
    # =====================================================

    for col_idx, band in enumerate(
        freq_bands
    ):

        v_vals = []


        for cls in [
            "Control",
            "ASD"
        ]:

            if (
                classes_topo_data[
                    cls
                ]
                is not None
            ):

                v_vals.extend(
                    classes_topo_data[
                        cls
                    ][
                        band
                    ].values
                )


        # -------------------------------------------------
        # Shared scale for Control and ASD
        # -------------------------------------------------

        if len(v_vals) > 0:

            v_min = min(
                v_vals
            )

            v_max = max(
                v_vals
            )

            if is_signed:
                max_abs = max(abs(v_min), abs(v_max), 1e-12)
                v_min, v_max = -max_abs, max_abs


            if v_min == v_max:

                v_min = (
                    v_min
                    -
                    0.01
                )

                v_max = (
                    v_max
                    +
                    0.01
                )

        else:

            v_min = 0

            v_max = 1


        last_im = None

        last_ax_topo = None


        for (
            row_idx,
            cls_name
        ) in enumerate(
            [
                "Control",
                "ASD"
            ]
        ):


            ax_topo = plt.subplot2grid(
                (10, 6),
                (
                    row_idx * 2,
                    col_idx
                ),
                rowspan=2
            )


            last_ax_topo = (
                ax_topo
            )


            # ---------------------------------------------
            # No data
            # ---------------------------------------------

            if (
                classes_topo_data[
                    cls_name
                ]
                is None
            ):

                ax_topo.text(
                    0.5,
                    0.5,
                    f"No {cls_name}\nData",
                    ha="center",
                    va="center",
                    fontsize=14,
                    color="gray"
                )


                ax_topo.set_xticks(
                    []
                )

                ax_topo.set_yticks(
                    []
                )


                for spine in (
                    ax_topo
                    .spines
                    .values()
                ):

                    spine.set_visible(
                        False
                    )


                continue


            # ---------------------------------------------
            # Plot topomap
            # ---------------------------------------------

            cls_df = (
                classes_topo_data[
                    cls_name
                ]
            )


            ch_names = (
                cls_df[
                    "Channel"
                ].tolist()
            )


            pos = np.array([
                montage
                .get_positions()[
                    "ch_pos"
                ][ch][:2]

                for ch
                in ch_names
            ])


            topo_values = (
                cls_df[
                    band
                ].values
            )


            im, _ = (
                mne.viz.plot_topomap(
                    topo_values,
                    pos,
                    axes=ax_topo,
                    show=False,
                    cmap=topo_cmap,
                    contours=0,
                    sphere=(
                        0,
                        0,
                        0,
                        0.09
                    ),
                    extrapolate="box",
                    vlim=(
                        v_min,
                        v_max
                    )
                )
            )


            last_im = im


            # ---------------------------------------------
            # Channel labels
            # ---------------------------------------------

            for (
                p,
                name
            ) in zip(
                pos,
                ch_names
            ):

                ax_topo.text(
                    p[0],
                    p[1],
                    name,
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold"
                )


            # ---------------------------------------------
            # Band title
            # ---------------------------------------------

            if row_idx == 0:

                if band == "all":

                    band_title = (
                        "ALL (0-40Hz)"
                    )

                else:

                    band_title = (
                        band.upper()
                    )


                ax_topo.set_title(
                    band_title,
                    fontsize=20,
                    fontweight="bold",
                    pad=10
                )


            # ---------------------------------------------
            # Class label
            # ---------------------------------------------

            if col_idx == 0:

                ax_topo.annotate(
                    cls_name,
                    xy=(
                        -0.25,
                        0.5
                    ),
                    xycoords="axes fraction",
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=24,
                    fontweight="bold"
                )


        # -------------------------------------------------
        # Colorbar
        # -------------------------------------------------

        if (
            last_im is not None
            and
            last_ax_topo is not None
        ):

            pos_topo = (
                last_ax_topo
                .get_position()
            )


            cbar_ax = (
                fig.add_axes([
                    pos_topo.x0,
                    pos_topo.y0
                    - 0.015,
                    pos_topo.width,
                    0.01
                ])
            )


            colorbar = plt.colorbar(
                last_im,
                cax=cbar_ax,
                orientation="horizontal"
            )


            colorbar.ax.tick_params(
                labelsize=10
            )


    # =====================================================
    # Saliency PSD
    # =====================================================

    ax_psd = plt.subplot2grid(
        (10, 6),
        (5, 0),
        rowspan=4,
        colspan=6
    )


    global_y_min = float(
        "inf"
    )

    global_y_max = float(
        "-inf"
    )

    psd_drawn = False


    for (
        cls_name,
        color
    ) in zip(
        [
            "ASD",
            "Control"
        ],
        [
            "#1f77b4",
            "#ff7f0e"
        ]
    ):


        if (
            psd_plot_data[
                cls_name
            ]
            and
            f_axis is not None
        ):


            avg_norm_psd = (
                np.mean(
                    psd_plot_data[
                        cls_name
                    ],
                    axis=0
                )
            )


            ax_psd.semilogy(
                f_axis,
                avg_norm_psd,
                label=cls_name,
                color=color,
                lw=5
            )


            psd_drawn = True


            (
                c_min,
                c_max
            ) = ax_psd.get_ylim()


            global_y_min = min(
                global_y_min,
                c_min
            )


            global_y_max = max(
                global_y_max,
                c_max
            )


    # =====================================================
    # PSD formatting
    # =====================================================

    if psd_drawn:


        for v_line in [
            4,
            8,
            12,
            30
        ]:

            ax_psd.axvline(
                x=v_line,
                color=(
                    0.5,
                    0.5,
                    0.5
                ),
                linestyle="--",
                linewidth=2,
                alpha=0.8
            )


        ax_psd.set_title(
            f"{clean_title_name} "
            f"Saliency Normalized "
            f"Spectral Density",
            fontsize=30,
            pad=25,
            fontweight="bold"
        )


        ax_psd.set_xlabel(
            "Frequency [Hz]",
            fontsize=26
        )


        ax_psd.set_ylabel(
            "Normalized Spectral Density",
            fontsize=26
        )


        ax_psd.set_xlim(
            [
                0,
                40
            ]
        )


        if (
            global_y_min
            != float("inf")
        ):

            ax_psd.set_ylim(
                [
                    global_y_min,
                    global_y_max
                ]
            )


        ax_psd.set_xticks(
            np.arange(
                0,
                41,
                5
            )
        )


        ax_psd.tick_params(
            axis="both",
            labelsize=20
        )


        ax_psd.legend(
            fontsize=18,
            loc="upper right"
        )


    else:

        ax_psd.text(
            0.5,
            0.5,
            "No PSD Data",
            ha="center",
            va="center",
            fontsize=24,
            color="gray",
            transform=ax_psd.transAxes
        )


    ax_psd.grid(
        False
    )


    plt.subplots_adjust(
        hspace=0.05,
        wspace=0.3
    )


    # =====================================================
    # Save report
    # =====================================================

    save_path = os.path.join(
        output_combined_dir,
        f"{model_name}_{type_str}.png"
    )


    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )


    plt.close(
        fig
    )


    print(
        f"✅ Report saved: "
        f"{save_path}"
    )


# =========================================================
# Generate one image per band with every subject topomap
# =========================================================

def _subject_sort_key(subject):
    """Sort S/P subject identifiers by group and numeric suffix."""
    text = str(subject)
    match = re.match(r"^([A-Za-z]+)(\d+)$", text)
    if match:
        prefix = match.group(1).upper()
        number = int(match.group(2))
    else:
        prefix = text.upper()
        number = 10**9

    # Display Control first, followed by ASD.
    group_order = 0 if prefix == "S" else 1
    return group_order, prefix, number, text


def generate_all_subject_topomap_reports(
    root_dir,
    output_combined_dir,
    df_res,
    model_name,
    is_correct_type,
    report_spec
):
    """Create one shared-scale figure per band containing all subjects."""

    type_str = "correct" if is_correct_type else "error"
    is_signed = report_spec["output_parts"][-1] in {
        "signed", "signed_gradient"
    }
    topo_cmap = "RdBu_r" if is_signed else "Reds"

    model_df = df_res[
        (df_res["Model"] == model_name)
        &
        (df_res["Correct"] == is_correct_type)
    ].copy()

    if model_df.empty:
        return

    # A subject must contribute at most once to a model/correctness report.
    model_df = model_df.drop_duplicates(subset=["Subject"])
    model_df = model_df.sort_values(
        by="Subject",
        key=lambda values: values.map(_subject_sort_key)
    )

    subject_topos = []
    montage_positions = montage.get_positions()["ch_pos"]

    for _, row in model_df.iterrows():
        subject = str(row["Subject"])
        class_name = (
            "Control"
            if subject.lower().startswith("s")
            else "ASD"
        )

        topo_csv = get_xai_csv_paths(
            root_dir, subject, model_name, type_str, report_spec
        )["topo"]

        if not os.path.exists(topo_csv):
            print(f"  ⚠️ Missing subject topomap: {topo_csv}")
            continue

        try:
            topo_df = load_topo_csv(topo_csv, report_spec, class_name)
        except (ValueError, KeyError) as error:
            print(f"  ⚠️ Skip {subject}: {error}")
            continue
        required = {"Channel", *freq_bands}
        missing = required - set(topo_df.columns)
        if missing:
            print(
                f"  ⚠️ Skip {subject}: missing topo columns "
                f"{sorted(missing)}"
            )
            continue

        channel_names = topo_df["Channel"].astype(str).tolist()
        unknown_channels = [
            channel
            for channel in channel_names
            if channel not in montage_positions
        ]
        if unknown_channels:
            print(
                f"  ⚠️ Skip {subject}: channels absent from "
                f"standard_1020 montage: {unknown_channels}"
            )
            continue

        positions = np.array([
            montage_positions[channel][:2]
            for channel in channel_names
        ])

        subject_topos.append({
            "subject": subject,
            "class": class_name,
            "data": topo_df,
            "channels": channel_names,
            "positions": positions,
        })

    if not subject_topos:
        print(
            f"  ⚠️ No valid subject topomaps for "
            f"{model_name} ({type_str})."
        )
        return

    subject_output_dir = os.path.join(
        output_combined_dir,
        "All_Subject_Topomaps"
    )
    os.makedirs(subject_output_dir, exist_ok=True)

    clean_title_name = model_name.split("_v")[0]
    if "AlanMultiBranch" in clean_title_name:
        clean_title_name = "MultiBranch"

    # Use one layout and one color scale for every subject in a band.
    n_subjects = len(subject_topos)
    n_cols = min(6, n_subjects)
    n_rows = math.ceil(n_subjects / n_cols)

    for band in freq_bands:
        all_values = np.concatenate([
            subject_info["data"][band].to_numpy(dtype=float)
            for subject_info in subject_topos
        ])
        finite_values = all_values[np.isfinite(all_values)]
        if finite_values.size == 0:
            print(
                f"  ⚠️ Skip {model_name} {type_str} {band}: "
                "no finite values."
            )
            continue

        v_min = float(np.min(finite_values))
        v_max = float(np.max(finite_values))
        if is_signed:
            max_abs = max(abs(v_min), abs(v_max), 1e-12)
            v_min, v_max = -max_abs, max_abs
        if v_min == v_max:
            v_min -= 0.01
            v_max += 0.01

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(4.2 * n_cols, 4.4 * n_rows + 1.2),
            facecolor="white",
            squeeze=False
        )
        axes_flat = axes.ravel()
        last_image = None

        for index, subject_info in enumerate(subject_topos):
            axis = axes_flat[index]
            values = subject_info["data"][band].to_numpy(dtype=float)

            last_image, _ = mne.viz.plot_topomap(
                values,
                subject_info["positions"],
                axes=axis,
                show=False,
                cmap=topo_cmap,
                contours=0,
                sphere=(0, 0, 0, 0.09),
                extrapolate="box",
                vlim=(v_min, v_max)
            )

            for position, channel in zip(
                subject_info["positions"],
                subject_info["channels"]
            ):
                axis.text(
                    position[0],
                    position[1],
                    channel,
                    ha="center",
                    va="center",
                    fontsize=7,
                    fontweight="bold"
                )

            title_color = (
                "#ff7f0e"
                if subject_info["class"] == "Control"
                else "#1f77b4"
            )
            axis.set_title(
                f"{subject_info['subject']} "
                f"({subject_info['class']})",
                fontsize=12,
                fontweight="bold",
                color=title_color
            )

        for axis in axes_flat[n_subjects:]:
            axis.axis("off")

        band_title = "ALL (0-40 Hz)" if band == "all" else band.upper()
        fig.suptitle(
            f"{clean_title_name} | {type_str.upper()} | "
            f"{band_title} | All Subjects",
            fontsize=22,
            fontweight="bold",
            y=0.995
        )

        if last_image is not None:
            colorbar = fig.colorbar(
                last_image,
                ax=axes_flat.tolist(),
                orientation="horizontal",
                fraction=0.025,
                pad=0.035
            )
            colorbar.set_label(
                "XAI topomap value (shared scale across all subjects)",
                fontsize=12
            )

        save_path = os.path.join(
            subject_output_dir,
            f"{model_name}_{type_str}_{band}_all_subject_topomaps.png"
        )
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"✅ All-subject topomap saved: {save_path}")


# =========================================================
# Process one experiment
# =========================================================

def process_experiment(
    experiment_name,
    root_dir
):

    print("\n")
    print("=" * 80)

    print(
        f"📂 Processing experiment: "
        f"{experiment_name}"
    )

    print(
        f"Path: {root_dir}"
    )

    print("=" * 80)


    # -----------------------------------------------------
    # Subject classification results
    # -----------------------------------------------------

    detailed_res_path = os.path.join(
        root_dir,
        "subject_detailed_results.csv"
    )


    if not os.path.exists(
        detailed_res_path
    ):

        print(
            f"❌ Cannot find: "
            f"{detailed_res_path}"
        )

        print(
            "   Skip this experiment."
        )

        return


    df_res = pd.read_csv(
        detailed_res_path
    )


    # -----------------------------------------------------
    # Validate required columns
    # -----------------------------------------------------

    required_columns = {
        "Model",
        "Subject",
        "Correct"
    }


    missing_columns = (
        required_columns
        -
        set(
            df_res.columns
        )
    )


    if missing_columns:

        print(
            f"❌ Missing columns in "
            f"{detailed_res_path}: "
            f"{sorted(missing_columns)}"
        )

        return


    # -----------------------------------------------------
    # Output directory
    # -----------------------------------------------------

    output_combined_dir = os.path.join(
        root_dir,
        "Combined_XAI_Reports"
    )


    os.makedirs(
        output_combined_dir,
        exist_ok=True
    )


    # -----------------------------------------------------
    # Model list
    # -----------------------------------------------------

    models = (
        df_res[
            "Model"
        ]
        .dropna()
        .unique()
    )


    print(
        f"Models found: "
        f"{len(models)}"
    )


    # -----------------------------------------------------
    # Generate reports
    # -----------------------------------------------------

    for report_spec in XAI_REPORT_SPECS:
        report_output_dir = os.path.join(
            output_combined_dir, *report_spec["output_parts"]
        )
        os.makedirs(report_output_dir, exist_ok=True)
        print(f"\nXAI branch: {report_spec['name']}")

        for model in models:
            for is_correct_type in (True, False):
                generate_report(
                    root_dir=root_dir,
                    output_combined_dir=report_output_dir,
                    df_res=df_res,
                    model_name=model,
                    is_correct_type=is_correct_type,
                    report_spec=report_spec,
                )

                generate_all_subject_topomap_reports(
                    root_dir=root_dir,
                    output_combined_dir=report_output_dir,
                    df_res=df_res,
                    model_name=model,
                    is_correct_type=is_correct_type,
                    report_spec=report_spec,
                )


    print(
        f"✅ Finished experiment: "
        f"{experiment_name}"
    )


    print(
        f"   Reports: "
        f"{output_combined_dir}"
    )


# =========================================================
# Run all experiments
# =========================================================

for (
    experiment_name,
    root_dir
) in root_dirs.items():

    process_experiment(
        experiment_name,
        root_dir
    )


print(
    "\n✅ All XAI reports completed."
)
