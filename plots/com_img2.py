import os
import mne
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# =========================================================
# Configuration
# =========================================================

root_dirs = {
    "walk/fix": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_matlab_ICA_only_14/walk/all/fix/rptFalse_xAIgrad_absTrue_CW/14",
    "walk/ins": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_matlab_ICA_only_14/walk/all/ins/rptFalse_xAIgrad_absTrue_CW/14",
    "walk/exe": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_matlab_ICA_only_14/walk/all/exe/rptFalse_xAIgrad_absTrue_CW/14",

    "dance/fix": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_matlab_ICA_only_14/dance/all/fix/rptFalse_xAIgrad_absTrue_CW/14",
    "dance/ins": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_matlab_ICA_only_14/dance/all/ins/rptFalse_xAIgrad_absTrue_CW/14",
    "dance/exe": r"/mnt/home/2024/poshiang/ASD_v0/DeepLearning/checkpoints_results_matlab_ICA_only_14/dance/all/exe/rptFalse_xAIgrad_absTrue_CW/14",
}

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
    is_correct_type
):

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


        sub_xai_dir = os.path.join(
            root_dir,
            sub_id,
            "xai"
        )


        topo_csv = os.path.join(
            sub_xai_dir,
            f"{model_name}_{type_str}_topo_values.csv"
        )


        psd_csv = os.path.join(
            sub_xai_dir,
            f"{model_name}_{type_str}_psd_data.csv"
        )


        # -------------------------------------------------
        # PSD
        # -------------------------------------------------

        if os.path.exists(psd_csv):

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

                val_col = psd_columns[0]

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


        # -------------------------------------------------
        # Topomap
        # -------------------------------------------------

        if os.path.exists(topo_csv):

            t_df = pd.read_csv(
                topo_csv
            )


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
                    cmap="Reds",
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

    for model in models:

        # Correct predictions
        generate_report(
            root_dir=root_dir,
            output_combined_dir=output_combined_dir,
            df_res=df_res,
            model_name=model,
            is_correct_type=True
        )


        # Incorrect predictions
        generate_report(
            root_dir=root_dir,
            output_combined_dir=output_combined_dir,
            df_res=df_res,
            model_name=model,
            is_correct_type=False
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