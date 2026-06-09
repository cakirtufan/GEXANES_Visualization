# -*- coding: utf-8 -*-
import importlib.util
import threading
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import SpanSelector
import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
ANALYSIS_FILE = SCRIPT_DIR / "GEXANES_Visual_(bayes_standard).py"


def load_analysis_module():
    spec = importlib.util.spec_from_file_location("gexanes_visual_analysis", ANALYSIS_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GEXANESVisualApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("GEXANES Visualizer")
        self.geometry("1180x820")
        self.minsize(980, 680)

        self.analysis_module = load_analysis_module()
        self.current_figure = None
        self.current_analysis = None
        self.canvas = None
        self.toolbar = None
        self.progress = None
        self.run_button = None
        self.save_button = None
        self.roi_window = None
        self.roi_canvas = None
        self.roi_span = None

        self.directory_var = tk.StringVar(value=str(Path.cwd()))
        self.chan_min_var = tk.StringVar(value="195")
        self.chan_max_var = tk.StringVar(value="215")
        self.energy_min_var = tk.StringVar(value="5980")
        self.energy_max_var = tk.StringVar(value="6040")
        self.nmf_var = tk.BooleanVar(value=True)
        self.experiment_type_var = tk.StringVar(value="Standard")
        self.nmf_components_var = tk.StringVar(value="2")
        self.bo_log_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Select a folder that contains .h5 scan files.")

        self._build_ui()

    def _build_ui(self):
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        controls = ttk.Frame(self, padding=14)
        controls.grid(row=0, column=0, sticky="ns")

        plot_area = ttk.Frame(self, padding=(0, 14, 14, 14))
        plot_area.grid(row=0, column=1, sticky="nsew")
        plot_area.columnconfigure(0, weight=1)
        plot_area.rowconfigure(1, weight=1)

        ttk.Label(controls, text="Data folder").grid(row=0, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.directory_var, width=42).grid(row=1, column=0, sticky="ew", pady=(4, 6))
        ttk.Button(controls, text="Browse...", command=self.browse_directory).grid(row=2, column=0, sticky="ew")

        channel_frame = ttk.LabelFrame(controls, text="Detector channels", padding=10)
        channel_frame.grid(row=3, column=0, sticky="ew", pady=(16, 8))
        channel_frame.columnconfigure((0, 1), weight=1)
        ttk.Label(channel_frame, text="Min").grid(row=0, column=0, sticky="w")
        ttk.Label(channel_frame, text="Max").grid(row=0, column=1, sticky="w")
        ttk.Entry(channel_frame, textvariable=self.chan_min_var, width=10).grid(row=1, column=0, sticky="ew", padx=(0, 8))
        ttk.Entry(channel_frame, textvariable=self.chan_max_var, width=10).grid(row=1, column=1, sticky="ew")
        ttk.Button(channel_frame, text="Select ROI from XRF...", command=self.open_xrf_roi_selector).grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(8, 0),
        )

        energy_frame = ttk.LabelFrame(controls, text="Energy axis", padding=10)
        energy_frame.grid(row=4, column=0, sticky="ew", pady=8)
        energy_frame.columnconfigure((0, 1), weight=1)
        ttk.Label(energy_frame, text="Min eV").grid(row=0, column=0, sticky="w")
        ttk.Label(energy_frame, text="Max eV").grid(row=0, column=1, sticky="w")
        ttk.Entry(energy_frame, textvariable=self.energy_min_var, width=10).grid(row=1, column=0, sticky="ew", padx=(0, 8))
        ttk.Entry(energy_frame, textvariable=self.energy_max_var, width=10).grid(row=1, column=1, sticky="ew")

        experiment_frame = ttk.LabelFrame(controls, text="Experiment", padding=10)
        experiment_frame.grid(row=5, column=0, sticky="ew", pady=8)
        experiment_frame.columnconfigure(0, weight=1)
        ttk.Combobox(
            experiment_frame,
            textvariable=self.experiment_type_var,
            values=("Standard", "BO-informed"),
            state="readonly",
        ).grid(row=0, column=0, sticky="ew")
        ttk.Label(experiment_frame, text="BO log JSON").grid(row=1, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(experiment_frame, textvariable=self.bo_log_var).grid(row=2, column=0, sticky="ew", pady=(4, 6))
        ttk.Button(experiment_frame, text="Browse log...", command=self.browse_bo_log).grid(row=3, column=0, sticky="ew")

        nmf_frame = ttk.LabelFrame(controls, text="NMF", padding=10)
        nmf_frame.grid(row=6, column=0, sticky="ew", pady=8)
        nmf_frame.columnconfigure(1, weight=1)
        ttk.Checkbutton(nmf_frame, text="Show", variable=self.nmf_var).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(nmf_frame, text="Components").grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Spinbox(nmf_frame, from_=1, to=10, textvariable=self.nmf_components_var, width=8).grid(
            row=1,
            column=1,
            sticky="ew",
            pady=(8, 0),
            padx=(8, 0),
        )

        self.run_button = ttk.Button(controls, text="Run analysis", command=self.run_analysis)
        self.run_button.grid(row=7, column=0, sticky="ew", pady=(8, 4))
        self.save_button = ttk.Button(controls, text="Save plot...", command=self.save_plot)
        self.save_button.grid(row=8, column=0, sticky="ew")

        self.progress = ttk.Progressbar(controls, mode="determinate")
        self.progress.grid(row=9, column=0, sticky="ew", pady=(10, 0))

        ttk.Separator(controls).grid(row=10, column=0, sticky="ew", pady=16)
        ttk.Label(controls, textvariable=self.status_var, wraplength=300, justify="left").grid(row=11, column=0, sticky="ew")

        ttk.Label(plot_area, text="Preview").grid(row=0, column=0, sticky="w")
        self.figure_holder = ttk.Frame(plot_area)
        self.figure_holder.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        self.figure_holder.columnconfigure(0, weight=1)
        self.figure_holder.rowconfigure(0, weight=1)

    def browse_directory(self):
        selected = filedialog.askdirectory(initialdir=self.directory_var.get() or str(Path.cwd()))
        if selected:
            self.directory_var.set(selected)

    def browse_bo_log(self):
        selected = filedialog.askopenfilename(
            initialdir=self.directory_var.get() or str(Path.cwd()),
            filetypes=[("JSON log", "*.json"), ("All files", "*.*")],
        )
        if selected:
            self.bo_log_var.set(selected)

    def open_xrf_roi_selector(self):
        try:
            spectrum_info = self.analysis_module.read_last_xrf_spectrum(self.directory_var.get())
            spectrum = spectrum_info["spectrum"]
        except Exception as exc:
            messagebox.showerror("XRF spectrum failed", f"{exc}\n\n{traceback.format_exc(limit=3)}")
            return

        if self.roi_window is not None and self.roi_window.winfo_exists():
            self.roi_window.destroy()

        self.roi_window = tk.Toplevel(self)
        self.roi_window.title("Select detector ROI from XRF spectrum")
        self.roi_window.geometry("920x620")

        fig, ax = plt.subplots(figsize=(9, 5.8), constrained_layout=True)
        ax.plot(spectrum["channel"], spectrum["intensity"], color="#2563eb", linewidth=1.2)
        ax.set_title(f"XRF spectrum from {Path(spectrum_info['spectrum_file']).name}")
        ax.set_xlabel("Detector channel")
        ax.set_ylabel("Intensity")
        ax.grid(True, alpha=0.25)

        selected_patch = {"artist": None}

        def on_select(xmin, xmax):
            chan_min = int(round(min(xmin, xmax)))
            chan_max = int(round(max(xmin, xmax)))
            self.chan_min_var.set(str(chan_min))
            self.chan_max_var.set(str(chan_max))
            self.status_var.set(f"Selected detector ROI: {chan_min}:{chan_max}")

            if selected_patch["artist"] is not None:
                selected_patch["artist"].remove()
            selected_patch["artist"] = ax.axvspan(chan_min, chan_max, color="#f97316", alpha=0.22)
            self.roi_canvas.draw_idle()

        self.roi_canvas = FigureCanvasTkAgg(fig, master=self.roi_window)
        self.roi_canvas.draw()
        self.roi_canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.roi_canvas, self.roi_window, pack_toolbar=True)
        toolbar.update()

        self.roi_span = SpanSelector(
            ax,
            on_select,
            "horizontal",
            useblit=True,
            interactive=True,
            props={"facecolor": "#f97316", "alpha": 0.25},
        )

        ttk.Label(
            self.roi_window,
            text="Drag across the spectrum to set detector channel min/max.",
            padding=(10, 6),
        ).pack(fill="x")

        def on_close():
            plt.close(fig)
            self.roi_window.destroy()
            self.roi_window = None
            self.roi_canvas = None
            self.roi_span = None

        self.roi_window.protocol("WM_DELETE_WINDOW", on_close)

    def set_busy(self, busy, indeterminate=False):
        state = "disabled" if busy else "normal"
        if self.run_button is not None:
            self.run_button.configure(state=state)
        if self.save_button is not None:
            self.save_button.configure(state=state)
        if self.progress is not None:
            if busy and indeterminate:
                self.progress.configure(mode="indeterminate")
                self.progress.start(12)
            else:
                self.progress.stop()
                self.progress.configure(mode="determinate")
        self.update_idletasks()

    def update_file_progress(self, current, total, file_name):
        if self.progress is None:
            return

        total = max(1, int(total))
        current = int(current)
        self.progress.configure(mode="determinate", maximum=total)
        self.progress["value"] = current

        if current == 0:
            self.status_var.set(f"Found {total} h5 files. Starting file processing...")
        else:
            percent = current / total * 100
            name = Path(file_name).name if file_name else ""
            self.status_var.set(f"Processing files: {current}/{total} ({percent:.1f}%) {name}")
        self.update_idletasks()

    def queue_file_progress(self, current, total, file_name):
        self.after(0, lambda: self.update_file_progress(current, total, file_name))

    def run_analysis(self):
        try:
            self.status_var.set("Analyzing...")
            self.set_busy(True)

            use_gpr = self.experiment_type_var.get() == "BO-informed"
            bo_log_file = self.bo_log_var.get().strip() if use_gpr else None
            if use_gpr and not bo_log_file:
                raise ValueError("Select the BO JSON log file before running BO-informed analysis.")

            params = {
                "scan_directory": self.directory_var.get(),
                "chan_min": int(self.chan_min_var.get()),
                "chan_max": int(self.chan_max_var.get()),
                "energy_min": float(self.energy_min_var.get()),
                "energy_max": float(self.energy_max_var.get()),
                "bo_log_file": bo_log_file,
                "include_nmf": self.nmf_var.get(),
                "nmf_components": int(self.nmf_components_var.get()),
                "use_gpr": use_gpr,
            }
            threading.Thread(target=self.run_analysis_worker, args=(params,), daemon=True).start()
        except Exception as exc:
            self.status_var.set("Analysis failed.")
            self.set_busy(False)
            messagebox.showerror("Analysis failed", f"{exc}\n\n{traceback.format_exc(limit=3)}")

    def run_analysis_worker(self, params):
        try:
            analysis = self.analysis_module.analyze_scan(
                params["scan_directory"],
                chan_min=params["chan_min"],
                chan_max=params["chan_max"],
                energy_min=params["energy_min"],
                energy_max=params["energy_max"],
                bo_log_file=params["bo_log_file"],
                progress_callback=self.queue_file_progress,
            )
            self.after(0, lambda: self.status_var.set("Calculating NMF/GPR and building plots..."))
            outputs = self.analysis_module.prepare_analysis_outputs(
                analysis,
                include_nmf=params["include_nmf"],
                nmf_components=params["nmf_components"],
                use_gpr=params["use_gpr"],
            )
            self.after(0, lambda: self.finish_analysis(analysis, outputs, params["use_gpr"]))
        except Exception as exc:
            error_text = f"{exc}\n\n{traceback.format_exc(limit=3)}"
            self.after(0, lambda: self.fail_analysis(error_text))

    def finish_analysis(self, analysis, outputs, use_gpr):
        figure = self.analysis_module.plot_analysis_summary_from_outputs(analysis, outputs)
        self.current_analysis = analysis
        self.show_figure(figure)

        bo_suffix = ""
        if analysis.get("bo_log"):
            bo_suffix = f" BO log points: {len(analysis['bo_log']['energy'])}. GPR fitted separately to each NMF layer spectrum."

        self.status_var.set(
            f"Loaded {len(analysis['files'])} files. "
            f"Energy points: {len(analysis['energy'])}. "
            f"Channels: {analysis['chan_min']}:{analysis['chan_max']}. "
            f"Mode: {self.experiment_type_var.get()}."
            f"{bo_suffix}"
        )
        self.set_busy(False)

    def fail_analysis(self, error_text):
        self.status_var.set("Analysis failed.")
        self.set_busy(False)
        messagebox.showerror("Analysis failed", error_text)

    def show_figure(self, figure):
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
        if self.toolbar is not None:
            self.toolbar.destroy()
        if self.current_figure is not None:
            plt.close(self.current_figure)

        self.current_figure = figure
        self.canvas = FigureCanvasTkAgg(figure, master=self.figure_holder)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.figure_holder, pack_toolbar=False)
        self.toolbar.grid(row=1, column=0, sticky="ew")

    def save_plot(self):
        if self.current_figure is None:
            messagebox.showinfo("No plot", "Run an analysis before saving a plot.")
            return

        output_directory = filedialog.askdirectory(
            initialdir=self.directory_var.get() or str(Path.cwd()),
            title="Select folder for exported plots and CSV files",
        )
        if not output_directory:
            return

        try:
            self.status_var.set("Exporting...")
            self.set_busy(True, indeterminate=True)
            export_payload = getattr(self.current_figure, "_gexanes_export_payload", None)
            if export_payload is None:
                raise ValueError("Run the analysis again before exporting individual plots and CSV files.")

            exported_figures = self.analysis_module.create_individual_figures(
                self.current_analysis,
                export_payload,
            )
            written_files = []
            for name, figure in exported_figures:
                output_path = Path(output_directory) / f"{name}.png"
                figure.savefig(output_path, dpi=200)
                plt.close(figure)
                written_files.append(output_path)

            written_files.extend(self.analysis_module.export_analysis_csvs(output_directory, export_payload))
            self.finish_export(len(written_files), output_directory)
        except Exception as exc:
            self.fail_export(f"{exc}\n\n{traceback.format_exc(limit=3)}")

    def finish_export(self, file_count, output_directory):
        self.status_var.set(f"Saved {file_count} files to {output_directory}")
        self.set_busy(False)
        messagebox.showinfo("Export complete", f"Saved {file_count} files to:\n{output_directory}")

    def fail_export(self, error_text):
        self.status_var.set("Export failed.")
        self.set_busy(False)
        messagebox.showerror("Export failed", error_text)


if __name__ == "__main__":
    app = GEXANESVisualApp()
    app.mainloop()
