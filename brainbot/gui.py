"""tkinter GUI for SSVR BrainBot.

Main window titled after the article's window title, with File, Select,
and Run menus, feature checkbuttons, model radiobuttons, a status bar,
and matplotlib windows for EEG signals, features, and model evaluations.

The GUI runs the same pipeline as the CLI. Work runs in one worker
thread that reports progress through a queue; Stop sets a cooperative
stop flag that the worker checks between stages. Python threads cannot
be terminated from outside, so no terminate call exists anywhere.

This is NOT a medical device. The GUI never outputs a clinical score
and its help text states the research-only scope.
"""

import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from . import models as model_defs
from . import pipeline
from .pipeline import StopFlag

WINDOW_TITLE = "Classification and Regression of Human Consciousness with AI"

FEATURE_LABELS = [
    ("power", "Power spectrum"),
    ("entropy", "Entropy"),
    ("complexity", "Complexity"),
    ("connectivity", "Connectivity"),
]

HELP_TEXT = (
    "SSVR BrainBot is a research workbench for studying how EEG and "
    "behavioral features relate to labeled states and values in recorded "
    "data. It is NOT a medical device. It never loads live EEG hardware, "
    "never scores a person, and never outputs a clinical scale value. "
    "Load a CSV file, select features and models, then Run. "
    "Regression reports mean squared error and R-squared; classification "
    "reports accuracy, precision, recall, and F1-score."
)


class BrainBotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry("800x600")
        self.df = None
        self.csv_path = None
        self.result = None
        self.stop_flag = StopFlag()
        self.progress = queue.Queue()
        self.worker = None

        self.feature_vars = {key: tk.BooleanVar(value=True)
                             for key, _label in FEATURE_LABELS}
        self.regression_var = tk.StringVar(value="linear")
        self.classification_var = tk.StringVar(value="logistic")

        self._build_menus()
        self._build_panels()
        self._build_status_bar()
        self.root.after(100, self._drain_progress)

    def _build_menus(self):
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Load Data", command=self.load_data)
        file_menu.add_command(label="Save Data", command=self.save_data)
        file_menu.add_command(label="Load Models", command=self.load_models)
        file_menu.add_command(label="Save Models", command=self.save_models)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        menubar.add_cascade(label="File", menu=file_menu)

        select_menu = tk.Menu(menubar, tearoff=0)
        select_menu.add_command(label="Select Features",
                                command=self._focus_features)
        select_menu.add_command(label="Select Models",
                                command=self._focus_models)
        menubar.add_cascade(label="Select", menu=select_menu)

        run_menu = tk.Menu(menubar, tearoff=0)
        run_menu.add_command(label="Run", command=self.run_pipeline)
        run_menu.add_command(label="Stop", command=self.stop_pipeline)
        menubar.add_cascade(label="Run", menu=run_menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="About", command=self.show_help)
        menubar.add_cascade(label="Help", menu=help_menu)
        self.root.config(menu=menubar)

    def _build_panels(self):
        frame = tk.Frame(self.root)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.feature_frame = tk.LabelFrame(frame, text="Select Features")
        self.feature_frame.pack(fill=tk.X, pady=5)
        for key, label in FEATURE_LABELS:
            tk.Checkbutton(self.feature_frame, text=label,
                           variable=self.feature_vars[key]).pack(
                               side=tk.LEFT, padx=8)

        self.model_frame = tk.LabelFrame(frame, text="Select Models")
        self.model_frame.pack(fill=tk.X, pady=5)
        reg = tk.LabelFrame(self.model_frame, text="Regression")
        reg.pack(side=tk.LEFT, padx=8, pady=5)
        for kind in model_defs.REGRESSION_MODELS:
            tk.Radiobutton(reg, text=kind, value=kind,
                           variable=self.regression_var).pack(anchor=tk.W)
        clf = tk.LabelFrame(self.model_frame, text="Classification")
        clf.pack(side=tk.LEFT, padx=8, pady=5)
        for kind in model_defs.CLASSIFICATION_MODELS:
            tk.Radiobutton(clf, text=kind, value=kind,
                           variable=self.classification_var).pack(anchor=tk.W)

        buttons = tk.Frame(frame)
        buttons.pack(fill=tk.X, pady=8)
        tk.Button(buttons, text="Run", command=self.run_pipeline).pack(
            side=tk.LEFT, padx=5)
        tk.Button(buttons, text="Stop", command=self.stop_pipeline).pack(
            side=tk.LEFT, padx=5)
        tk.Button(buttons, text="Show EEG Signals",
                  command=self.show_signals).pack(side=tk.LEFT, padx=5)
        tk.Button(buttons, text="Show Features",
                  command=self.show_features).pack(side=tk.LEFT, padx=5)
        tk.Button(buttons, text="Show Evaluations",
                  command=self.show_evaluations).pack(side=tk.LEFT, padx=5)

        self.results = tk.Text(frame, height=16, wrap=tk.WORD)
        self.results.pack(fill=tk.BOTH, expand=True, pady=5)
        self.results.insert(tk.END, HELP_TEXT + "\n")

    def _build_status_bar(self):
        self.status = tk.StringVar(value="Ready. Load a CSV file to begin.")
        bar = tk.Label(self.root, textvariable=self.status,
                       bd=1, relief=tk.SUNKEN, anchor=tk.W)
        bar.pack(side=tk.BOTTOM, fill=tk.X)

    def set_status(self, text):
        self.status.set(text)
        self.progress.put(("status", text))

    def _focus_features(self):
        self.feature_frame.focus_set()
        self.set_status("Select features with the checkbuttons.")

    def _focus_models(self):
        self.model_frame.focus_set()
        self.set_status("Select models with the radiobuttons.")

    def show_help(self):
        messagebox.showinfo("About SSVR BrainBot", HELP_TEXT)

    def load_data(self, path=None):
        path = path or filedialog.askopenfilename(
            title="Load Data", filetypes=[("CSV files", "*.csv")])
        if not path:
            return False
        try:
            self.df = pipeline.load_csv(path)
        except Exception as exc:  # noqa: BLE001 - show the error to the user
            messagebox.showerror("Load failed", str(exc))
            return False
        self.csv_path = path
        columns = pipeline.detect_columns(self.df)
        self.set_status(
            f"Loaded {path}: {len(self.df)} samples, "
            f"{len(columns['eeg'])} EEG channels, "
            f"{len(columns['behavioral'])} behavioral columns.")
        return True

    def save_data(self):
        if self.df is None:
            messagebox.showinfo("Nothing to save", "Load data first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save Data", defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")])
        if path:
            self.df.to_csv(path, index=False)
            self.set_status(f"Saved data to {path}.")

    def save_models(self, path=None):
        if self.result is None:
            messagebox.showinfo("Nothing to save", "Run the pipeline first.")
            return False
        path = path or filedialog.asksaveasfilename(
            title="Save Models", defaultextension=".pkl",
            filetypes=[("Pickle files", "*.pkl")])
        if not path:
            return False
        pipeline.save_models(path, self.result)
        self.set_status(f"Saved models to {path}.")
        return True

    def load_models(self, path=None):
        path = path or filedialog.askopenfilename(
            title="Load Models", filetypes=[("Pickle files", "*.pkl")])
        if not path:
            return False
        loaded = pipeline.load_models(path)
        self.set_status(
            f"Loaded models from {path}: "
            f"regression={loaded['regression_model_name']}, "
            f"classification={loaded['classification_model_name']}.")
        return True

    def run_pipeline(self):
        if self.df is None:
            messagebox.showinfo("No data", "Load a CSV file first.")
            return
        if self.worker is not None and self.worker.is_alive():
            messagebox.showinfo("Already running", "A run is in progress.")
            return
        selected = {key for key, _ in FEATURE_LABELS
                    if self.feature_vars[key].get()}
        if not selected:
            messagebox.showinfo("No features", "Select at least one feature.")
            return
        self.stop_flag.clear()
        self.set_status("Running pipeline...")
        self.worker = threading.Thread(
            target=self._worker_run, args=(selected,), daemon=True)
        self.worker.start()

    def _worker_run(self, selected):
        try:
            result = pipeline.run_pipeline(
                self.df,
                selected_features=selected,
                regression_model=self.regression_var.get(),
                classification_model=self.classification_var.get(),
                stop_flag=self.stop_flag,
            )
        except Exception as exc:  # noqa: BLE001 - report the error to the user
            self.progress.put(("error", str(exc)))
            return
        self.progress.put(("result", result))

    def stop_pipeline(self):
        self.stop_flag.request_stop()
        self.set_status("Stop requested. The worker stops between stages.")

    def _drain_progress(self):
        try:
            while True:
                kind, payload = self.progress.get_nowait()
                if kind == "status":
                    self.status.set(payload)
                elif kind == "error":
                    messagebox.showerror("Run failed", payload)
                    self.set_status("Run failed.")
                elif kind == "result":
                    self._show_result(payload)
        except queue.Empty:
            pass
        self.root.after(100, self._drain_progress)

    def _show_result(self, result):
        if result.get("stopped"):
            self.set_status("Run stopped.")
            return
        self.result = result
        reg = result["regression_metrics"]
        clf = result["classification_metrics"]
        text = (
            f"Regression ({result['regression_model_name']}): "
            f"MSE={reg['mse']:.4f} R-squared={reg['r2']:.4f}\n"
            f"Classification ({result['classification_model_name']}): "
            f"accuracy={clf['accuracy']:.4f} precision={clf['precision']:.4f} "
            f"recall={clf['recall']:.4f} F1={clf['f1']:.4f}\n"
            f"Features: {len(result['feature_names'])} "
            f"Seed: {result['seed']}\n"
        )
        self.results.insert(tk.END, text)
        self.set_status("Run complete.")

    def _plot_window(self, title, figure):
        window = tk.Toplevel(self.root)
        window.title(title)
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(canvas, window).update()
        return window

    def show_signals(self):
        if self.df is None:
            messagebox.showinfo("No data", "Load a CSV file first.")
            return
        columns = pipeline.detect_columns(self.df)
        first_epoch = self.df[self.df[columns["epoch"]] == 0]
        figure, axes = plt.subplots(len(columns["eeg"]), 1, figsize=(8, 6),
                                    sharex=True)
        if len(columns["eeg"]) == 1:
            axes = [axes]
        for ax, col in zip(axes, columns["eeg"]):
            ax.plot(first_epoch["time"], first_epoch[col])
            ax.set_ylabel(col)
        axes[-1].set_xlabel("Time (s)")
        figure.suptitle("EEG signals, first epoch")
        self._plot_window("EEG Signals", figure)

    def show_features(self):
        if self.result is None:
            messagebox.showinfo("No results", "Run the pipeline first.")
            return
        frame = self.result["features"]
        figure, ax = plt.subplots(figsize=(8, 5))
        means = frame.mean().sort_values(ascending=False).head(20)
        means.plot(kind="bar", ax=ax)
        ax.set_ylabel("Mean value")
        ax.set_title("Top 20 features by mean value")
        figure.tight_layout()
        self._plot_window("Features", figure)

    def show_evaluations(self):
        if self.result is None:
            messagebox.showinfo("No results", "Run the pipeline first.")
            return
        reg = self.result["regression_metrics"]
        clf = self.result["classification_metrics"]
        figure, axes = plt.subplots(1, 2, figsize=(9, 4))
        axes[0].scatter(self.result["y_target_test"],
                        self.result["regression_predictions"])
        axes[0].set_xlabel("True target")
        axes[0].set_ylabel("Predicted target")
        axes[0].set_title(f"Regression: R2={reg['r2']:.3f} "
                          f"MSE={reg['mse']:.3f}")
        axes[1].bar(["accuracy", "precision", "recall", "f1"],
                    [clf["accuracy"], clf["precision"], clf["recall"],
                     clf["f1"]])
        axes[1].set_ylim(0, 1)
        axes[1].set_title("Classification metrics")
        figure.tight_layout()
        self._plot_window("Model Evaluations", figure)


def main():
    root = tk.Tk()
    BrainBotGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
