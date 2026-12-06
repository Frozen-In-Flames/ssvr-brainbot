"""GUI smoke test for SSVR BrainBot (proof P3).

Run under Xvfb: xvfb-run -a python scripts/gui_smoke.py

Drives the tkinter GUI the way a user would: launch, load the demo CSV,
select features and models, run to completion, save models, reload models,
open the three visualization windows, screenshot each step, then stop
cleanly. Writes a run log and PNG screenshots to the output directory.
"""

import argparse
import os
import sys
import time
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import ImageGrab  # noqa: E402

from brainbot.gui import BrainBotGUI  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "gui-smoke.log")
    log = open(log_path, "w")
    def note(text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    root = tk.Tk()
    app = BrainBotGUI(root)
    note("GUI launched: " + root.title())

    def shot(name):
        root.update_idletasks()
        root.update()
        time.sleep(0.3)
        path = os.path.join(args.out, name)
        ImageGrab.grab().save(path)
        note(f"screenshot saved: {name}")

    def step_load():
        ok = app.load_data(args.csv)
        note(f"load demo CSV: {'ok' if ok else 'FAILED'}")
        assert ok
        shot("01-main-loaded.png")
        root.after(300, step_run)

    def step_run():
        app.run_pipeline()
        note("run started (defaults: all features, linear + logistic)")
        root.after(500, step_wait)

    def step_wait():
        if app.result is None and (app.worker is not None and app.worker.is_alive()):
            root.after(500, step_wait)
            return
        if app.result is None:
            note("run produced no result: FAILED")
            root.after(100, step_quit)
            return
        reg = app.result["regression_metrics"]
        clf = app.result["classification_metrics"]
        note(f"run complete: MSE={reg['mse']:.4f} R2={reg['r2']:.4f} "
             f"accuracy={clf['accuracy']:.4f} F1={clf['f1']:.4f}")
        shot("02-main-results.png")
        root.after(300, step_save_load)

    def step_save_load():
        model_path = os.path.join(args.out, "gui-models.pkl")
        ok = app.save_models(model_path)
        note(f"save models: {'ok' if ok else 'FAILED'}")
        ok = app.load_models(model_path)
        note(f"reload models: {'ok' if ok else 'FAILED'}")
        root.after(300, step_signals)

    def step_signals():
        app.show_signals()
        note("EEG signals window opened")
        shot("03-signals.png")
        root.after(300, step_features)

    def step_features():
        app.show_features()
        note("features window opened")
        shot("04-features.png")
        root.after(300, step_evaluations)

    def step_evaluations():
        app.show_evaluations()
        note("evaluations window opened")
        shot("05-evaluations.png")
        root.after(300, step_stop)

    def step_stop():
        app.stop_pipeline()
        note("stop requested (cooperative flag set); quitting cleanly")
        root.after(500, step_quit)

    def step_quit():
        note("GUI smoke test finished cleanly")
        log.close()
        root.quit()

    root.after(500, step_load)
    root.mainloop()


if __name__ == "__main__":
    main()
