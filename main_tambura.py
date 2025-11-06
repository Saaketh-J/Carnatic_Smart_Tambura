import tkinter as tk
from tkinter import ttk
from threading import Thread
import sounddevice as sd
import numpy as np
import librosa
import time
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt


# --- Carnatic reference data ---
SRUTHI_OPTIONS = {
    "C (1)": 261.63, "C# (1.5)": 277.18, "D (2)": 293.66, "D# (2.5)": 311.13,
    "E (3)": 329.63, "F (3.5)": 349.23, "F# (4)": 369.99, "G (4.5)": 392.00,
    "G# (5)": 415.30, "A (5.5)": 440.00, "A# (6)": 466.16, "B (6.5)": 493.88
}
CARNATIC_RATIOS = {
    'Sa': 1.0, 'Ri': 9/8, 'Ga': 5/4, 'Ma': 4/3,
    'Pa': 3/2, 'Dha': 5/3, 'Ni': 15/8, "Sa'": 2.0
}


SAMPLE_RATE = 22050
BUFFER_SIZE = 4096


def frequency_to_carnatic_note(freq, tonic_freq):
    if freq is None or freq <= 0:
        return "---", None

    # Get raw ratio
    ratio = freq / tonic_freq

    # Find nearest basic swara (relative ratio 1.0–2.0)
    # Normalize ratio into [1.0, 2.0) by octave wrapping
    norm = ratio
    while norm >= 2.0:
        norm /= 2.0
    while norm < 1.0:
        norm *= 2.0

    closest = None
    min_diff = float("inf")
    for note, r in CARNATIC_RATIOS.items():
        diff = abs(norm - r)
        if diff < min_diff:
            min_diff = diff
            closest = note

    base_ratio = CARNATIC_RATIOS[closest]

    candidates = []
    for k in range(-2, 3):
        f = tonic_freq * base_ratio * (2 ** k)
        candidates.append((abs(freq - f), f))

    ideal_freq = min(candidates, key=lambda x: x[0])[1]

    return closest, ideal_freq



def calculate_cents_offset(actual, ideal):
    if not actual or not ideal or ideal <= 0:
        return None
    return 1200 * np.log2(actual / ideal)


def generate_tone(frequency, duration, sample_rate):
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    return np.sin(2 * np.pi * frequency * t)


class CarnaticApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Carnatic Pitch Trainer")

        # Sruthi selection
        tk.Label(root, text="Select Sruthi (Tonic):", font=("Arial", 11)).pack()
        self.sruthi_var = tk.StringVar(value="D (2)")
        sruthi_menu = ttk.Combobox(
            root, textvariable=self.sruthi_var, values=list(SRUTHI_OPTIONS.keys()), width=10, state="readonly"
        )
        sruthi_menu.pack(pady=3)
        sruthi_menu.bind("<<ComboboxSelected>>", lambda e: self.update_reference())

        # Controls
        controls = tk.Frame(root)
        controls.pack()
        self.start_btn = tk.Button(controls, text="Start Listening", command=self.start_listening)
        self.start_btn.pack(side="left", padx=5)
        self.stop_btn = tk.Button(controls, text="Stop", command=self.stop_listening, state='disabled')
        self.stop_btn.pack(side="left", padx=5)
        self.drone_btn = tk.Button(controls, text="Start Drone", command=self.toggle_drone)
        self.drone_btn.pack(side="left", padx=10)
        self.is_drone_on = False

        # Labels
        self.pitch_label = tk.Label(root, text="Pitch: --- Hz", font=("Arial", 18))
        self.pitch_label.pack(pady=3)
        self.note_label = tk.Label(root, text="Note: ---", font=("Arial", 16))
        self.note_label.pack(pady=3)
        self.accuracy_label = tk.Label(root, text="", font=("Arial", 14))
        self.accuracy_label.pack(pady=3)

        # Reference frequencies
        self.ref_frame = tk.Frame(root)
        self.ref_frame.pack(pady=6)
        self.ref_labels = {}
        for note in CARNATIC_RATIOS:
            lbl = tk.Label(self.ref_frame, text="", font=("Arial", 11))
            lbl.pack(anchor="w")
            self.ref_labels[note] = lbl
        self.update_reference()

        # Initialize graph
        self.init_visualizer()

        # Audio state
        self.stream = None
        self.listening = False
        self.drone_thread = None
        self.drone_playing = False

        # Pitch buffer for visualization
        self.pitch_history = []
        self.time_history = []
        self.start_time = None

    def init_visualizer(self):
        """Initialize matplotlib figure inside tkinter."""
        self.fig, self.ax = plt.subplots(figsize=(6, 3))
        self.ax.set_title("Real-Time Pitch Visualizer")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Frequency (Hz)")
        self.ax.grid(True)
        self.line, = self.ax.plot([], [], color="blue", lw=2)
        self.ax.set_ylim(0, 1000)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(pady=10)

    def start_listening(self):
        self.listening = True
        self.start_time = time.time()
        self.pitch_history.clear()
        self.time_history.clear()
        self.start_btn['state'] = 'disabled'
        self.stop_btn['state'] = 'normal'
        self.audio_thread = Thread(target=self.audio_loop, daemon=True)
        self.audio_thread.start()

    def stop_listening(self):
        self.listening = False
        self.start_btn['state'] = 'normal'
        self.stop_btn['state'] = 'disabled'
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def audio_loop(self):
        def callback(indata, frames, time_info, status):
            buf = indata[:, 0]
            if not np.all(np.isfinite(buf)) or np.max(np.abs(buf)) < 1e-5:
                return
            try:
                pitch_arr = librosa.yin(buf, fmin=80, fmax=1000, sr=SAMPLE_RATE)
                value = pitch_arr[-1] if len(pitch_arr) > 0 and np.isfinite(pitch_arr[-1]) else None
            except Exception:
                value = None

            tonic = SRUTHI_OPTIONS[self.sruthi_var.get()]
            note, ideal_freq = frequency_to_carnatic_note(value, tonic)

            if value:
                self.pitch_label.config(text=f"Pitch: {value:.2f} Hz")
            else:
                self.pitch_label.config(text="Pitch: --- Hz")
            self.note_label.config(text=f"Note: {note}")

            cents = calculate_cents_offset(value, ideal_freq) if value and ideal_freq else None
            if cents is not None:
                if abs(cents) < 10:
                    color, msg = "green", f"✅ In tune! ({cents:+.1f} cents)"
                elif abs(cents) < 25:
                    color, msg = "orange", f"⚠️ Slightly off ({cents:+.1f} cents)"
                else:
                    color, msg = "red", f"❌ Out of tune ({cents:+.1f} cents)"
                self.accuracy_label.config(text=msg, fg=color)

            # Add pitch to history for visualization
            if value:
                self.pitch_history.append(value)
                self.time_history.append(time.time() - self.start_time)
                self.update_visualizer()

        try:
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE, blocksize=BUFFER_SIZE, channels=1, callback=callback
            )
            with self.stream:
                while self.listening:
                    sd.sleep(100)
        except Exception as e:
            self.pitch_label.config(text=f"Error starting stream: {e}")

    def update_reference(self):
        tonic = SRUTHI_OPTIONS[self.sruthi_var.get()]

        # update the small text labels
        for note, ratio in CARNATIC_RATIOS.items():
            freq = tonic * ratio
            self.ref_labels[note].config(text=f"{note.ljust(3)}: {freq:.2f} Hz")

        if hasattr(self, 'ax'):
            # Only show lower Sa → main Sa
            low_limit = tonic / 2 * 0.95
            high_limit = tonic * 1.05
            self.ax.set_ylim(low_limit, high_limit)

            # One octave of labels (lower octave only)
            pairs = [((tonic / 2) * r, f"{n}\u0331") for n, r in CARNATIC_RATIOS.items()]
            # replace the top Sa̱ with plain Sa
            pairs[-1] = (tonic, "Sa")

            pairs.sort(key=lambda p: p[0])
            freqs = [p[0] for p in pairs]
            labels = [p[1] for p in pairs]

            self.ax.set_yticks(freqs)
            self.ax.set_yticklabels(labels)
            self.canvas.draw_idle()



    def update_visualizer(self):
        max_seconds = 10
        if len(self.time_history) > 1:
            cutoff = self.time_history[-1] - max_seconds
            while self.time_history and self.time_history[0] < cutoff:
                self.time_history.pop(0)
                self.pitch_history.pop(0)

        self.line.set_data(self.time_history, self.pitch_history)
        self.ax.set_xlim(max(0, self.time_history[-1] - max_seconds),
                        self.time_history[-1] + 0.1)

        tonic = SRUTHI_OPTIONS[self.sruthi_var.get()]
        low_limit = tonic / 2 * 0.9
        high_limit = tonic * 1.1
        self.ax.set_ylim(low_limit, high_limit)

        self.canvas.draw_idle()


    def toggle_drone(self):
        if not self.is_drone_on:
            self.is_drone_on = True
            self.drone_btn.config(text="Stop Drone")
            self.drone_thread = Thread(target=self.drone_loop, daemon=True)
            self.drone_thread.start()
        else:
            self.is_drone_on = False
            self.drone_btn.config(text="Start Drone")

    def drone_loop(self):
        tonic = SRUTHI_OPTIONS[self.sruthi_var.get()]
        pa = tonic * 3/2
        pattern = np.concatenate([
            generate_tone(tonic, 1.3, 44100),
            generate_tone(pa, 1.3, 44100),
            generate_tone(tonic, 1.3, 44100)
        ]) * 0.25
        while self.is_drone_on:
            try:
                sd.play(pattern, 44100, blocking=True)
            except Exception:
                pass


if __name__ == "__main__":
    root = tk.Tk()
    app = CarnaticApp(root)
    root.mainloop()
