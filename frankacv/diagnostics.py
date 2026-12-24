"""Short, local timing reports. Never retain video, landmarks or pose coordinates."""
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np


class CameraReport:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.path = None
        self.start = None
        self.last = None
        self.times = []
        self.processing = []
        self.ages = []
        self.ticks = []
        self.states = Counter()
        self.stops = Counter()
        self.stalls = 0
        self.stabilized = 0
        self.held_time = 0.
        self.stalled = False
        self.last_stop = ""
        self.active_time = 0.
        self.wait_time = 0.
        self.finished = False

    def status(self, now):
        if self.finished:
            return "Prova terminata. Report salvato in runs" if self.path else "Prova terminata senza report"
        if self.start is None:
            return "Prova webcam in attesa del primo fotogramma"
        return f"Prova webcam in corso   {int(now-self.start)} / 15 s"

    def update(self, s, now, dt):
        if self.finished:
            return
        if s.mode != "camera":
            self.close()
            return
        obs = s.obs
        if obs is None or obs.result_time is None:
            if s.camera.failure:
                self.states["Camera unavailable"] += 1
                self.close()
            return
        if self.start is None:
            self.start = now
            print("Misuro frequenza e tempi per 15 secondi. Nessun video viene salvato.",flush=True)
        if obs.result_time != self.last:
            self.times.append(obs.result_time)
            self.processing.append(obs.result_time-obs.timestamp)
            self.states[obs.reason or "OK"] += 1
            if obs.valid and obs.label_stabilized:
                self.stabilized += 1
            self.last = obs.result_time
        self.ages.append(max(0.,now-obs.timestamp))
        self.ticks.append(dt)
        # Count gaps even if the user was never able to engage the clutch.
        if s.input_error == "Stale input":
            if not self.stalled:
                self.stalls += 1
            self.stalled = True
        else:
            self.stalled = False
        if s.clutch.held:
            self.held_time += dt
        if s.clutch.active:
            self.active_time += dt
            if s.clutch.waiting:
                self.wait_time += dt
        stop = s.clutch.reason if s.clutch.held and not s.clutch.active and not s.pending else ""
        if stop and stop != self.last_stop:
            self.stops[stop] += 1
        self.last_stop = stop
        if now-self.start >= 15:
            self.close()

    def close(self):
        if self.finished:
            return
        self.finished = True
        if not self.times and not self.states:
            return
        rows = [f"Risultati osservati: {len(self.times)}",
                f"Interruzioni del flusso: {self.stalls}",
                f"Etichette stabilizzate: {self.stabilized}",
                f"Comando tenuto premuto (s): {self.held_time:.2f}",
                f"Controllo attivo (s): {self.active_time:.2f}",
                f"Attesa con posa ferma (s): {self.wait_time:.2f}"]
        for label,values in (("Intervallo risultati",np.diff(self.times)),
                             ("Acquisizione - risultato", self.processing),
                             ("Eta fotogramma", self.ages), ("Ciclo controllo",self.ticks)):
            if len(values):
                stats = 1000*np.percentile(values, [50,95,100])
                rows.append(f"{label} (ms, mediana / p95 / max): " + " / ".join(f"{n:.1f}" for n in stats))
        rows.extend([f"Stati: {dict(self.states)}",f"Arresti: {dict(self.stops)}"])
        print(*rows,sep="\n",flush=True)
        try:
            self.directory.mkdir(exist_ok=True,parents=True)
            path = self.directory / datetime.now().strftime("webcam_%Y%m%d_%H%M%S_%f.txt")
            with path.open("x", encoding="utf-8") as out:
                print(*rows,sep="\n",file=out)
            self.path = path
            print("Report locale:",path,flush=True)
        except OSError as exc:
            print("Impossibile salvare il report:",exc,flush=True)
