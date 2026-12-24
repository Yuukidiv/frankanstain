# frankanstain · Dal movimento della mano al movimento del robot

[Video con sottotitoli in inglese](docs/media/walkthrough.mp4) · [Trascrizione](docs/WALKTHROUGH.md) · [Codice e architettura](docs/ARCHITECTURE.md)

**frankanstain controlla un braccio Franka Research 3 simulato.** Puoi guidarlo con la webcam, usare la tastiera oppure osservare una sequenza automatica. Il programma non invia comandi a un robot fisico.

Il punto chiave è che **la mano indica dove deve arrivare la pinza, non come piegare il braccio**. Il programma calcola come muovere i sette giunti per portare il punto tra le ganasce nella posizione e nell'orientamento richiesti.

## 1. Prima prova, senza webcam

Su Windows usa Python 3.12 o 3.11 a 64 bit con Tcl/Tk. Al primo avvio, apri PowerShell nella cartella del progetto ed esegui `.\setup.cmd auto`. La configurazione richiede una connessione a Internet per scaricare i pacchetti e i modelli. La webcam rimane spenta.

Per avviare la demo in MuJoCo, esegui `.\MuJoCo-Viewer.cmd`. Se vuoi provare prima i comandi da tastiera con il modello cinematico, esegui il comando seguente.

```powershell
.\run.cmd --backend kinematic --mode manual
```

1. Tieni premuti **Spazio + E** per mezzo secondo. La pinza sale.
2. Rilascia **E**, ma continua a tenere **Spazio**. Premi **C** per chiudere la pinza e **V** per riaprirla.
3. Rilascia **Spazio** per fermare il movimento. Premi **R** per tornare alla posizione iniziale.

Osserva l'**anello bianco** e il **punto verde**. L'anello indica l'obiettivo filtrato, il punto indica dove si trova la pinza nella simulazione. Durante il movimento possono separarsi perché il controllore limita velocità e accelerazione.

## 2. Da dove parte il codice?

[run.cmd](./run.cmd) avvia il pacchetto con `python -m frankanstain` usando l'ambiente virtuale del progetto. Python esegue quindi [__main__.py](./frankanstain/__main__.py). La funzione `main()` legge le opzioni, costruisce il simulatore con `build_sim()` e sceglie tra due percorsi:

- **Uso interattivo:** crea una `Session` e avvia la finestra con `app.run()`.
- **Verifica o esportazione:** chiama `verify()`, che esegue la demo senza aprire la finestra interattiva.

Nel primo caso, [app.py](./frankanstain/app.py) gestisce gli eventi di tastiera e mouse. A intervalli regolari, `Application.tick()` chiama `Session.step(now, dt)`: `now` è il tempo corrente e `dt` è il tempo trascorso dall'ultimo aggiornamento, in secondi.

```mermaid
flowchart TD
  A["Demo, tastiera o webcam"] --> B["Session.input() · Misura della mano"]
  B --> C["Clutch._map() · Obiettivo della pinza"]
  C --> D["Motion._integrate() · Comando dei giunti"]
  D --> E["Kinematics"]
  D --> F["Physics · MuJoCo"]
  E --> G["Confronto fra obiettivo e posizione simulata"]
  F --> G
```

## 3. Tre modi per dare lo stesso comando

In [session.py](./frankanstain/session.py), `Session.input()` restituisce sempre un oggetto `Observation`. Contiene posizione e orientamento della mano, apertura richiesta, istante della misura e informazioni sulla sua validità.

| Modalità | Come viene costruita l'osservazione |
|---|---|
| **1 · Demo** | `demo_obs()` genera una mano virtuale che segue le nove tappe di `COURSE`. Ogni tappa dura 2 secondi. Spazio mette in pausa o riprende la demo. |
| **2 · Tastiera** | I tasti muovono una mano virtuale. Per esempio, con Spazio premuto, E aumenta la sua coordinata Z e Q la diminuisce. |
| **3 · Webcam** | `Camera.sample()` restituisce la misura elaborata dal sistema di visione. |

Questa scelta permette di provare il controllo del braccio senza webcam. Se la demo funziona ma la webcam no, puoi concentrarti prima sull'acquisizione, sulla calibrazione e sulla qualità delle misure.

## 4. Esempio: alzi la mano di 10 cm

### A. La webcam stima la posizione

Avvia [camera.cmd](./camera.cmd). Mostra un solo palmo aperto, rivolto verso l'obiettivo, a circa 50 cm e tienilo fermo finché compare **Pronto**.

In [vision.py](./frankanstain/vision.py), `Tracker.process()` usa MediaPipe per individuare i punti caratteristici della mano. `PalmEstimator.observe()` usa la loro geometria per stimare posizione, orientamento e apertura tra pollice e indice. Una webcam RGB non misura direttamente la profondità: il programma ricava la scala usando la distanza iniziale dichiarata. Se la distanza è sbagliata, anche gli spostamenti stimati possono risultare troppo grandi o troppo piccoli.

### B. Spazio fissa il punto di partenza

In [control.py](./frankanstain/control.py), `Clutch.press()` salva due riferimenti: `anchor`, la misura iniziale della mano, e `base`, la posa iniziale della pinza. È come una frizione: se rilasci Spazio, puoi riposizionare la mano senza trascinare il robot. Alla pressione successiva il riferimento cambia.

**Calibrare e premere Spazio sono due operazioni diverse.** La calibrazione stabilisce la scala delle misure; Spazio stabilisce da dove contare lo spostamento. Usa **K** per ricalibrare se cambi mano o sposti la webcam.

### C. Il controllore calcola l'obiettivo

Con la mappatura predefinita `mirror`, destra corrisponde a **+X**, alto a **+Z** e avvicinamento all'obiettivo a **−Y**. Il metodo `hand_delta()` sottrae la posizione iniziale della mano e converte lo spostamento negli assi del robot. Poi `Clutch._map()` esegue queste due righe:

```python
delta = self.gain * self.hand_delta(obs)
dest = self.base.p + delta
```

Con il guadagno predefinito di 0,5, una salita stimata di 10 cm diventa **0,10 m × 0,5 = 0,05 m**. Se la pinza partiva da Z = 0,30 m, la destinazione sarà Z = 0,35 m. Il filtro avvicina gradualmente l'obiettivo a questa destinazione e ignora variazioni molto piccole per attenuare il tremolio.

La rotazione segue il cambiamento di orientamento del polso e si può bloccare con **O**. L'apertura della pinza, invece, va da 0 a 80 mm. Se alla riattivazione la distanza tra le dita non corrisponde all'apertura attuale, la pinza aspetta che le due misure si avvicinino o si incrocino. Così non si apre di colpo.

### D. Il braccio raggiunge l'obiettivo

Una `Pose` contiene `p` (posizione in metri), `r` (matrice di rotazione 3×3) e `width` (apertura in metri). Il vettore `q`, invece, contiene i sette angoli dei giunti in radianti. Come si passa dalla posa desiderata agli angoli?

1. `Motion.request()` controlla che la posa sia valida, entro lo spazio di lavoro e a non più di 65° dall'orientamento iniziale.
2. `Motion.step()` divide il tempo disponibile in passi di massimo 10 millisecondi.
3. Per ogni passo, `Motion._integrate()` calcola l'errore di posizione e rotazione. Usa il **Jacobiano**, una matrice che descrive come piccoli movimenti di ciascun giunto spostano e ruotano la pinza.
4. Il codice risolve il problema inverso: trova velocità dei giunti che riducono l'errore. Usa uno smorzamento per evitare correzioni eccessive e sfrutta il giunto in più rispetto alle sei componenti del movimento per favorire una postura vicina a quella iniziale.
5. Limita velocità e accelerazione, controlla i limiti dei giunti e i contatti previsti, poi chiama `sim.advance()`. L'apertura delle ganasce viene regolata separatamente.

Questo procedimento si chiama **cinematica inversa differenziale**: il programma ricalcola una piccola correzione a ogni passo, invece di cercare in una volta sola tutti gli angoli finali.

## 5. Perché ci sono due simulatori?

| Opzione | File | Che cosa fa |
|---|---|---|
| `--backend kinematic` | [kinematics.py](./frankanstain/kinematics.py) | Calcola la geometria del braccio dagli angoli e applica direttamente i comandi. Utile per studiare la traiettoria senza il motore fisico. |
| `--backend mujoco` | [physics.py](./frankanstain/physics.py) | Carica il modello FR3, aggiunge la pinza e simula la risposta fisica agli attuatori. La posizione misurata può differire da quella comandata. |

Entrambi offrono operazioni come `evaluate()`, `collision()` e `advance()`. Per questo il controllore può usare lo stesso codice con entrambi. In modalità `auto`, il programma controlla se il modello FR3 è presente e completo prima di scegliere MuJoCo.

## 6. Perché il robot si ferma?

- **La mano sparisce o cambia, oppure la misura è troppo vecchia:** il controllo si disattiva. Mostra di nuovo il palmo, rilascia Spazio e ripremilo quando compare **Pronto**.
- **Il video rallenta brevemente:** il controllore può mantenere la posa in attesa di un nuovo risultato, senza indovinare dove si stia muovendo la mano.
- **Compare “Limite raggiunto”:** dopo un arresto per limite, obiettivo irraggiungibile o contatto previsto, in modalità webcam puoi chiudere la stessa mano a pugno per un secondo per tornare alla posa iniziale. Se era già chiusa, aprila prima. Il semplice contatto tra pollice e indice non basta.

## 7. Come verificare quello che hai capito

Per eseguire le nove tappe senza webcam né interfaccia:

```powershell
.\run.cmd --backend kinematic --verify
```

[validate.py](./frankanstain/validate.py) simula 18 secondi a 60 aggiornamenti al secondo. Alla fine di ogni tappa confronta la posa simulata con quella prevista in `COURSE` e stampa tre errori: posizione in millimetri, orientamento in gradi e apertura in millimetri. **Un PASS verifica la sequenza simulata, non la precisione della webcam.**

Per collegare l'esempio dei 10 cm a un test, apri [test_camera_control.py](./tests/test_camera_control.py) e cerca `test_press_while_calibrating_then_move`. Il test simula una pressione durante la calibrazione, controlla che il braccio resti inizialmente fermo, poi sposta una mano sintetica di 10 cm lungo X e verifica che la pinza avanzi di oltre 4,5 cm.

Per continuare: [comandi e installazione](./README.md) · [approfondimento sulla profondità](./DEPTH.md) · [risultati della demo inclusa](./examples/kinematic/results.md).
