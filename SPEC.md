# Jarvis Hand Gestures — Specifica del Sistema

Specifica funzionale e tecnica per il controllo del cursore, delle finestre e dello scroll tramite hand tracking via webcam su Linux (Wayland).

---

## 1. Principi Generali e Controllo del Cursore

* **Punto di tracciamento stabile:** il cursore non segue la punta del dito indice, ma la **nocca alla base dell'indice (landmark MCP, indice `5`)**. Questo evita salti del cursore quando la mano si chiude a pugno o cambia posa per eseguire un click.
* **Filtro anti-tremolio:** le coordinate `(x, y)` della nocca vengono filtrate con un **One Euro Filter** (smoothing adattivo: massimo smorzamento a mano ferma per precisione sui piccoli target, latenza minima nei movimenti rapidi).
* **Area attiva (ROI di controllo):** copre quasi l'intero frame webcam (margine predefinito `4%` per lato, cioè ~92% dell'inquadratura mappato al 100% dello schermo, configurabile via `--active-margin-x` / `--active-margin-y`) per massimizzare la precisione del cursore riducendo l'amplificazione del tremolio.
* **Orientamento speculare:** il feed della webcam viene ribaltato orizzontalmente (effetto specchio) affinché il movimento a destra della mano corrisponda al movimento a destra del cursore.

---

## 2. Mappa delle Gesture

| # | Gesture | Azione OS | Comportamento e Regole di Stabilità |
|---|---|---|---|
| 1 | **1 dito (indice esteso)** | Movimento cursore | Modalità puntamento attiva. Il cursore segue la nocca base dell'indice filtrata (One Euro Filter) mappata sull'area attiva. |
| 2 | **Pugno chiuso** | Click sinistro premuto + Drag | Alla transizione verso il pugno invia `BTN_LEFT` **down** e lo mantiene premuto finché il pugno resta chiuso. Muovere il pugno sposta il cursore mantenendo il pulsante premuto (drag continuo di finestre/selezione). All'apertura del pugno invia `BTN_LEFT` **up**. Il tracciamento resta ancorato alla nocca per evitare scatti durante la chiusura. |
| 3 | **Pinch pollice + medio** | Click destro | Unire le punte di pollice e medio (distanza normalizzata sotto soglia di attivazione) genera un singolo click di `BTN_RIGHT` (down + up). Prevede **isteresi** (soglia di rilascio più ampia della soglia di attivazione), **debounce** (~100–150 ms) e **cooldown** per evitare doppi click o attivazioni accidentali in transizione. |
| 4 | **2 dita (indice + medio estesi) su/giù** | Scroll verticale | Attiva la modalità scroll. Usa uno **scroll relativo** rispetto alla posizione Y registrata all'ingresso nella gesture, con una **deadzone** iniziale attorno al punto di ancoraggio per impedire scorrimenti involontari. Emula lo scorrimento fluido della rotella/touchpad (es. `REL_WHEEL_HI_RES`). |
| 5 | **Mano aperta (5 dita estese)** | Pausa / Riattivazione (toggle) | Alterna lo stato del sistema tra `ATTIVO` e `IN_PAUSA`. Per prevenire attivazioni involontarie, richiede un **delay di mantenimento (hold)** configurabile (~0.8–1.0 s) durante il quale viene mostrato un **indicatore circolare che si riempie in stile JARVIS**. Al completamento del cerchio lo stato commuta ed entra in cooldown finché la mano non esce dalla posa. |

---

## 3. Macchina a Stati e Anti-Falsi Positivi

Per garantire un comportamento fluido e privo di sfarfallii tra una posa e l'altra:

1. **Stati principali:**
   * `PAUSED` — nessuna azione di input inviata al sistema; resta attivo solo il rilevamento della posa *Mano aperta* (con hold-timer) per la riattivazione.
   * `MOVE` — cursore libero (1 dito).
   * `DRAG` — pulsante sinistro tenuto premuto (pugno chiuso).
   * `SCROLL` — scorrimento verticale attivo (2 dita).
   * `RIGHT_CLICK` — evento impulsivo (pinch pollice + medio), poi ritorno immediato allo stato precedente.
2. **Transizioni pulite:**
   * Se il tracking perde la mano durante `DRAG`, il pulsante sinistro viene rilasciato automaticamente dopo un breve grace period (es. 150–200 ms) per evitare che resti "incastrato" premuto.
   * Ogni cambio di posa richiede stabilità per un minimo di frame consecutivi (debounce) prima di cambiare stato.
   * Le soglie di apertura/chiusura delle dita e del pinch usano **isteresi** (soglia di ingresso diversa dalla soglia di uscita) e sono **normalizzate rispetto alla dimensione della mano** (es. distanza polso → nocca medio) o calcolate sui **world landmarks 3D**, così funzionano alla stessa maniera sia vicino sia lontano dalla webcam.

---

## 4. Feedback Visivo (HUD stile JARVIS)

* **Indicatore circolare di pausa/ripresa:** quando la mano aperta viene rilevata, appare un anello radiale trasparente (overlay Wayland) che si riempie progressivamente da `0%` a `100%` durante il tempo di hold, con cambio colore/stato a conferma della commutazione (`ATTIVO` ↔ `IN PAUSA`).
* **Indicatore di stato leggero (opzionale/minimale):** piccolo badge o icona in tray/overlay per riconoscere a colpo d'occhio lo stato corrente (`ATTIVO`, `PAUSA`, `DRAG`, `SCROLL`).

---

## 5. Backend di Input di Sistema (Linux / Wayland)

* **Dispositivo virtuale kernel (`/dev/uinput`):** il programma crea un dispositivo di input virtuale a livello kernel per garantire compatibilità nativa con Wayland (e XWayland), bassa latenza e pieno supporto a:
  * movimento cursore (assoluto o relativo fluido),
  * pressione continua `BTN_LEFT` (drag),
  * click singolo `BTN_RIGHT`,
  * scroll fluido ad alta risoluzione (`REL_WHEEL_HI_RES` / `REL_WHEEL`).
* **Permessi:** accesso a `/dev/uinput` configurato tramite regola `udev` dedicata e appartenenza dell'utente al gruppo `input` (senza eseguire l'intera applicazione come `root`).

---

## 6. Stack Tecnologico, Computer Vision e Acquisizione Video

* **Linguaggio:** **Rust** fin dal giorno 1 (binario nativo leggero, assenza di GC/GIL, bassa latenza e basso consumo di RAM in background).
* **Motore di inferenza (solo CPU):** **`ort` (ONNX Runtime)** configurato **esclusivamente su CPU** (execution provider CPU con thread limitati e controllati), in modo da non risvegliare né occupare la GPU dedicata su sistemi con grafica ibrida.
* **Pipeline Computer Vision a 2 stadi (modulare):**
  1. **Stadio 1 — Hand Detector (HaGRID YOLOX-tiny ONNX, `384×384`):** eseguito solo quando nessuna mano è attualmente tracciata (o la confidenza di tracking scende sotto soglia). Addestrato sul dataset HaGRID (19 pose reali da webcam: pugno, 1 dito, 2 dita, pinch, mano aperta, dorso/angolazioni), individua la mano in qualsiasi posa senza richiedere il palmo piatto aperto.
  2. **Stadio 2 — MediaPipe Hand Landmark (`full`, `224×224`):** eseguito sul crop ruotato della ROI della mano (~5 ms su CPU) per estrarre i 21 landmark nel frame canonico raddrizzato e ricalcolare la ROI del frame successivo (tracking continuo senza rieseguire lo Stadio 1).
* **Acquisizione webcam a bassa latenza (V4L2):**
  * **Cattura a bassa risoluzione:** acquisizione a risoluzione contenuta (es. `640×480`, configurabile fino a `1280×720`) a `30–60 FPS` (preferendo formati rapidi come `MJPEG`/`NV12`), evitando risoluzioni elevate inutili ai fini del landmarking.
  * **Zero accumulo di buffer fotocamera:** lettura V4L2 con **buffer singolo** (o drain/sovrascrittura immediata dei frame vecchi in un thread di cattura dedicato) così la pipeline elabora sempre e solo l'ultimo frame acquisito, eliminando la latenza da coda.
  * **FPS costanti anche con poca luce:** disabilitazione della priorità automatica di esposizione che sacrifica il frame rate in condizioni di scarsa illuminazione (es. impostazione del controllo V4L2 `V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0` / frame interval fisso dove supportato dalla webcam), per evitare cali di FPS e *motion blur* che degradano la precisione dei landmark.

---

## 7. Requisiti Non Funzionali

* **Bassa latenza end-to-end:** obiettivo `< 30–40 ms` dal movimento fisico al movimento del cursore.
* **Alta affidabilità:** falsi positivi ridotti al minimo tramite modello `full`, confidenza di tracking elevata, isteresi, debounce e world landmarks 3D.
* **Impatto contenuto sulle risorse:** pensato per girare in background come demone di sistema, **solo su CPU**, mantenendo consumi di CPU e RAM minimi e lasciando completamente libera/inattiva la GPU dedicata.
