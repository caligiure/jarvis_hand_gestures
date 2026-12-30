# Jarvis Hand Gestures — Specifica del Sistema

Specifica funzionale e tecnica per il controllo del cursore, delle finestre e dello scroll tramite hand tracking via webcam su Linux (Wayland).

---

## 1. Principi Generali e Controllo del Cursore

* **Punto di tracciamento stabile:** il cursore non segue la punta del dito indice, ma la **nocca alla base dell'indice (landmark MCP, indice `5`)**. Questo evita salti del cursore quando la mano si chiude a pugno o cambia posa per eseguire un click.
* **Filtro anti-tremolio:** le coordinate `(x, y)` della nocca vengono filtrate con un **One Euro Filter** (smoothing adattivo: massimo smorzamento a mano ferma per precisione sui piccoli target, latenza minima nei movimenti rapidi).
* **Area attiva (ROI di controllo):** copre quasi l'intero frame webcam (margine predefinito `4%` per lato, cioè ~92% dell'inquadratura mappato al 100% dello schermo, configurabile via `--active-margin-x` / `--active-margin-y`) per massimizzare la precisione del cursore riducendo l'amplificazione del tremolio.
* **Orientamento speculare:** il feed della webcam viene ribaltato orizzontalmente (effetto specchio) affinché il movimento a destra della mano corrisponda al movimento a destra del cursore.

---

## 2. Mappa delle Gesture (Frequenti vs Speciali)

Le gesture sono divise in due categorie in base alla frequenza d'uso e alla semplicità di riconoscimento:

* **Funzioni frequenti (pose facili, risposta immediata con solo debounce breve):**
  * **Mano aperta (4 dita principali estese)** → **Movimento cursore** (`Move`). Il cursore segue la nocca base dell'indice (`5`) filtrata con One Euro Filter e mappata sull'area attiva.
  * **Pugno chiuso (4 dita principali chiuse)** → **Click sinistro / Drag** (`Drag`). Alla chiusura invia `BTN_LEFT` **down** e lo mantiene premuto finché il pugno resta chiuso (muovendo il pugno trascini finestre/elementi; aprendo la mano invia `BTN_LEFT` **up**). Il tracciamento resta ancorato alla nocca per evitare scatti durante la chiusura.
* **Funzioni speciali (pose più complesse, richiedono mantenimento / hold delay):**
  * **Pollice e indice aperti (forma a "L", medio/anulare/mignolo chiusi)** → **Click destro** (`RightClick`). Richiede di **mantenere la posa per quasi un secondo** (`--special-hold-secs`, default `0.85 s`) affinché l'azione si attivi, evitando falsi positivi durante le brevi transizioni tra mano aperta e pugno. Durante il caricamento il cursore resta fermo sul bersaglio e si riempie l'anello circolare stile JARVIS; al 100% emette un singolo `BTN_RIGHT` (down + up) e non ripete finché non si esce dalla posa.

*(Scroll con 2 dita e modalità pausa sono temporaneamente disattivati per testare al meglio queste 3 funzioni base.)*

---

## 3. Macchina a Stati e Anti-Falsi Positivi

Per garantire un comportamento fluido e privo di sfarfallii tra una posa e l'altra:

1. **Stati principali:**
   * `MOVE` — cursore libero (mano aperta).
   * `DRAG` — pulsante sinistro tenuto premuto (pugno chiuso).
   * `RIGHT_CLICK` — funzione speciale in caricamento o appena attivata (pollice + indice aperti mantenuti per ~0.85 s).
   * `IDLE` — posa intermedia / mano assente (nessun input inviato).
2. **Transizioni pulite:**
   * Se il tracking perde la mano durante `DRAG`, il pulsante sinistro viene rilasciato automaticamente dopo un breve grace period (`180 ms`) per evitare che resti "incastrato" premuto.
   * Ogni cambio di posa frequente richiede stabilità per un minimo di frame consecutivi (`--debounce-frames`, default `2`) prima di cambiare stato.
   * Le funzioni speciali (come il click destro) richiedono un **hold timer continuo** (`--special-hold-secs`, default `0.85 s`) con decadimento rapido quando si esce dalla posa, così le transizioni intermedie non le attivano mai per sbaglio.
   * L'estensione delle dita usa **isteresi** sui landmark 2D nel crop canonico raddrizzato (normalizzati rispetto alla lunghezza del palmo), garantendo immunità al rumore della profondità monoculare `Z` e alla distanza dalla webcam.

---

## 4. Feedback Visivo (HUD stile JARVIS)

* **Indicatore circolare funzioni speciali:** quando viene rilevata una posa speciale (es. *Pollice + Indice* per il click destro), appare un anello radiale trasparente (overlay Wayland click-through) che si riempie progressivamente da `0%` a `100%` durante il tempo di hold, con cambio colore a conferma dell'attivazione.
* **Indicatore di stato leggero:** piccolo reticolo luminoso minimale in alto al centro che cambia colore in base allo stato (`MOVE` ciano, `DRAG` blu, `RIGHT_CLICK` magenta, `IDLE` tenue).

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
