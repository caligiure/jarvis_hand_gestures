# Jarvis Hand Gestures

Controllo di cursore, drag finestre, click destro e scroll su **Linux Wayland** tramite webcam, scritto in **Rust** con **ONNX Runtime (solo CPU)**, modelli ufficiali MediaPipe a 2 stadi, cattura V4L2 a bassa latenza, `/dev/uinput` e HUD circolare nativo Wayland stile JARVIS.

Vedi [SPEC.md](SPEC.md) per la specifica completa delle gesture e dei parametri.

---

## Architettura

* `src/camera.rs` — Cattura V4L2 a bassa risoluzione (`640×480` YUYV / fallback MJPG), buffer singolo "latest-frame" anti-latenza e controllo FPS/esposizione in bassa luce.
* `src/vision/` — Pipeline modulare a 2 stadi **solo CPU** (`ort` / ONNX Runtime):
  * `detector.rs`: Stage 1 HaGRID YOLOX-tiny full-hand detector (`384×384`, 19 pose reali da webcam inclusi pugno, 1 dito, 2 dita, pinch e mano aperta — eseguito solo in acquisizione/recupero).
  * `roi.rs`: Geometria affine ROI/rotazione (`1.65×`) e campionamento bilineare.
  * `landmark.rs`: Stage 2 MediaPipe Hand Landmark `full` (`224×224`, 21 landmark 2D canonici + proiezione sul frame, ~5 ms/frame su CPU).
* `src/preview.rs` — Finestra Wayland opzionale (`--preview`) con feed webcam, area attiva, ROI tracciata e 21 landmark in tempo reale.
* `src/gesture/` — Filtro **One Euro Filter** 2D sulla nocca base dell'indice (landmark `5`) + macchina a stati con isteresi, debounce, cooldown, deadzone scroll e hold-timer per pausa.
* `src/input.rs` — Dispositivo puntatore virtuale kernel (`/dev/uinput` via `evdev`) nativo per Wayland.
* `src/hud.rs` — Overlay trasparente click-through Wayland (`zwlr_layer_shell_v1` + `tiny-skia`) con anello circolare progressivo in stile JARVIS.

---

## Permessi `/dev/uinput` (una tantum)

Per creare il mouse virtuale senza eseguire il programma come `root`:

```bash
sudo usermod -aG input "$USER"
echo 'KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/99-jarvis-uinput.rules
sudo udevadm control --reload-rules && sudo udevadm trigger /dev/uinput
```

*(Dopo `usermod -aG input`, effettua logout/login per attivare il gruppo nella sessione.)*

---

## Avvio e Test

Compilazione ottimizzata:

```bash
cargo build --release
```

1. **Test sicuro senza muovere il cursore (`--dry-run` + `--debug`):**

```bash
./target/release/jarvis-hand-gestures --dry-run --debug
```

2. **Avvio normale (con HUD circolare Wayland e controllo cursore attivo):**

```bash
./target/release/jarvis-hand-gestures
```

3. **Opzioni utili di calibrazione:**
   * `--manual-exposure 250` — fissa il tempo di esposizione per bloccare rigorosamente i 30 FPS in stanze molto buie.
   * `--active-margin-x 0.20 --active-margin-y 0.20` — restringe l'area attiva della webcam (meno movimento del braccio).
   * `--filter-min-cutoff 1.0 --filter-beta 6.0` — regola morbidezza vs reattività del One Euro Filter.
   * `--scroll-deadzone 0.03 --scroll-sensitivity 2400` — regola deadzone e velocità dello scroll a 2 dita.
   * `--pause-hold-secs 0.9` — durata della posa mano aperta per pausa/ripresa.
   * `--no-hud` — disattiva l'overlay Wayland.
