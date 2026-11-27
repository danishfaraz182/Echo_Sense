# EchoSense

Predicts **room occupancy and activity from ambient sound alone**, and raises an alert when something is
**unusual for the sound or for the hour**. No camera, and no audio is ever stored.

```
mic -> 2 s RAM buffer -> log-mel (64x128) -> CNN+LSTM -> activity (7) + occupancy (4)
                                                  |-> acoustic novelty  (Mahalanobis on the embedding)
                                  hour of day  ----> context surprise  (what is normal at this hour?)
                         fused score = 1-(1-N')(1-S')  ->  alert after 2 consecutive windows >= 0.5
```

## Run it (5 commands)
```bash
pip install -r requirements.txt
python -m scripts.train_lite            # or: python -m scripts.train --epochs 30   (needs torch)
python -m scripts.evaluate              # metrics + figures -> outputs/
python -m scripts.run_live              # open http://127.0.0.1:5000
python -m scripts.run_live --source mic # real microphone (pip install sounddevice)
```
A trained scikit-learn model is already in `models/`, so `python -m scripts.run_live` works immediately.
The first `train`/`evaluate` run generates the synthetic data (~90 s) and caches log-mels in `data/cache/`.
Extras: `python -m scripts.simulate_day` | `python -m scripts.privacy_audit` | `python -m unittest tests.test_echosense -v`

## The dashboard (`echosense/static/index.html`)
- **10-second listening phase** on load (ring + countdown), then "Room baseline learned". No alerts fire during it.
  Change `LISTEN_SECONDS` in the script; "Listen again" re-runs it.
- **Fixed layout, no page scrolling.** The deviation score and graph stay pinned top-right; the event log scrolls in its own card.
- **Smooth motion.** Waveform bars glide, the score number eases, spectrogram scrolls; nothing resizes when sound arrives.
- **Pop-ups:** "1 person detected", "2-3 people detected", "Typing detected", and a red toast for alerts
  (a change must hold for 2 windows, so they do not flicker).
- Works with or without the backend: opened as a plain file it runs a built-in demo simulator.

## Layout
```
echosense/  config  synth  features  dataset  context  ood  backends  engine  sources  privacy  app  static/index.html
scripts/    train  train_lite  evaluate  run_live  simulate_day  privacy_audit
tests/      test_echosense.py   (14 tests)
```

## API (what the dashboard uses)
`GET /api/state` -> activity, probs, occupancy, novelty, surprise, score, alerting/raised, alert_note, expected-at-this-hour,
128-point `env`, 32x64 `spec`, event log (labels only).  `POST /api/control` {hour | activity | inject} (simulator only).

## Results (scikit-learn baseline, synthetic data - see `outputs/results_lite.json`)
Activity accuracy 96.8% (speech vs conversation is the main confusion); fused detector: 0.6% false alarms,
77.5% of acoustic events and 100% of out-of-hours events caught (glass break and scream 100%, door slam weakest).
`simulate_day` raises exactly two alerts: 03:17 typing in an empty-at-night room, 14:27 glass break.

## Honest limitations
- Data is **synthetic**; results prove the method, not real-world accuracy. Drop real `.wav` files in `data/real/<activity>/`
  and use `--real`.
- Occupancy is estimated from sound patterns, not counted; a silent person looks like an empty room.
- Thresholds need calibrating per room. The CNN+LSTM path (`scripts.train`) was written to the deck's architecture
  (386k parameters) but needs PyTorch to run.
