"""EchoSense real-time Flask dashboard server."""

import threading
import time
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_file

from . import config as C
from .backends import load_backend
from .context import ContextProfile
from .engine import EchoEngine
from .privacy import payload_is_safe
from .sources import make_source, SimSource


STATIC = Path(__file__).parent / "static"


class Runtime:
    """
    Runs EchoSense continuously in a background thread.

    The runtime stores only:
      - predicted activity
      - occupancy
      - confidence
      - acoustic event information
      - technical scores
      - dashboard history

    Raw microphone audio is never placed into the API state.
    """

    def __init__(self, backend, src, kind, speed=1.0):
        self.be = backend
        self.src = src
        self.kind = kind
        self.speed = max(0.1, float(speed))

        self.eng = EchoEngine(
            backend,
            ContextProfile(),
            learn=True
        )

        self.lock = threading.Lock()

        self.state = None
        self.events = []
        self.seq = 0

        self.hour = None

        # Activity stability tracking
        self.last_activity = None
        self.candidate_activity = None
        self.candidate_count = 0

        # Runtime statistics
        self.started_at = time.time()
        self.frames_processed = 0
        self.last_update = None

    # ---------------------------------------------------------
    # EVENT LOG
    # ---------------------------------------------------------

    def log(self, tag, text):
        """Store a human-readable event without storing audio."""

        event = {
            "t": time.strftime("%H:%M:%S"),
            "tag": str(tag),
            "text": str(text),
        }

        self.events.insert(0, event)

        # Keep dashboard history small
        del self.events[60:]

    # ---------------------------------------------------------
    # ACTIVITY LOGIC
    # ---------------------------------------------------------

    def update_activity_history(self, activity, state):
        """
        Avoid filling the event log with the same prediction
        every half second.
        """

        if activity == self.candidate_activity:
            self.candidate_count += 1
        else:
            self.candidate_activity = activity
            self.candidate_count = 1

        # Require two consecutive windows
        # before calling it a stable activity change.
        if (
            self.candidate_count >= 2
            and activity != self.last_activity
            and not state.get("alerting", False)
        ):
            occ = state.get("occ_name", "Unknown occupancy")

            self.log(
                "INFO",
                f"Environment detected: {occ} • {activity}"
            )

            self.last_activity = activity

    # ---------------------------------------------------------
    # DASHBOARD STATE
    # ---------------------------------------------------------

    def build_dashboard_state(self, st):
        """
        Convert the engine result into a dashboard-friendly
        JSON object.

        Technical measurements are retained, but the main
        information is expressed in human-readable terms.
        """

        activity = st.get("activity", "unknown")
        confidence = float(st.get("confidence", 0.0))
        occupancy = st.get("occ_name", "Unknown / Non-human")

        status = st.get("status", "MONITORING")
        event = st.get("event", "environment_activity")
        severity = st.get("severity", "low")

        message = st.get(
            "message",
            f"Detected {activity}"
        )

        decision_confidence = float(
            st.get("decision_confidence", confidence)
        )

        reasons = st.get("reasons", [])

        # -----------------------------------------------------
        # MAIN HUMAN-READABLE RESULT
        # -----------------------------------------------------

        what_is_happening = message

        if status == "NORMAL":
            headline = "Environment appears normal"

        elif status == "MONITORING":
            headline = "Monitoring environment"

        elif status == "UNRECOGNIZED":
            headline = "Unrecognized sound pattern"

        elif status == "UNUSUAL":
            headline = "Unusual acoustic event detected"

        else:
            headline = "Environment being analyzed"

        # -----------------------------------------------------
        # SOURCE DESCRIPTION
        # -----------------------------------------------------

        if self.kind == "mic":
            source_name = "Live microphone"

        elif self.kind == "wav":
            source_name = "Audio file"

        else:
            source_name = "Simulation"

        # -----------------------------------------------------
        # TECHNICAL DATA
        # -----------------------------------------------------

        probs = st.get("probs", [])
        expected = st.get("expected", [])

        result = dict(
            # General
            seq=self.seq,
            timestamp=time.strftime("%H:%M:%S"),
            source=self.kind,
            source_name=source_name,
            model=self.be.name,

            # Main interpretation
            status=status,
            headline=headline,
            event=event,
            severity=severity,
            message=what_is_happening,
            reasons=reasons,

            # Prediction
            activity=activity,
            activity_idx=int(st.get("activity_idx", 0)),
            confidence=round(confidence, 3),

            # Decision confidence
            decision_confidence=round(
                decision_confidence,
                3
            ),

            # Occupancy
            occ_idx=int(st.get("occ_idx", 0)),
            occ_name=occupancy,

            # Acoustic interpretation
            suddenness=round(
                float(st.get("suddenness", 0.0)),
                3
            ),
            energy=round(
                float(st.get("energy", 0.0)),
                3
            ),
            peak=round(
                float(st.get("peak", 0.0)),
                3
            ),

            # Technical anomaly scores
            novelty=round(
                float(st.get("novelty", 0.0)),
                3
            ),
            surprise=round(
                float(st.get("surprise", 0.0)),
                3
            ),
            score=round(
                float(st.get("score", 0.0)),
                3
            ),

            # Alert
            raised=bool(st.get("raised", False)),
            alerting=bool(st.get("alerting", False)),
            alert_note=st.get("alert_note", ""),

            # Context
            hour=int(st.get("hour", 0)),
            hour_mode=(
                "auto"
                if self.hour is None
                else "set"
            ),

            # Model probability information
            probs=[
                round(float(v), 3)
                for v in probs
            ],

            expected=[
                round(float(v), 3)
                for v in expected
            ],

            # Performance
            processing_ms=round(
                float(st.get("ms", 0.0)),
                1
            ),

            # Privacy-safe visualization
            env=st.get("env"),
            spec=st.get("spec"),

            # Event history
            events=self.events[:40],
        )

        return result

    # ---------------------------------------------------------
    # MAIN REAL-TIME STEP
    # ---------------------------------------------------------

    def tick(self):

        t0 = time.perf_counter()

        # 0.5 second update interval
        hop = int(C.SR * C.HOP_SEC)

        # Automatically use current hour
        hour = (
            time.localtime().tm_hour
            if self.hour is None
            else self.hour
        )

        # Simulation follows selected hour
        if isinstance(self.src, SimSource):
            self.src.set_hour(hour)

        # Read audio
        audio = self.src.read(hop)

        # Process through EchoSense
        st = self.eng.step(
            audio,
            hour
        )

        if st is not None:

            self.frames_processed += 1
            self.last_update = time.time()

            activity = st.get(
                "activity",
                "unknown"
            )

            # Track stable activity
            self.update_activity_history(
                activity,
                st
            )

            # -------------------------------------------------
            # IMPORTANT EVENT
            # -------------------------------------------------

            if st.get("raised", False):

                note = st.get(
                    "alert_note",
                    "Unusual acoustic event detected."
                )

                self.log(
                    "HIGH",
                    note
                )

            # -------------------------------------------------
            # UNRECOGNIZED SOUND
            # -------------------------------------------------

            elif st.get("status") == "UNRECOGNIZED":

                # Don't write the same event repeatedly
                if (
                    not self.events
                    or self.events[0].get("tag") != "UNRECOGNIZED"
                ):
                    self.log(
                        "WATCH",
                        st.get(
                            "message",
                            "Unrecognized acoustic pattern."
                        )
                    )

            # -------------------------------------------------
            # BUILD API STATE
            # -------------------------------------------------

            with self.lock:

                self.seq += 1

                dashboard = self.build_dashboard_state(
                    st
                )

                dashboard["seq"] = self.seq

                self.state = dashboard

                # -------------------------------------------------
                # PRIVACY CHECK
                # -------------------------------------------------

                assert payload_is_safe(
                    {
                        "env": dashboard.get("env"),
                        "spec": dashboard.get("spec"),
                    }
                )

        # -----------------------------------------------------
        # Simulation/WAV pacing
        # -----------------------------------------------------

        if self.kind != "mic":

            elapsed = (
                time.perf_counter() - t0
            )

            delay = (
                C.HOP_SEC / self.speed
                - elapsed
            )

            if delay > 0:
                time.sleep(delay)

    # ---------------------------------------------------------
    # BACKGROUND LOOP
    # ---------------------------------------------------------

    def loop(self):

        print(
            f"[EchoSense] background engine started "
            f"({self.kind})"
        )

        while True:

            try:
                self.tick()

            except Exception as exc:

                # Do not kill the background engine
                # because of one bad audio window.
                print(
                    "[EchoSense] processing error:",
                    repr(exc)
                )

                time.sleep(0.2)


# =============================================================
# FLASK APPLICATION
# =============================================================

def create_app(rt):

    app = Flask(__name__)

    # ---------------------------------------------------------
    # DASHBOARD
    # ---------------------------------------------------------

    @app.get("/")
    def index():

        return send_file(
            STATIC / "index.html"
        )

    # ---------------------------------------------------------
    # CURRENT STATE
    # ---------------------------------------------------------

    @app.get("/api/state")
    def state():

        with rt.lock:
            s = rt.state

        if s is None:

            return jsonify(
                warming_up=True,
                seq=0,
                source=rt.kind,
                source_name=(
                    "Live microphone"
                    if rt.kind == "mic"
                    else (
                        "Audio file"
                        if rt.kind == "wav"
                        else "Simulation"
                    )
                ),
                model=rt.be.name,
                status="STARTING",
                headline="Starting EchoSense...",
                message=(
                    "Collecting enough sound "
                    "to analyze the environment."
                ),
                activity="waiting",
                confidence=0.0,
                events=[],
            )

        return jsonify(s)

    # ---------------------------------------------------------
    # HEALTH CHECK
    # ---------------------------------------------------------

    @app.get("/api/health")
    def health():

        with rt.lock:
            has_state = rt.state is not None
            seq = rt.seq

        return jsonify(
            ok=True,
            running=True,
            has_state=has_state,
            frames_processed=rt.frames_processed,
            sequence=seq,
            model=rt.be.name,
            source=rt.kind,
            uptime_seconds=round(
                time.time() - rt.started_at,
                1
            ),
        )

    # ---------------------------------------------------------
    # PROJECT INFORMATION
    # ---------------------------------------------------------

    @app.get("/api/info")
    def info():

        return jsonify(
            project="EchoSense",
            description=(
                "Real-time environmental sound "
                "classification and acoustic event detection."
            ),
            activities=C.ACTIVITIES,
            occupancy_levels=C.OCC_NAMES,
            sample_rate=C.SR,
            analysis_window_seconds=round(
                C.WIN_SAMPLES / C.SR,
                2
            ),
            update_interval_seconds=C.HOP_SEC,
            privacy=(
                "Raw audio is processed in memory "
                "and is not stored by the dashboard."
            ),
        )

    # ---------------------------------------------------------
    # SIMULATION CONTROLS
    # ---------------------------------------------------------

    @app.post("/api/control")
    def control():

        if not isinstance(
            rt.src,
            SimSource
        ):

            return jsonify(
                error=(
                    "Simulation controls only work "
                    "with --source sim."
                )
            ), 400

        j = request.get_json(
            silent=True
        ) or {}

        # ---------------------------------------------
        # TIME
        # ---------------------------------------------

        if "hour" in j:

            if j["hour"] in (
                None,
                "auto"
            ):

                rt.hour = None

            else:

                try:
                    rt.hour = (
                        int(j["hour"]) % 24
                    )

                except (
                    TypeError,
                    ValueError
                ):

                    return jsonify(
                        error="Invalid hour."
                    ), 400

        # ---------------------------------------------
        # FORCE ACTIVITY
        # ---------------------------------------------

        if "activity" in j:

            activity = j["activity"]

            if activity not in C.ACTIVITIES:

                return jsonify(
                    error=(
                        f"Unknown activity: {activity}"
                    )
                ), 400

            rt.src.force(
                activity
            )

        # ---------------------------------------------
        # INJECT ANOMALY
        # ---------------------------------------------

        if "inject" in j:

            anomaly = j["inject"]

            if anomaly not in C.ANOMALIES:

                return jsonify(
                    error=(
                        f"Unknown anomaly: {anomaly}"
                    )
                ), 400

            rt.src.inject(
                anomaly
            )

        return jsonify(
            ok=True,
            hour=(
                "auto"
                if rt.hour is None
                else rt.hour
            )
        )

    # ---------------------------------------------------------
    # CLEAR EVENT LOG
    # ---------------------------------------------------------

    @app.post("/api/events/clear")
    def clear_events():

        rt.events.clear()

        return jsonify(
            ok=True
        )

    return app


# =============================================================
# START SERVER
# =============================================================

def run(
    source="sim",
    wav=None,
    backend="auto",
    port=5000,
    speed=1.0,
    device=None
):

    be = load_backend(
        backend
    )

    if be is None:

        sys.exit(
            "No trained model found.\n"
            "Run:\n"
            "  python -m scripts.train_lite\n"
            "or:\n"
            "  python -m scripts.train"
        )

    # Create audio source
    src = make_source(
        source,
        wav,
        device
    )

    # Runtime
    rt = Runtime(
        be,
        src,
        source,
        speed
    )

    # Start processing thread
    thread = threading.Thread(
        target=rt.loop,
        daemon=True,
        name="EchoSenseEngine"
    )

    thread.start()

    print()
    print("=" * 60)
    print("ECHO SENSE")
    print("Real-Time Environmental Sound Intelligence")
    print("=" * 60)
    print(f"Model       : {be.name}")
    print(f"Source      : {source}")
    print(f"Sample rate : {C.SR} Hz")
    print(f"Update      : {C.HOP_SEC} seconds")
    print(f"Activities  : {len(C.ACTIVITIES)}")
    print()
    print(
        f"Open dashboard:"
        f" http://127.0.0.1:{port}"
    )
    print("=" * 60)
    print()

    create_app(
        rt
    ).run(
        host="127.0.0.1",
        port=port,
        threaded=True,
        debug=False
    )
