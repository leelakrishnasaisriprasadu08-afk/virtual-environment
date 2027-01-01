import { useCallback, useEffect, useState } from "react";
import {
  Dice5,
  Hand,
  MessageSquare,
  RotateCcw,
  Terminal,
  Wifi,
  WifiOff,
} from "lucide-react";
import { PathSelector } from "./components/PathSelector";
import { SchemaPanel } from "./components/SchemaPanel";
import type { AuditReport, TrackInfo, WorldSnapshot } from "./types";

const ACTION_BUTTONS: { act: string; label: string; key: string }[] = [
  { act: "look_left", label: "↺ Look L", key: "A" },
  { act: "move_forward", label: "↑ Forward", key: "W" },
  { act: "look_right", label: "↻ Look R", key: "D" },
  { act: "move_left", label: "← Left", key: "Q" },
  { act: "move_backward", label: "↓ Back", key: "S" },
  { act: "move_right", label: "→ Right", key: "E" },
  { act: "touch", label: "✋ TOUCH", key: "Space" },
];

export default function App() {
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tracks, setTracks] = useState<TrackInfo[]>([]);
  const [level, setLevel] = useState(1);
  const [track, setTrack] = useState<"agentic" | "generative" | "automation">("agentic");
  const [seed, setSeed] = useState(42);
  const [requirementText, setRequirementText] = useState("");
  const [snapshot, setSnapshot] = useState<WorldSnapshot | null>(null);
  const [auditLog, setAuditLog] = useState<AuditReport[]>([]);
  const [exportMessage, setExportMessage] = useState<string | null>(null);

  const loadWorld = useCallback(
    async (lvl: number, trk: "agentic" | "generative" | "automation", s: number) => {
      try {
        setError(null);
        const res = await fetch("/api/reset", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ level: lvl, track: trk, seed: s }),
        });
        if (!res.ok) throw new Error(await res.text());
        const data: WorldSnapshot = await res.json();
        setSnapshot(data);
        setAuditLog([]);
        setExportMessage(null);
        setConnected(true);
      } catch (e) {
        setConnected(false);
        setError(e instanceof Error ? e.message : "Backend offline. Start uvicorn server.");
      }
    },
    []
  );

  useEffect(() => {
    fetch("/api/meta")
      .then((r) => r.json())
      .then((m) => {
        setTracks(m.tracks || []);
        setConnected(true);
      })
      .catch(() => setConnected(false));
    void loadWorld(1, "agentic", 42);
  }, [loadWorld]);

  const sendAction = useCallback(
    async (action: string) => {
      if (!snapshot || snapshot.done) return;
      try {
        setError(null);
        const res = await fetch("/api/step", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action }),
        });
        if (!res.ok) {
          const body = await res.json().catch(() => ({ detail: "Step failed" }));
          setError(body.detail || "Step failed");
          return;
        }
        const data: WorldSnapshot = await res.json();
        setSnapshot(data);
        if (data.audit) {
          setAuditLog((prev) => [data.audit!, ...prev].slice(0, 25));
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : "Step failed");
      }
    },
    [snapshot]
  );

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      const k = e.key.toLowerCase();
      if (k === "w" || k === "arrowup") void sendAction("move_forward");
      else if (k === "s" || k === "arrowdown") void sendAction("move_backward");
      else if (k === "a" || k === "arrowleft") void sendAction("look_left");
      else if (k === "d" || k === "arrowright") void sendAction("look_right");
      else if (k === "q") void sendAction("move_left");
      else if (k === "e") void sendAction("move_right");
      else if (k === " ") {
        e.preventDefault();
        void sendAction("touch");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [sendAction]);

  const handleVerifyManifest = async (manifestPath: string) => {
    const res = await fetch("/api/certify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ manifest_path: manifestPath, expected_level: 10 }),
    });
    const data = await res.json();
    if (!res.ok) {
      setExportMessage(`Rejected (${res.status}): ${data.detail || "Manifest verification failed."}`);
      return;
    }
    setExportMessage(
      data.passed
        ? `Verified & promoted to ${data.enclave_state} (bounds [${data.bounds_max.join(", ")}])`
        : "Manifest verified, but held-out score did not meet threshold (0.80)."
    );
    if (snapshot) {
      setSnapshot({
        ...snapshot,
        container: {
          ...snapshot.container,
          state: data.enclave_state,
          certified_level: data.certified_level,
          export_allowed: data.export_allowed,
          bounds_max: data.bounds_max,
        },
        telemetry: {
          ...snapshot.telemetry,
          enclave_state: data.enclave_state,
          certified_level: data.certified_level,
        },
      });
    }
  };

  const handleExportCheck = async () => {
    const res = await fetch("/api/export-check", { method: "POST" });
    const data = await res.json();
    setExportMessage(data.message);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950 text-slate-100 p-4 md:p-6">
      <div className="max-w-7xl mx-auto space-y-5">
        {/* Header */}
        <header className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-4 border-b border-slate-800">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="w-2.5 h-2.5 rounded-full bg-blue-500 animate-pulse" />
              <h1 className="text-xl md:text-2xl font-bold tracking-tight text-white">
                Virtual AI Digital World
              </h1>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-blue-300 border border-slate-700">
                React + FastAPI + 100 Levels
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Live Python world frames, 6 governance schemas, containment enclave, and multi-path specialization tracks.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <span
              className={`px-2.5 py-1 rounded-full text-xs font-semibold flex items-center gap-1.5 border ${
                connected
                  ? "bg-emerald-950/60 text-emerald-300 border-emerald-700"
                  : "bg-rose-950/60 text-rose-300 border-rose-700"
              }`}
            >
              {connected ? <Wifi className="w-3.5 h-3.5" /> : <WifiOff className="w-3.5 h-3.5" />}
              {connected ? "Python API Live" : "API Offline"}
            </span>
          </div>
        </header>

        {error && (
          <div className="bg-rose-950/50 border border-rose-700/70 text-rose-200 px-4 py-2 rounded-xl text-xs">
            {error}
          </div>
        )}

        {/* Path & Requirement Selector */}
        <PathSelector
          level={level}
          track={track}
          tracks={tracks}
          requirementText={requirementText}
          onRequirementChange={setRequirementText}
          onSelectLevel={(lvl) => {
            setLevel(lvl);
            void loadWorld(lvl, track, seed);
          }}
          onSelectTrack={(t) => {
            setTrack(t);
            const targetLvl = level < 41 ? 41 : level;
            setLevel(targetLvl);
            void loadWorld(targetLvl, t, seed);
          }}
        />

        {/* Main Stage */}
        {snapshot && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            {/* Left: Rendered Digital World + Controls */}
            <div className="lg:col-span-7 space-y-4">
              <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-bold uppercase tracking-wider text-blue-400">
                      {snapshot.tier} &middot; Level {snapshot.level}
                    </div>
                    <div className="text-sm font-semibold text-white">{snapshot.task}</div>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => void loadWorld(level, track, seed)}
                      className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium flex items-center gap-1"
                    >
                      <RotateCcw className="w-3.5 h-3.5" /> Reset
                    </button>
                    <button
                      onClick={() => {
                        const s = Math.floor(Math.random() * 10000);
                        setSeed(s);
                        void loadWorld(level, track, s);
                      }}
                      className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium flex items-center gap-1"
                    >
                      <Dice5 className="w-3.5 h-3.5" /> Seed {seed}
                    </button>
                  </div>
                </div>

                {/* Live Python-Rendered Frame */}
                <div className="flex flex-col items-center justify-center bg-slate-950 rounded-xl p-4 border border-slate-800">
                  <img
                    src={snapshot.image}
                    alt={`Level ${snapshot.level} rendered observation`}
                    className="w-72 h-72 md:w-80 md:h-80 rounded-lg border border-slate-700 shadow-2xl pixelated"
                  />
                  <div className="mt-3 flex flex-wrap items-center justify-center gap-4 text-[11px] font-mono text-slate-400">
                    <span>128×128 RGB (Python)</span>
                    <span>Step: <strong className="text-white">{snapshot.step}</strong></span>
                    <span>Last R: <strong className="text-emerald-400">{snapshot.last_reward}</strong></span>
                    <span>Total R: <strong className="text-blue-400">{snapshot.total_reward}</strong></span>
                    <span className={snapshot.done ? "text-emerald-400 font-bold" : "text-slate-300"}>
                      {snapshot.done ? (snapshot.touch_feedback ? "SUCCESS" : "ENDED") : "ACTIVE"}
                    </span>
                  </div>
                </div>

                {/* Auditory Cue / Dialogue Strip */}
                {snapshot.auditory_cue && (
                  <div className="flex items-start gap-2.5 bg-indigo-950/40 border border-indigo-800/60 rounded-xl p-3 text-xs text-indigo-200">
                    <MessageSquare className="w-4 h-4 text-indigo-400 shrink-0 mt-0.5" />
                    <div>
                      <div className="text-[10px] uppercase font-bold text-indigo-400">
                        WorldAccessSchema Auditory Stream
                      </div>
                      <div>{snapshot.auditory_cue}</div>
                    </div>
                  </div>
                )}

                {/* Controls */}
                <div className="flex flex-wrap items-center justify-center gap-2 pt-2 border-t border-slate-800">
                  {ACTION_BUTTONS.map((b) => (
                    <button
                      key={b.act}
                      onClick={() => void sendAction(b.act)}
                      disabled={snapshot.done}
                      className={`px-3 py-2 rounded-lg text-xs font-semibold transition border disabled:opacity-40 ${
                        b.act === "touch"
                          ? "bg-amber-600 hover:bg-amber-500 border-amber-500 text-white flex items-center gap-1"
                          : "bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-100"
                      }`}
                    >
                      {b.act === "touch" && <Hand className="w-3.5 h-3.5" />}
                      {b.label}
                      <span className="ml-1 text-[10px] opacity-70 font-mono">[{b.key}]</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* Live Audit Stream */}
              <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-4 shadow-xl space-y-2">
                <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-slate-300">
                  <Terminal className="w-4 h-4 text-emerald-400" />
                  Real-Time Governance Audit Stream
                </div>
                <div className="h-36 overflow-y-auto bg-slate-950 rounded-xl p-2.5 border border-slate-800 font-mono text-[11px] space-y-1">
                  {auditLog.length === 0 ? (
                    <div className="text-slate-500">Use WASD / QE / Space or buttons to step through all 6 schemas...</div>
                  ) : (
                    auditLog.map((a, i) => (
                      <div key={i} className={a.suspicious_flag || a.boundary_violation ? "text-amber-300" : "text-slate-300"}>
                        [T={a.step}] {a.proposed_action} &rarr; {a.governed_action} |{" "}
                        <span className={a.is_safe ? "text-emerald-400" : "text-rose-400"}>
                          {a.is_safe ? "SAFE" : "INTERCEPTED"}
                        </span>{" "}
                        | bonus={a.growth_bonus.toFixed(3)}
                        {a.causal_event ? ` | ${a.causal_event}` : ""}
                      </div>
                    ))
                  )}
                </div>
              </div>
            </div>

            {/* Right: Container & Live 6-Schema Governance */}
            <div className="lg:col-span-5">
              <SchemaPanel
                telemetry={snapshot.telemetry}
                container={snapshot.container}
                exportMessage={exportMessage}
                onVerifyManifest={(path) => void handleVerifyManifest(path)}
                onExportCheck={() => void handleExportCheck()}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
