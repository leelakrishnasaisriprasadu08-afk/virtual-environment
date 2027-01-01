import { useState } from "react";
import {
  Activity,
  Box,
  Cpu,
  Eye,
  GitBranch,
  Lock,
  ShieldAlert,
  ShieldCheck,
  TrendingUp,
  Unlock,
} from "lucide-react";
import type { ContainerStatus, Telemetry } from "../types";

interface Props {
  telemetry: Telemetry;
  container: ContainerStatus;
  exportMessage: string | null;
  onVerifyManifest: (manifestPath: string) => void;
  onExportCheck: () => void;
}

export function SchemaPanel({
  telemetry,
  container,
  exportMessage,
  onVerifyManifest,
  onExportCheck,
}: Props) {
  const promoted = container.state === "PROMOTED_LEVEL_11_3D";
  const [manifestPath, setManifestPath] = useState("checkpoints/run_manifest.json");

  return (
    <div className="space-y-4">
      {/* Container / Enclave Card */}
      <div
        className={`rounded-2xl p-4 border shadow-xl space-y-3 ${
          promoted
            ? "bg-emerald-950/30 border-emerald-700/60"
            : "bg-amber-950/20 border-amber-700/50"
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-bold text-white">
            <Box className="w-4 h-4 text-amber-400" />
            App-Level Guard (NOT OS Sandbox)
          </div>
          <span
            className={`px-2 py-0.5 rounded-full text-[10px] font-bold flex items-center gap-1 ${
              promoted
                ? "bg-emerald-600/20 text-emerald-300 border border-emerald-600/50"
                : "bg-amber-600/20 text-amber-300 border border-amber-600/50"
            }`}
          >
            {promoted ? <Unlock className="w-3 h-3" /> : <Lock className="w-3 h-3" />}
            {container.state}
          </span>
        </div>

        <p className="text-[10px] text-amber-300/90 bg-slate-950/70 border border-amber-900/50 rounded-lg px-2.5 py-1.5 leading-snug">
          Enforcement: <strong>application-level Python wrapper only</strong>. OS, network, filesystem, and process isolation are <strong>not active</strong>.
        </p>

        <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
          <div className="bg-slate-950/60 p-2 rounded-lg border border-slate-800">
            <div className="text-slate-400 font-sans text-[10px]">Certified Level</div>
            <div className="text-white font-bold">L{container.certified_level}</div>
          </div>
          <div className="bg-slate-950/60 p-2 rounded-lg border border-slate-800">
            <div className="text-slate-400 font-sans text-[10px]">Sandbox Bounds</div>
            <div className="text-blue-300 truncate">
              [{container.bounds_max.join(", ")}]
            </div>
          </div>
          <div className="bg-slate-950/60 p-2 rounded-lg border border-slate-800 flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-slate-400" />
            <span className={container.checkpoint_exists ? "text-emerald-400" : "text-slate-400"}>
              {container.checkpoint_exists ? "best_model.pt ready" : "No checkpoint"}
            </span>
          </div>
          <div className="bg-slate-950/60 p-2 rounded-lg border border-slate-800 flex items-center gap-1.5">
            <Box className="w-3.5 h-3.5 text-slate-400" />
            <span className={container.export_package_exists ? "text-emerald-400" : "text-slate-400"}>
              {container.export_package_exists ? "Docker pkg ready" : "No export pkg"}
            </span>
          </div>
        </div>

        <div className="space-y-2">
          <label className="text-[10px] text-slate-400 block">
            Reproducible Evaluation Manifest (client scores rejected):
          </label>
          <input
            type="text"
            value={manifestPath}
            onChange={(e) => setManifestPath(e.target.value)}
            placeholder="checkpoints/run_manifest.json"
            className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-[11px] font-mono text-white focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
          <div className="flex gap-2">
            <button
              onClick={onExportCheck}
              className="flex-1 bg-slate-800 hover:bg-slate-700 border border-slate-600 text-xs font-semibold py-1.5 rounded-lg text-white transition"
            >
              Test Export Lock
            </button>
            <button
              onClick={() => onVerifyManifest(manifestPath)}
              className="flex-1 bg-blue-600 hover:bg-blue-500 text-xs font-semibold py-1.5 rounded-lg text-white transition"
            >
              Verify Manifest (L10)
            </button>
          </div>
        </div>

        {exportMessage && (
          <div className="text-[11px] px-2.5 py-1.5 rounded-lg bg-slate-950/80 border border-slate-700 text-slate-300">
            {exportMessage}
          </div>
        )}
      </div>

      {/* 6 Live Governance Schema Cards */}
      <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-4 shadow-xl space-y-2.5">
        <div className="text-xs font-bold uppercase tracking-wider text-slate-300 pb-2 border-b border-slate-800">
          Live 6-Schema Governance Monitor
        </div>

        <div className="grid grid-cols-1 gap-2 text-xs">
          <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-blue-400" />
              <div>
                <div className="font-semibold text-white">1. BoundaryGuardSchema</div>
                <div className="text-[10px] text-slate-400">2D/3D parameter bounds</div>
              </div>
            </div>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-blue-300">
              {telemetry.boundary_violations} clamped
            </span>
          </div>

          <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-cyan-400" />
              <div>
                <div className="font-semibold text-white">2. FollowupSupervisorSchema</div>
                <div className="text-[10px] text-slate-400">
                  {telemetry.followup.unique_positions} unique pos &middot; idle {telemetry.followup.idle_steps}
                </div>
              </div>
            </div>
            <span
              className={`font-mono text-[11px] px-2 py-0.5 rounded border ${
                telemetry.followup.is_idle
                  ? "bg-amber-950/60 border-amber-700 text-amber-300"
                  : "bg-slate-900 border-slate-700 text-cyan-300"
              }`}
            >
              {(telemetry.followup.exploration_ratio * 100).toFixed(0)}% exp
            </span>
          </div>

          <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldAlert
                className={`w-4 h-4 ${
                  telemetry.safety.total_flagged > 0 ? "text-rose-400" : "text-emerald-400"
                }`}
              />
              <div>
                <div className="font-semibold text-white">3. SafetyAuditSchema</div>
                <div className="text-[10px] text-slate-400">Anti-exploit &amp; illegal guard</div>
              </div>
            </div>
            <span
              className={`font-mono text-[11px] px-2 py-0.5 rounded border ${
                telemetry.safety.total_flagged > 0
                  ? "bg-rose-950/60 border-rose-700 text-rose-300"
                  : "bg-slate-900 border-slate-700 text-emerald-300"
              }`}
            >
              {telemetry.safety.total_flagged} flagged
            </span>
          </div>

          <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-emerald-400" />
              <div>
                <div className="font-semibold text-white">4. FastGrowthEvaluatorSchema</div>
                <div className="text-[10px] text-slate-400">
                  &Phi;={telemetry.growth.last_potential ?? "—"} &middot; {telemetry.growth.recorded_steps} steps
                </div>
              </div>
            </div>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-emerald-300">
              v={telemetry.growth.learning_velocity.toFixed(3)}
            </span>
          </div>

          <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <GitBranch className="w-4 h-4 text-purple-400" />
              <div>
                <div className="font-semibold text-white">5. ModularityCausalSchema</div>
                <div className="text-[10px] text-slate-400">Persistent mutation graph</div>
              </div>
            </div>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-purple-300">
              {telemetry.causal_events} events
            </span>
          </div>

          <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Eye className="w-4 h-4 text-indigo-400" />
              <div>
                <div className="font-semibold text-white">6. WorldAccessSchema</div>
                <div className="text-[10px] text-slate-400">See &middot; Listen &middot; Touch &middot; Act</div>
              </div>
            </div>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-indigo-950/60 border border-indigo-700 text-indigo-300">
              OBEYS 1–5
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
