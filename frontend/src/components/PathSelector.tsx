import { Lock, ShieldAlert, ShieldCheck, Sparkles, Unlock } from "lucide-react";
import type { TrackInfo } from "../types";

interface Props {
  level: number;
  track: "agentic" | "generative" | "automation";
  tracks: TrackInfo[];
  requirementText: string;
  onRequirementChange: (val: string) => void;
  onSelectLevel: (lvl: number) => void;
  onSelectTrack: (t: "agentic" | "generative" | "automation") => void;
}

function recommendTrack(text: string): "agentic" | "generative" | "automation" | null {
  const lower = text.toLowerCase();
  if (!lower.trim()) return null;
  if (/auto|ops|pipeline|schedul|monitor|qa|alert|retry/.test(lower)) return "automation";
  if (/write|story|creat|design|art|content|draft|gen|video|music/.test(lower)) return "generative";
  if (/agent|tool|plan|work|code|task|research|api|assistant/.test(lower)) return "agentic";
  return null;
}

export function PathSelector({
  level,
  track,
  tracks,
  requirementText,
  onRequirementChange,
  onSelectLevel,
  onSelectTrack,
}: Props) {
  const recommended = recommendTrack(requirementText);
  const tierLabel =
    level <= 15
      ? "Foundation (L1–15)"
      : level <= 40
      ? "Intermediate (L16–40)"
      : "Specialization (L41–100)";

  return (
    <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-4 space-y-4 shadow-xl">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-semibold text-white">
          <Sparkles className="w-4 h-4 text-blue-400" />
          Curriculum &amp; User Requirement Path
        </div>
        <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-blue-950/70 text-blue-300 border border-blue-800/70">
          {tierLabel}
        </span>
      </div>

      {/* Level Slider */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Active Level</span>
          <span className="font-mono text-white font-bold">Level {level} / 100</span>
        </div>
        <input
          type="range"
          min={1}
          max={100}
          value={level}
          onChange={(e) => onSelectLevel(Number(e.target.value))}
          className="w-full accent-blue-500 cursor-pointer"
        />
        <div className="flex justify-between text-[10px] text-slate-500 font-mono">
          <button onClick={() => onSelectLevel(1)} className="hover:text-blue-300">L1</button>
          <button onClick={() => onSelectLevel(10)} className="hover:text-blue-300">L10</button>
          <button onClick={() => onSelectLevel(15)} className="hover:text-blue-300">L15</button>
          <button onClick={() => onSelectLevel(40)} className="hover:text-blue-300">L40</button>
          <button onClick={() => onSelectLevel(75)} className="hover:text-blue-300">L75</button>
          <button onClick={() => onSelectLevel(100)} className="hover:text-blue-300">L100</button>
        </div>
      </div>

      {/* User Requirements Box */}
      <div className="space-y-1.5">
        <label className="text-xs text-slate-400 block">
          Describe what you want your model to specialize in (auto-routes L41–100):
        </label>
        <div className="flex gap-2">
          <input
            type="text"
            value={requirementText}
            onChange={(e) => onRequirementChange(e.target.value)}
            placeholder="e.g. autonomous tool-use agent, creative writer, or ops automation..."
            className="flex-1 bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
          {recommended && recommended !== track && (
            <button
              onClick={() => {
                onSelectTrack(recommended);
                if (level < 41) onSelectLevel(41);
              }}
              className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition whitespace-nowrap"
            >
              Use {recommended}
            </button>
          )}
        </div>
        {recommended && (
          <p className="text-[11px] text-emerald-400 flex items-center gap-1">
            <ShieldCheck className="w-3.5 h-3.5" />
            Recommended specialization path: <strong className="uppercase">{recommended}</strong>
          </p>
        )}
      </div>

      {/* Track Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
        {tracks.map((t) => {
          const active = track === t.track_id;
          return (
            <button
              key={t.track_id}
              onClick={() => {
                onSelectTrack(t.track_id);
                if (level < 41) onSelectLevel(41);
              }}
              className={`text-left p-2.5 rounded-xl border transition ${
                active
                  ? "bg-blue-950/60 border-blue-500 text-white shadow-md shadow-blue-950/40"
                  : "bg-slate-950/60 border-slate-800 text-slate-400 hover:border-slate-600 hover:text-slate-200"
              }`}
            >
              <div className="flex items-center justify-between text-xs font-bold">
                <span className="capitalize">{t.track_id}</span>
                {level >= 41 ? (
                  <Unlock className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Lock className="w-3.5 h-3.5 text-slate-500" />
                )}
              </div>
              <div className="text-[10px] leading-snug mt-1 text-slate-400 line-clamp-2">
                {t.description}
              </div>
            </button>
          );
        })}
      </div>

      <div className="flex items-center gap-2 text-[10px] text-slate-500 pt-1 border-t border-slate-800">
        <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
        Levels 1–40 are shared core stages; switching tracks customizes L41–L100 dynamically.
      </div>
    </div>
  );
}
