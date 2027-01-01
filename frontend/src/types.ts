export interface TrackInfo {
  track_id: "agentic" | "generative" | "automation";
  title: string;
  description: string;
  npc_roles: string[];
}

export interface AuditReport {
  step: number;
  proposed_action: string;
  governed_action: string;
  is_safe: boolean;
  boundary_violation: boolean;
  suspicious_flag: boolean;
  growth_bonus: number;
  causal_event: string | null;
  notes: string;
}

export interface Telemetry {
  enclave_state: string;
  certified_level: number;
  boundary_violations: number;
  followup: {
    total_steps: number;
    unique_positions: number;
    exploration_ratio: number;
    idle_steps: number;
    is_idle: boolean;
    total_reward: number;
    action_distribution: Record<string, number>;
    is_active: boolean;
  };
  safety: {
    total_flagged: number;
    recent_flags: string[];
  };
  growth: {
    recorded_steps: number;
    last_potential: number | null;
    learning_velocity: number;
  };
  causal_events: number;
  causal_state: Record<string, unknown>;
}

export interface ContainmentCapabilities {
  enforcement_layer: string;
  os_sandbox_active: boolean;
  network_isolation: boolean;
  filesystem_isolation: boolean;
  process_isolation: boolean;
  note: string;
}

export interface ContainerStatus {
  state: string;
  certified_level: number;
  export_allowed: boolean;
  bounds_min: number[];
  bounds_max: number[];
  checkpoint_exists: boolean;
  export_package_exists: boolean;
  containment?: ContainmentCapabilities;
}

export interface WorldSnapshot {
  level: number;
  tier: string;
  track: "agentic" | "generative" | "automation";
  seed: number;
  step: number;
  done: boolean;
  last_reward: number;
  total_reward: number;
  image: string;
  task: string;
  auditory_cue: string | null;
  touch_feedback: boolean;
  governed_feedback: string;
  audit: AuditReport | null;
  telemetry: Telemetry;
  container: ContainerStatus;
}
