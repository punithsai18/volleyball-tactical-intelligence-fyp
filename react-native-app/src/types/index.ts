export type TacticalClass =
  | 'Coordinated Attack'
  | 'Coordinated Defense'
  | 'Delayed Support'
  | 'Spacing Breakdown'
  | 'Unclassified';

export interface TacticalWindow {
  second: number;
  window_idx: number;
  tactic: TacticalClass;
  confidence: number;
  entropy: number;
  color: string;
}

export interface AnalysisSummary {
  players_tracked: string;
  tracking_coverage: string;
  team_movement: string;
  average_players: number;
  ball_coverage: string;
  peak_ball_speed: string;
}

export interface TacticalAnalysisResult {
  output_video_url: string;
  output_filename: string;
  processed_frames: number;
  duration_sec: number;
  fps: number;
  processing_time_sec: number;
  dominant_tactic: TacticalClass;
  dominant_color: string;
  model_used: string;
  windows: TacticalWindow[];
  analysis_summary: AnalysisSummary;
  filename?: string;
}

export interface VideoAsset {
  uri: string;
  filename: string;
  fileSize?: number;
  duration?: number;
  width?: number;
  height?: number;
}

export interface ModelOption {
  key: string;
  name: string;
  type: string;
  accuracy: string;
  rank: number;
  badge?: string;
  description: string;
}

export interface ProcessingProgress {
  stage: 'uploading' | 'detecting' | 'tracking' | 'classifying' | 'rendering' | 'complete';
  percentage: number;
  message: string;
  detail?: string;
}

export type RootStackParamList = {
  Upload: undefined;
  Processing: {
    video: VideoAsset;
    modelKey: string;
    maxDuration: number;
  };
  Results: {
    result: TacticalAnalysisResult;
    sourceVideoName: string;
  };
};

