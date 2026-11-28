// Sports Tech UI Design System Colors
export const COLORS = {
  // Backgrounds
  background: '#0a0f1d',
  card: '#131d36',
  cardSecondary: '#1a2649',
  surface: '#1e293b',
  overlay: 'rgba(10, 15, 29, 0.85)',

  // Brand Accents
  primary: '#3b82f6',        // Electric Blue
  primaryDark: '#1d4ed8',
  secondary: '#f59e0b',      // Bright Amber / Gold
  accent: '#10b981',         // Neon Emerald Green
  destructive: '#ef4444',    // Bright Red
  purple: '#8b5cf6',         // Cyber Purple

  // Tactical Category Identifiers
  attack: '#f59e0b',         // Coordinated Attack (Electric Orange)
  defense: '#10b981',        // Coordinated Defense (Emerald Green)
  support: '#ec4899',        // Delayed Support (Hot Pink)
  breakdown: '#a855f7',      // Spacing Breakdown (Cyber Purple)
  unclassified: '#64748b',   // Slate Gray

  // Typography
  textPrimary: '#f8fafc',
  textSecondary: '#94a3b8',
  textMuted: '#64748b',
  textInverse: '#0f172a',

  // Borders & Accents
  border: '#1e293b',
  borderHighlight: '#334155',
  borderActive: '#3b82f6',

  // Status
  online: '#22c55e',
  offline: '#ef4444',
  warning: '#eab308',
  spikeHigh: '#f97316',
};

export const TACTIC_THEMES: Record<string, { label: string; color: string; bg: string; icon: string }> = {
  'Coordinated Attack': {
    label: 'Coordinated Attack',
    color: '#f59e0b',
    bg: 'rgba(245, 158, 11, 0.15)',
    icon: 'zap',
  },
  'Coordinated Defense': {
    label: 'Coordinated Defense',
    color: '#10b981',
    bg: 'rgba(16, 185, 129, 0.15)',
    icon: 'shield',
  },
  'Delayed Support': {
    label: 'Delayed Support',
    color: '#ec4899',
    bg: 'rgba(236, 72, 153, 0.15)',
    icon: 'clock',
  },
  'Spacing Breakdown': {
    label: 'Spacing Breakdown',
    color: '#a855f7',
    bg: 'rgba(168, 85, 247, 0.15)',
    icon: 'alert-triangle',
  },
};

