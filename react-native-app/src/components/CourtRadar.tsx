import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import Svg, { Rect, Line, Circle, Text as SvgText, G } from 'react-native-svg';
import { COLORS } from '../theme/colors';

interface PlayerPos {
  id: string;
  role: string;
  x: number; // 0 to 9m
  y: number; // 9m to 18m (near court)
  isLibero?: boolean;
}

interface CourtRadarProps {
  players?: PlayerPos[];
  ball?: { x: number; y: number };
  highlightTactic?: string;
}

export const CourtRadar: React.FC<CourtRadarProps> = ({
  players,
  ball,
  highlightTactic,
}) => {
  // Court dimensions in SVG viewBox: 9m wide x 18m long
  // Scale to 220px width x 280px height
  const svgWidth = 260;
  const svgHeight = 240;

  // Coordinate mapper from court meters (0-9m X, 0-18m Y) to SVG pixels
  // We focus primarily on the near court (Y: 9m to 18m)
  const mapX = (mX: number) => 25 + (mX / 9.0) * (svgWidth - 50);
  const mapY = (mY: number) => {
    // 9m (net) to 18m (baseline) mapped to height range 30 -> 210
    const clampedY = Math.max(9.0, Math.min(18.0, mY));
    return 30 + ((clampedY - 9.0) / 9.0) * (svgHeight - 60);
  };

  // Default regulation 6-player formation positions if not provided
  const defaultPlayers: PlayerPos[] = [
    { id: 'P1', role: 'SETTER', x: 7.2, y: 10.5 },
    { id: 'P2', role: 'SPIKER', x: 2.1, y: 10.2 },
    { id: 'P3', role: 'MIDDLE', x: 4.5, y: 11.0 },
    { id: 'P4', role: 'OPPOSITE', x: 1.8, y: 15.5 },
    { id: 'P5', role: 'DEFENDER', x: 4.5, y: 16.2 },
    { id: 'P6', role: 'LIBERO', x: 7.0, y: 15.8, isLibero: true },
  ];

  const activePlayers = players && players.length === 6 ? players : defaultPlayers;
  const activeBall = ball || { x: 3.2, y: 10.1 };

  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.title}>2D TACTICAL COURT RADAR</Text>
        <Text style={styles.subtitle}>NEAR COURT (OUR TEAM • 6 PLAYERS)</Text>
      </View>

      <View style={styles.svgWrapper}>
        <Svg width={svgWidth} height={svgHeight} viewBox={`0 0 ${svgWidth} ${svgHeight}`}>
          {/* Court Wood / Taraflex Surface */}
          <Rect
            x="25"
            y="30"
            width={svgWidth - 50}
            height={svgHeight - 60}
            fill="#1e293b"
            stroke="#f8fafc"
            strokeWidth="2.5"
            rx="4"
          />

          {/* NET LINE (Top Boundary / Net at 9m) */}
          <Line
            x1="20"
            y1="30"
            x2={svgWidth - 20}
            y2="30"
            stroke="#38bdf8"
            strokeWidth="4"
          />
          <SvgText
            x={svgWidth / 2}
            y="22"
            fill="#38bdf8"
            fontSize="10"
            fontWeight="bold"
            textAnchor="middle"
          >
            NET / CENTER LINE (0m)
          </SvgText>

          {/* ATTACK 3-METER LINE */}
          <Line
            x1="25"
            y1={mapY(12.0)}
            x2={svgWidth - 25}
            y2={mapY(12.0)}
            stroke="#94a3b8"
            strokeWidth="1.5"
            strokeDasharray="4 4"
          />
          <SvgText
            x={svgWidth - 28}
            y={mapY(12.0) - 4}
            fill="#94a3b8"
            fontSize="8"
            textAnchor="end"
          >
            3M ATTACK LINE
          </SvgText>

          {/* BACK COURT BASELINE */}
          <SvgText
            x={svgWidth / 2}
            y={svgHeight - 16}
            fill="#64748b"
            fontSize="9"
            textAnchor="middle"
          >
            SERVICE BASELINE (9m)
          </SvgText>

          {/* Players */}
          {activePlayers.map((p, idx) => {
            const px = mapX(p.x);
            const py = mapY(p.y);
            const isLibero = p.isLibero;
            const fillColor = isLibero ? '#f8fafc' : '#ef4444';
            const strokeColor = isLibero ? '#3b82f6' : '#f59e0b';

            return (
              <G key={p.id || idx}>
                {/* Tactical Halo */}
                <Circle cx={px} cy={py} r="13" fill="rgba(239, 68, 68, 0.2)" />
                {/* Player Dot */}
                <Circle
                  cx={px}
                  cy={py}
                  r="9"
                  fill={fillColor}
                  stroke={strokeColor}
                  strokeWidth="2"
                />
                {/* Player Label */}
                <SvgText
                  x={px}
                  y={py + 3.5}
                  fill={isLibero ? '#0f172a' : '#ffffff'}
                  fontSize="8.5"
                  fontWeight="bold"
                  textAnchor="middle"
                >
                  {p.id}
                </SvgText>
                {/* Role text below player */}
                <SvgText
                  x={px}
                  y={py + 16}
                  fill="#94a3b8"
                  fontSize="7"
                  fontWeight="bold"
                  textAnchor="middle"
                >
                  {p.role}
                </SvgText>
              </G>
            );
          })}

          {/* Ball Indicator */}
          {activeBall && (
            <G>
              <Circle
                cx={mapX(activeBall.x)}
                cy={mapY(activeBall.y)}
                r="10"
                fill="rgba(245, 158, 11, 0.35)"
              />
              <Circle
                cx={mapX(activeBall.x)}
                cy={mapY(activeBall.y)}
                r="5.5"
                fill="#fbbf24"
                stroke="#ffffff"
                strokeWidth="1.5"
              />
            </G>
          )}
        </Svg>
      </View>

      <View style={styles.legendRow}>
        <View style={styles.legendItem}>
          <View style={[styles.dot, { backgroundColor: '#ef4444' }]} />
          <Text style={styles.legendText}>Our Team (Red)</Text>
        </View>
        <View style={styles.legendItem}>
          <View style={[styles.dot, { backgroundColor: '#ffffff', borderColor: '#3b82f6', borderWidth: 1 }]} />
          <Text style={styles.legendText}>Libero (Shoji #22)</Text>
        </View>
        <View style={styles.legendItem}>
          <View style={[styles.dot, { backgroundColor: '#fbbf24' }]} />
          <Text style={styles.legendText}>Ball Position</Text>
        </View>
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    backgroundColor: COLORS.card,
    borderRadius: 16,
    padding: 14,
    borderWidth: 1,
    borderColor: COLORS.border,
    alignItems: 'center',
    marginVertical: 8,
  },
  header: {
    alignItems: 'center',
    marginBottom: 6,
  },
  title: {
    color: COLORS.textPrimary,
    fontSize: 13,
    fontWeight: '800',
    letterSpacing: 0.8,
  },
  subtitle: {
    color: COLORS.textMuted,
    fontSize: 10,
    marginTop: 2,
  },
  svgWrapper: {
    marginVertical: 6,
    alignItems: 'center',
    justifyContent: 'center',
  },
  legendRow: {
    flexDirection: 'row',
    justifyContent: 'space-around',
    width: '100%',
    paddingTop: 8,
    borderTopWidth: 1,
    borderTopColor: COLORS.border,
  },
  legendItem: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  dot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    marginRight: 5,
  },
  legendText: {
    color: COLORS.textSecondary,
    fontSize: 10,
    fontWeight: '600',
  },
});

