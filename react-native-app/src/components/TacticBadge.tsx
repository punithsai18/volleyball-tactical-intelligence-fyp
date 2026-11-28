import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import { TacticalClass } from '../types';
import { TACTIC_THEMES, COLORS } from '../theme/colors';

interface TacticBadgeProps {
  tactic: TacticalClass;
  confidence?: number;
  size?: 'small' | 'medium' | 'large';
}

export const TacticBadge: React.FC<TacticBadgeProps> = ({
  tactic,
  confidence,
  size = 'medium',
}) => {
  const theme = TACTIC_THEMES[tactic] || {
    label: tactic || 'Unclassified',
    color: COLORS.unclassified,
    bg: 'rgba(100, 116, 139, 0.2)',
  };

  const isSmall = size === 'small';
  const isLarge = size === 'large';

  return (
    <View
      style={[
        styles.container,
        {
          backgroundColor: theme.bg,
          borderColor: theme.color,
          paddingVertical: isSmall ? 3 : isLarge ? 8 : 5,
          paddingHorizontal: isSmall ? 8 : isLarge ? 16 : 12,
        },
      ]}
    >
      <View style={[styles.indicatorDot, { backgroundColor: theme.color }]} />
      <Text
        style={[
          styles.label,
          {
            color: theme.color,
            fontSize: isSmall ? 11 : isLarge ? 15 : 13,
            fontWeight: '700',
          },
        ]}
      >
        {theme.label.toUpperCase()}
      </Text>
      {confidence !== undefined && (
        <View style={[styles.confPill, { backgroundColor: theme.color }]}>
          <Text style={styles.confText}>{(confidence * 100).toFixed(0)}%</Text>
        </View>
      )}
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    flexDirection: 'row',
    alignItems: 'center',
    borderRadius: 8,
    borderWidth: 1.2,
    alignSelf: 'flex-start',
  },
  indicatorDot: {
    width: 7,
    height: 7,
    borderRadius: 4,
    marginRight: 6,
  },
  label: {
    letterSpacing: 0.6,
  },
  confPill: {
    marginLeft: 8,
    paddingHorizontal: 6,
    paddingVertical: 1,
    borderRadius: 4,
  },
  confText: {
    color: '#0f172a',
    fontSize: 10,
    fontWeight: '800',
  },
});

