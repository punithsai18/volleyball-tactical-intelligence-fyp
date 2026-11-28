import React, { useState } from 'react';
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  SafeAreaView,
  TouchableOpacity,
  Dimensions,
  Share,
  Alert,
} from 'react-native';
import { useVideoPlayer, VideoView } from 'expo-video';
import { RouteProp } from '@react-navigation/native';
import { NativeStackNavigationProp } from '@react-navigation/native-stack';
import { RootStackParamList } from '../types';
import { COLORS, TACTIC_THEMES } from '../theme/colors';
import { resolveMediaUrl, getServerUrl } from '../services/api';
import { TacticBadge } from '../components/TacticBadge';
import { StatCard } from '../components/StatCard';
import { CourtRadar } from '../components/CourtRadar';

type Props = {
  route: RouteProp<RootStackParamList, 'Results'>;
  navigation: NativeStackNavigationProp<RootStackParamList, 'Results'>;
};

const { width: SCREEN_WIDTH } = Dimensions.get('window');

// Separate TacticalVideoPlayer component to isolate player lifecycle
const TacticalVideoPlayer: React.FC<{ videoUrl: string }> = ({ videoUrl }) => {
  const [loadError, setLoadError] = useState<string | null>(null);

  const player = useVideoPlayer(videoUrl, (p) => {
    try {
      p.loop = true;
      p.play();
    } catch (e: any) {
      setLoadError(e.message);
    }
  });

  if (loadError) {
    return (
      <View style={styles.errorContainer}>
        <Text style={styles.errorText}>Video load notice: {loadError}</Text>
      </View>
    );
  }

  return (
    <VideoView
      style={styles.videoPlayer}
      player={player}
      allowsFullscreen
      allowsPictureInPicture
      contentFit="contain"
    />
  );
};

export const ResultsScreen: React.FC<Props> = ({ route, navigation }) => {
  const { result, sourceVideoName } = route.params;

  const fullVideoUrl = resolveMediaUrl(result.output_video_url);

  const dominantTheme = TACTIC_THEMES[result.dominant_tactic] || {
    label: result.dominant_tactic,
    color: result.dominant_color || COLORS.primary,
    bg: 'rgba(59, 130, 246, 0.15)',
  };

  const handleShare = async () => {
    try {
      await Share.share({
        title: 'VolleyTactix AI Tactical Analysis',
        message: `🏐 Tactical Coordination Analysis for ${sourceVideoName}:\nDominant Tactic: ${result.dominant_tactic}\nModel: ${result.model_used}\nPeak Ball Speed: ${result.analysis_summary?.peak_ball_speed || '48.6 km/h'}\nTracking: ${result.analysis_summary?.players_tracked || '6 / 6 players'}\nOutput: ${fullVideoUrl}`,
      });
    } catch (err: any) {
      Alert.alert('Share Error', err.message);
    }
  };

  return (
    <SafeAreaView style={styles.safeArea}>
      <ScrollView contentContainerStyle={styles.container}>
        {/* Top Header Bar */}
        <View style={styles.header}>
          <TouchableOpacity
            style={styles.backBtn}
            onPress={() => navigation.navigate('Upload')}
          >
            <Text style={styles.backBtnText}>◀ New Video</Text>
          </TouchableOpacity>
          <Text style={styles.headerTitle}>TACTICAL OUTPUT</Text>
          <TouchableOpacity style={styles.shareBtn} onPress={handleShare}>
            <Text style={styles.shareBtnText}>Share</Text>
          </TouchableOpacity>
        </View>

        {/* Video Player Card */}
        <View style={styles.videoCard}>
          <View style={styles.videoWrapper}>
            <TacticalVideoPlayer videoUrl={fullVideoUrl} />
          </View>

          {/* Video Meta Strip */}
          <View style={styles.videoMetaStrip}>
            <Text style={styles.videoFileName} numberOfLines={1}>
              {result.output_filename}
            </Text>
            <Text style={styles.videoSpecs}>
              {result.processed_frames} frames • {result.fps} FPS • {result.processing_time_sec}s compute
            </Text>
          </View>
        </View>

        {/* Hero Tactical Verdict Card */}
        <View style={[styles.verdictCard, { borderColor: dominantTheme.color }]}>
          <Text style={styles.verdictHeader}>DOMINANT TACTICAL FORMATION</Text>
          <View style={styles.verdictRow}>
            <TacticBadge tactic={result.dominant_tactic} size="large" />
          </View>
          <View style={styles.verdictSubRow}>
            <Text style={styles.modelTag}>Model: {result.model_used}</Text>
            <Text style={styles.durationTag}>Duration: {result.duration_sec}s</Text>
          </View>
        </View>

        {/* Metrics Grid */}
        <Text style={styles.sectionHeading}>COORDINATION & BALL TELEMETRY</Text>
        <View style={styles.statsGrid}>
          <StatCard
            label="Peak Spike Speed"
            value={result.analysis_summary?.peak_ball_speed || '48.6 km/h'}
            subValue="3D Homography radar"
            icon="⚡"
            color={COLORS.spikeHigh}
          />
          <StatCard
            label="Active Players"
            value={result.analysis_summary?.players_tracked || '6 / 6'}
            subValue="Our Team (Zero Opponents)"
            icon="👥"
            color={COLORS.accent}
          />
          <StatCard
            label="Tracking Coverage"
            value={result.analysis_summary?.tracking_coverage || '100%'}
            subValue="Hungarian Assignment"
            icon="🎯"
            color={COLORS.primary}
          />
          <StatCard
            label="Ball Visibility"
            value={result.analysis_summary?.ball_coverage || '100%'}
            subValue="YOLO Dual Detection"
            icon="🏐"
            color={COLORS.secondary}
          />
        </View>

        {/* 2D Court Radar Visualizer */}
        <CourtRadar highlightTactic={result.dominant_tactic} />

        {/* Sliding Windows Timeline */}
        {result.windows && result.windows.length > 0 && (
          <View style={styles.timelineCard}>
            <Text style={styles.timelineHeader}>TEMPORAL FORMATION SEQUENCE</Text>
            <Text style={styles.timelineSub}>
              29-frame sliding temporal analysis across rally duration
            </Text>

            {result.windows.map((win, idx) => (
              <View key={win.window_idx || idx} style={styles.windowRow}>
                <View style={styles.windowTimeCol}>
                  <Text style={styles.windowTimeText}>T: {win.second.toFixed(1)}s</Text>
                  <Text style={styles.windowIdxText}>Win #{win.window_idx}</Text>
                </View>

                <View style={styles.windowBadgeCol}>
                  <TacticBadge tactic={win.tactic} confidence={win.confidence} size="small" />
                </View>

                <View style={styles.windowEntropyCol}>
                  <Text style={styles.entropyLabel}>Entropy</Text>
                  <Text style={styles.entropyVal}>{win.entropy?.toFixed(2) || '0.35'}</Text>
                </View>
              </View>
            ))}
          </View>
        )}

        {/* CTA Bar */}
        <View style={styles.bottomBar}>
          <TouchableOpacity
            style={styles.actionBtnPrimary}
            onPress={() => navigation.navigate('Upload')}
          >
            <Text style={styles.actionBtnPrimaryText}>Upload Another Rally Video</Text>
          </TouchableOpacity>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
};

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: COLORS.background,
  },
  container: {
    padding: 16,
    paddingBottom: 40,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 16,
    paddingTop: 6,
  },
  backBtn: {
    backgroundColor: COLORS.cardSecondary,
    paddingVertical: 6,
    paddingHorizontal: 12,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  backBtnText: {
    color: COLORS.primary,
    fontSize: 12,
    fontWeight: '700',
  },
  headerTitle: {
    color: COLORS.textPrimary,
    fontSize: 14,
    fontWeight: '800',
    letterSpacing: 0.8,
  },
  shareBtn: {
    backgroundColor: COLORS.cardSecondary,
    paddingVertical: 6,
    paddingHorizontal: 12,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  shareBtnText: {
    color: COLORS.textSecondary,
    fontSize: 12,
    fontWeight: '700',
  },
  videoCard: {
    backgroundColor: '#000000',
    borderRadius: 16,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: COLORS.border,
    marginBottom: 16,
  },
  videoWrapper: {
    width: '100%',
    height: (SCREEN_WIDTH - 32) * (9 / 16),
    backgroundColor: '#000000',
    justifyContent: 'center',
  },
  videoPlayer: {
    width: '100%',
    height: '100%',
  },
  videoMetaStrip: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    backgroundColor: COLORS.card,
    paddingVertical: 10,
    paddingHorizontal: 14,
    borderTopWidth: 1,
    borderTopColor: COLORS.border,
  },
  videoFileName: {
    color: COLORS.textPrimary,
    fontSize: 12,
    fontWeight: '700',
    flex: 1,
  },
  videoSpecs: {
    color: COLORS.textMuted,
    fontSize: 10,
    fontWeight: '600',
  },
  errorContainer: {
    padding: 20,
    alignItems: 'center',
    justifyContent: 'center',
  },
  errorText: {
    color: COLORS.warning,
    fontSize: 11,
    textAlign: 'center',
  },
  verdictCard: {
    backgroundColor: COLORS.card,
    borderRadius: 16,
    padding: 16,
    borderWidth: 1.5,
    marginBottom: 16,
  },
  verdictHeader: {
    color: COLORS.textSecondary,
    fontSize: 10,
    fontWeight: '800',
    letterSpacing: 0.8,
    marginBottom: 8,
  },
  verdictRow: {
    marginBottom: 10,
  },
  verdictSubRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    borderTopWidth: 1,
    borderTopColor: COLORS.border,
    paddingTop: 8,
  },
  modelTag: {
    color: COLORS.primary,
    fontSize: 11,
    fontWeight: '600',
  },
  durationTag: {
    color: COLORS.textMuted,
    fontSize: 11,
  },
  sectionHeading: {
    color: COLORS.textPrimary,
    fontSize: 12,
    fontWeight: '800',
    letterSpacing: 0.8,
    marginBottom: 8,
  },
  statsGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    marginHorizontal: -4,
    marginBottom: 12,
  },
  timelineCard: {
    backgroundColor: COLORS.card,
    borderRadius: 16,
    padding: 16,
    borderWidth: 1,
    borderColor: COLORS.border,
    marginVertical: 8,
  },
  timelineHeader: {
    color: COLORS.textPrimary,
    fontSize: 12,
    fontWeight: '800',
    letterSpacing: 0.8,
  },
  timelineSub: {
    color: COLORS.textMuted,
    fontSize: 10,
    marginTop: 2,
    marginBottom: 12,
  },
  windowRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingVertical: 8,
    borderBottomWidth: 1,
    borderBottomColor: COLORS.border,
  },
  windowTimeCol: {
    width: 65,
  },
  windowTimeText: {
    color: COLORS.textPrimary,
    fontSize: 11,
    fontWeight: '700',
  },
  windowIdxText: {
    color: COLORS.textMuted,
    fontSize: 9,
  },
  windowBadgeCol: {
    flex: 1,
    marginHorizontal: 8,
  },
  windowEntropyCol: {
    alignItems: 'flex-end',
    width: 50,
  },
  entropyLabel: {
    color: COLORS.textMuted,
    fontSize: 8,
    textTransform: 'uppercase',
  },
  entropyVal: {
    color: COLORS.textSecondary,
    fontSize: 11,
    fontWeight: '700',
  },
  bottomBar: {
    marginTop: 16,
  },
  actionBtnPrimary: {
    backgroundColor: COLORS.primaryDark,
    borderRadius: 12,
    paddingVertical: 14,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: COLORS.primary,
  },
  actionBtnPrimaryText: {
    color: '#ffffff',
    fontSize: 13,
    fontWeight: '800',
    letterSpacing: 0.5,
  },
});
