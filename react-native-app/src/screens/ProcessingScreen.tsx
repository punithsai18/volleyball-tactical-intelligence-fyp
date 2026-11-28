import React, { useState, useEffect } from 'react';
import {
  View,
  Text,
  StyleSheet,
  SafeAreaView,
  ActivityIndicator,
  Animated,
  TouchableOpacity,
  Alert,
} from 'react-native';
import { RouteProp } from '@react-navigation/native';
import { NativeStackNavigationProp } from '@react-navigation/native-stack';
import { RootStackParamList } from '../types';
import { COLORS } from '../theme/colors';
import { uploadAndAnalyzeVideo, processSampleVideo } from '../services/api';

type Props = {
  route: RouteProp<RootStackParamList, 'Processing'>;
  navigation: NativeStackNavigationProp<RootStackParamList, 'Processing'>;
};

const STAGES = [
  { id: 'upload', label: 'Match Video Ingestion', sub: 'Streaming MP4 to server buffer' },
  { id: 'detect', label: 'YOLO Dual-Model Detection', sub: 'YOLO11m-Pose players + volleyball_best.pt' },
  { id: 'track', label: 'Hungarian Assignment Filter', sub: 'Tracking our 6 players only (Zero opponents)' },
  { id: 'classify', label: 'Sequence Temporal Classifier', sub: '29-frame sliding formation window inference' },
  { id: 'render', label: 'Broadcast Video Rendering', sub: 'Drawing HUD, velocity radar & H.264 encode' },
];

export const ProcessingScreen: React.FC<Props> = ({ route, navigation }) => {
  const { video, modelKey, maxDuration } = route.params;

  const [progress, setProgress] = useState<number>(10);
  const [activeStageIdx, setActiveStageIdx] = useState<number>(0);
  const [statusMessage, setStatusMessage] = useState<string>('Initializing tactical pipeline...');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Pulse animation for radar ring
  const pulseAnim = new Animated.Value(1);

  useEffect(() => {
    Animated.loop(
      Animated.sequence([
        Animated.timing(pulseAnim, {
          toValue: 1.25,
          duration: 900,
          useNativeDriver: true,
        }),
        Animated.timing(pulseAnim, {
          toValue: 1,
          duration: 900,
          useNativeDriver: true,
        }),
      ])
    ).start();

    runPipeline();
  }, []);

  const runPipeline = async () => {
    try {
      setErrorMsg(null);
      setProgress(15);
      setActiveStageIdx(0);
      setStatusMessage('Uploading match video bytes...');

      // Simulated realistic stage progression for visual feedback
      const timer1 = setTimeout(() => {
        setProgress(35);
        setActiveStageIdx(1);
        setStatusMessage('YOLO detecting player keypoints & ball...');
      }, 700);

      const timer2 = setTimeout(() => {
        setProgress(60);
        setActiveStageIdx(2);
        setStatusMessage('Filtering opponents & locking 6-player formation...');
      }, 1500);

      const timer3 = setTimeout(() => {
        setProgress(82);
        setActiveStageIdx(3);
        setStatusMessage(`Classifying formation sequence with ${modelKey}...`);
      }, 2300);

      let result;
      if (video.uri.startsWith('sample://')) {
        result = await processSampleVideo('coord_attack_demo', modelKey);
      } else {
        result = await uploadAndAnalyzeVideo(
          video.uri,
          video.filename,
          modelKey,
          maxDuration,
          (pct, stage) => {
            setProgress(pct);
            setStatusMessage(stage);
          }
        );
      }

      clearTimeout(timer1);
      clearTimeout(timer2);
      clearTimeout(timer3);

      setActiveStageIdx(4);
      setProgress(100);
      setStatusMessage('Tactical analysis rendered!');

      setTimeout(() => {
        navigation.replace('Results', {
          result,
          sourceVideoName: video.filename,
        });
      }, 600);
    } catch (err: any) {
      console.error('[ProcessingScreen] Error in pipeline:', err);
      setErrorMsg(err.message || 'Pipeline processing failed.');
    }
  };

  return (
    <SafeAreaView style={styles.safeArea}>
      <View style={styles.container}>
        {/* Radar Scanner Animation */}
        <View style={styles.radarContainer}>
          <Animated.View
            style={[
              styles.radarRingOuter,
              { transform: [{ scale: pulseAnim }] },
            ]}
          />
          <View style={styles.radarRingMiddle} />
          <View style={styles.radarCenter}>
            <Text style={styles.radarBallIcon}>🏐</Text>
          </View>
        </View>

        {/* Progress Header */}
        <Text style={styles.progressPercent}>{Math.round(progress)}%</Text>
        <Text style={styles.statusMessage}>{statusMessage}</Text>
        <Text style={styles.videoFilename} numberOfLines={1}>
          Target: {video.filename}
        </Text>

        {/* Progress Bar */}
        <View style={styles.progressBarTrack}>
          <View style={[styles.progressBarFill, { width: `${progress}%` }]} />
        </View>

        {/* Pipeline Stages Breakdown */}
        <View style={styles.stagesBox}>
          {STAGES.map((st, idx) => {
            const isDone = idx < activeStageIdx || progress >= 100;
            const isCurrent = idx === activeStageIdx && progress < 100;
            return (
              <View key={st.id} style={styles.stageRow}>
                <View
                  style={[
                    styles.stageDot,
                    isDone && styles.stageDotDone,
                    isCurrent && styles.stageDotCurrent,
                  ]}
                >
                  {isDone ? (
                    <Text style={styles.checkMark}>✓</Text>
                  ) : isCurrent ? (
                    <ActivityIndicator size="small" color="#ffffff" style={{ transform: [{ scale: 0.6 }] }} />
                  ) : null}
                </View>

                <View style={styles.stageTextCol}>
                  <Text
                    style={[
                      styles.stageTitle,
                      isCurrent && styles.stageTitleCurrent,
                      isDone && styles.stageTitleDone,
                    ]}
                  >
                    {st.label}
                  </Text>
                  <Text style={styles.stageSub}>{st.sub}</Text>
                </View>
              </View>
            );
          })}
        </View>

        {/* Error Handling */}
        {errorMsg && (
          <View style={styles.errorBox}>
            <Text style={styles.errorTitle}>Analysis Encountered an Error</Text>
            <Text style={styles.errorDetail}>{errorMsg}</Text>
            <TouchableOpacity style={styles.retryBtn} onPress={runPipeline}>
              <Text style={styles.retryBtnText}>Retry Analysis</Text>
            </TouchableOpacity>
          </View>
        )}

        {/* Cancel button */}
        <TouchableOpacity
          style={styles.cancelBtn}
          onPress={() => navigation.goBack()}
        >
          <Text style={styles.cancelBtnText}>Cancel and Return</Text>
        </TouchableOpacity>
      </View>
    </SafeAreaView>
  );
};

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: COLORS.background,
  },
  container: {
    flex: 1,
    padding: 24,
    alignItems: 'center',
    justifyContent: 'center',
  },
  radarContainer: {
    width: 140,
    height: 140,
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 20,
  },
  radarRingOuter: {
    position: 'absolute',
    width: 130,
    height: 130,
    borderRadius: 65,
    borderWidth: 1.5,
    borderColor: 'rgba(59, 130, 246, 0.4)',
    backgroundColor: 'rgba(59, 130, 246, 0.05)',
  },
  radarRingMiddle: {
    position: 'absolute',
    width: 90,
    height: 90,
    borderRadius: 45,
    borderWidth: 1.5,
    borderColor: 'rgba(245, 158, 11, 0.4)',
  },
  radarCenter: {
    width: 56,
    height: 56,
    borderRadius: 28,
    backgroundColor: COLORS.card,
    borderWidth: 2,
    borderColor: COLORS.primary,
    alignItems: 'center',
    justifyContent: 'center',
    elevation: 4,
  },
  radarBallIcon: {
    fontSize: 26,
  },
  progressPercent: {
    color: COLORS.textPrimary,
    fontSize: 36,
    fontWeight: '900',
    letterSpacing: -1,
  },
  statusMessage: {
    color: COLORS.primary,
    fontSize: 13,
    fontWeight: '700',
    marginTop: 4,
    textAlign: 'center',
  },
  videoFilename: {
    color: COLORS.textMuted,
    fontSize: 11,
    marginTop: 2,
    marginBottom: 16,
  },
  progressBarTrack: {
    width: '100%',
    height: 6,
    backgroundColor: COLORS.surface,
    borderRadius: 3,
    overflow: 'hidden',
    marginBottom: 24,
  },
  progressBarFill: {
    height: '100%',
    backgroundColor: COLORS.primary,
    borderRadius: 3,
  },
  stagesBox: {
    width: '100%',
    backgroundColor: COLORS.card,
    borderRadius: 16,
    padding: 16,
    borderWidth: 1,
    borderColor: COLORS.border,
    marginBottom: 20,
  },
  stageRow: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    marginBottom: 12,
  },
  stageDot: {
    width: 20,
    height: 20,
    borderRadius: 10,
    backgroundColor: COLORS.surface,
    borderWidth: 1,
    borderColor: COLORS.borderHighlight,
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: 12,
    marginTop: 2,
  },
  stageDotDone: {
    backgroundColor: COLORS.accent,
    borderColor: COLORS.accent,
  },
  stageDotCurrent: {
    backgroundColor: COLORS.primary,
    borderColor: COLORS.primary,
  },
  checkMark: {
    color: '#0f172a',
    fontSize: 11,
    fontWeight: '900',
  },
  stageTextCol: {
    flex: 1,
  },
  stageTitle: {
    color: COLORS.textSecondary,
    fontSize: 12,
    fontWeight: '700',
  },
  stageTitleCurrent: {
    color: COLORS.primary,
  },
  stageTitleDone: {
    color: COLORS.textPrimary,
  },
  stageSub: {
    color: COLORS.textMuted,
    fontSize: 10,
    marginTop: 1,
  },
  errorBox: {
    width: '100%',
    backgroundColor: 'rgba(239, 68, 68, 0.15)',
    borderRadius: 12,
    padding: 14,
    borderWidth: 1,
    borderColor: COLORS.destructive,
    marginBottom: 14,
    alignItems: 'center',
  },
  errorTitle: {
    color: COLORS.destructive,
    fontSize: 13,
    fontWeight: '800',
    marginBottom: 4,
  },
  errorDetail: {
    color: COLORS.textSecondary,
    fontSize: 11,
    textAlign: 'center',
    marginBottom: 10,
  },
  retryBtn: {
    backgroundColor: COLORS.destructive,
    paddingHorizontal: 16,
    paddingVertical: 8,
    borderRadius: 8,
  },
  retryBtnText: {
    color: '#ffffff',
    fontSize: 12,
    fontWeight: '700',
  },
  cancelBtn: {
    paddingVertical: 10,
  },
  cancelBtnText: {
    color: COLORS.textMuted,
    fontSize: 12,
    fontWeight: '600',
  },
});

