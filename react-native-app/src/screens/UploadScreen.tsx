import React, { useState, useEffect } from 'react';
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  ScrollView,
  SafeAreaView,
  Alert,
  ActivityIndicator,
} from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import { NativeStackNavigationProp } from '@react-navigation/native-stack';
import { COLORS } from '../theme/colors';
import { RootStackParamList, VideoAsset } from '../types';
import { AVAILABLE_MODELS, checkServerHealth, getServerUrl } from '../services/api';
import { ServerConfigModal } from '../components/ServerConfigModal';

type Props = {
  navigation: NativeStackNavigationProp<RootStackParamList, 'Upload'>;
};

export const UploadScreen: React.FC<Props> = ({ navigation }) => {
  const [selectedVideo, setSelectedVideo] = useState<VideoAsset | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>('hist_gradient_boosting');
  const [maxDuration, setMaxDuration] = useState<number>(8.0);
  const [isServerOnline, setIsServerOnline] = useState<boolean>(false);
  const [serverLatency, setServerLatency] = useState<number>(0);
  const [configModalVisible, setConfigModalVisible] = useState<boolean>(false);
  const [checkingHealth, setCheckingHealth] = useState<boolean>(false);

  useEffect(() => {
    refreshHealth();
  }, []);

  const refreshHealth = async () => {
    setCheckingHealth(true);
    const health = await checkServerHealth();
    setIsServerOnline(health.online);
    setServerLatency(health.latencyMs);
    setCheckingHealth(false);
  };

  const handlePickFromGallery = async () => {
    try {
      const { status } = await ImagePicker.requestMediaLibraryPermissionsAsync();
      if (status !== 'granted') {
        Alert.alert('Permission Denied', 'Gallery access is required to upload volleyball match clips.');
        return;
      }

      const result = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ImagePicker.MediaTypeOptions.Videos,
        allowsEditing: false,
        quality: 1,
      });

      if (!result.canceled && result.assets && result.assets.length > 0) {
        const asset = result.assets[0];
        const uriParts = asset.uri.split('/');
        const filename = asset.fileName || uriParts[uriParts.length - 1] || 'rally_clip.mp4';

        setSelectedVideo({
          uri: asset.uri,
          filename: filename,
          fileSize: asset.fileSize,
          duration: asset.duration ? Math.round(asset.duration / 1000) : undefined,
          width: asset.width,
          height: asset.height,
        });
      }
    } catch (err: any) {
      Alert.alert('Error Picking Video', err.message);
    }
  };

  const handleRecordCamera = async () => {
    try {
      const { status } = await ImagePicker.requestCameraPermissionsAsync();
      if (status !== 'granted') {
        Alert.alert('Permission Denied', 'Camera permission is required to record video.');
        return;
      }

      const result = await ImagePicker.launchCameraAsync({
        mediaTypes: ImagePicker.MediaTypeOptions.Videos,
        quality: 1,
        videoMaxDuration: 15,
      });

      if (!result.canceled && result.assets && result.assets.length > 0) {
        const asset = result.assets[0];
        const filename = `recorded_${Date.now()}.mp4`;

        setSelectedVideo({
          uri: asset.uri,
          filename: filename,
          fileSize: asset.fileSize,
          duration: asset.duration ? Math.round(asset.duration / 1000) : undefined,
          width: asset.width,
          height: asset.height,
        });
      }
    } catch (err: any) {
      Alert.alert('Error Recording Video', err.message);
    }
  };

  const handleUseOlympicSample = () => {
    setSelectedVideo({
      uri: 'sample://paris2024_usa_vs_bra.mp4',
      filename: 'Paris2024_USA_vs_BRA_Spike.mp4',
      duration: 3,
      fileSize: 4200000,
    });
  };

  const handleStartAnalysis = () => {
    if (!selectedVideo) {
      Alert.alert('No Video Selected', 'Please select a volleyball match video from your gallery or choose the Olympic sample.');
      return;
    }

    navigation.navigate('Processing', {
      video: selectedVideo,
      modelKey: selectedModel,
      maxDuration: maxDuration,
    });
  };

  return (
    <SafeAreaView style={styles.safeArea}>
      <ScrollView contentContainerStyle={styles.container}>
        {/* App Header */}
        <View style={styles.header}>
          <View>
            <Text style={styles.appTitle}>VOLLEYTACTIX AI</Text>
            <Text style={styles.appSubtitle}>Whole-Team Spatial Tactical Intelligence</Text>
          </View>

          {/* Connection Status & Config Button */}
          <TouchableOpacity
            style={styles.serverPill}
            onPress={() => setConfigModalVisible(true)}
          >
            <View
              style={[
                styles.statusDot,
                { backgroundColor: isServerOnline ? COLORS.online : COLORS.offline },
              ]}
            />
            <Text style={styles.serverPillText}>
              {checkingHealth
                ? 'Connecting...'
                : isServerOnline
                ? `${serverLatency}ms`
                : 'Offline'}
            </Text>
            <Text style={styles.gearIcon}>⚙️</Text>
          </TouchableOpacity>
        </View>

        {/* Video Picker Card */}
        <View style={styles.card}>
          <Text style={styles.sectionHeader}>MATCH VIDEO INPUT</Text>
          <Text style={styles.cardHelp}>
            Upload a broadcast or sideline volleyball match clip (MP4 / MOV).
          </Text>

          {selectedVideo ? (
            <View style={styles.selectedVideoBox}>
              <View style={styles.videoIconCircle}>
                <Text style={styles.videoIcon}>🏐</Text>
              </View>
              <View style={styles.videoMeta}>
                <Text style={styles.videoName} numberOfLines={1}>
                  {selectedVideo.filename}
                </Text>
                <Text style={styles.videoDetails}>
                  {selectedVideo.duration ? `${selectedVideo.duration}s duration • ` : ''}
                  {selectedVideo.fileSize
                    ? `${(selectedVideo.fileSize / (1024 * 1024)).toFixed(1)} MB`
                    : 'Ready for Analysis'}
                </Text>
              </View>
              <TouchableOpacity
                style={styles.clearBtn}
                onPress={() => setSelectedVideo(null)}
              >
                <Text style={styles.clearBtnText}>✕</Text>
              </TouchableOpacity>
            </View>
          ) : (
            <View style={styles.btnRow}>
              <TouchableOpacity
                style={[styles.uploadBtn, styles.uploadBtnPrimary]}
                onPress={handlePickFromGallery}
              >
                <Text style={styles.uploadBtnIcon}>📁</Text>
                <Text style={styles.uploadBtnText}>Upload from Gallery</Text>
              </TouchableOpacity>

              <TouchableOpacity
                style={[styles.uploadBtn, styles.uploadBtnSecondary]}
                onPress={handleRecordCamera}
              >
                <Text style={styles.uploadBtnIcon}>📹</Text>
                <Text style={styles.uploadBtnText}>Record Match</Text>
              </TouchableOpacity>
            </View>
          )}

          {/* Quick Olympic Sample Button */}
          <TouchableOpacity
            style={styles.sampleClipBanner}
            onPress={handleUseOlympicSample}
          >
            <View style={styles.sampleClipLeft}>
              <Text style={styles.sampleBadge}>1-TAP TEST</Text>
              <Text style={styles.sampleTitle}>Paris 2024 Olympic Rally Clip</Text>
              <Text style={styles.sampleSubtitle}>USA vs Brazil (Jumping Spiker #8 & Ball Trajectory)</Text>
            </View>
            <Text style={styles.sampleArrow}>➔</Text>
          </TouchableOpacity>
        </View>

        {/* Tactical Model Selection */}
        <View style={styles.card}>
          <Text style={styles.sectionHeader}>SEQUENCE CLASSIFIER MODEL</Text>
          <Text style={styles.cardHelp}>
            Select the tactical ML/DL sequence architecture to classify whole-team coordination:
          </Text>

          <ScrollView horizontal showsHorizontalScrollIndicator={false} style={styles.modelScroll}>
            {AVAILABLE_MODELS.map((m) => {
              const isSelected = selectedModel === m.key;
              return (
                <TouchableOpacity
                  key={m.key}
                  style={[
                    styles.modelCard,
                    isSelected && styles.modelCardActive,
                  ]}
                  onPress={() => setSelectedModel(m.key)}
                >
                  {m.badge && (
                    <View style={styles.modelBadgePill}>
                      <Text style={styles.modelBadgeText}>{m.badge}</Text>
                    </View>
                  )}
                  <Text style={[styles.modelName, isSelected && styles.modelNameActive]}>
                    {m.name}
                  </Text>
                  <Text style={styles.modelType}>{m.type}</Text>
                  <View style={styles.modelAccRow}>
                    <Text style={styles.accLabel}>LOVO ACCURACY:</Text>
                    <Text style={styles.accValue}>{m.accuracy}</Text>
                  </View>
                </TouchableOpacity>
              );
            })}
          </ScrollView>
        </View>

        {/* Max Duration Selector */}
        <View style={styles.card}>
          <View style={styles.durationHeaderRow}>
            <Text style={styles.sectionHeader}>ANALYSIS WINDOW LIMIT</Text>
            <Text style={styles.durationValue}>{maxDuration.toFixed(0)} Seconds</Text>
          </View>
          <View style={styles.durationChipRow}>
            {[3.0, 5.0, 8.0, 12.0].map((dur) => (
              <TouchableOpacity
                key={dur}
                style={[
                  styles.durationChip,
                  maxDuration === dur && styles.durationChipActive,
                ]}
                onPress={() => setMaxDuration(dur)}
              >
                <Text
                  style={[
                    styles.durationChipText,
                    maxDuration === dur && styles.durationChipTextActive,
                  ]}
                >
                  {dur}s
                </Text>
              </TouchableOpacity>
            ))}
          </View>
        </View>

        {/* Feature Highlights Banner */}
        <View style={styles.pipelineFeatureCard}>
          <Text style={styles.featureHeader}>PIPELINE SPECIFICATION</Text>
          <Text style={styles.featureItem}>
            ✓ <Text style={styles.featureBold}>Strict 6-Player Only:</Text> Only active players of our team are tracked (zero opponent bounding boxes).
          </Text>
          <Text style={styles.featureItem}>
            ✓ <Text style={styles.featureBold}>High-Jump Persistence:</Text> Maintains track identity during mid-air spiker jumps up to 200px.
          </Text>
          <Text style={styles.featureItem}>
            ✓ <Text style={styles.featureBold}>Ball Radar Telemetry:</Text> 3D homography velocity estimation and spike detection.
          </Text>
        </View>

        {/* Main Action CTA */}
        <TouchableOpacity
          style={[
            styles.ctaButton,
            !selectedVideo && styles.ctaButtonDisabled,
          ]}
          onPress={handleStartAnalysis}
          activeOpacity={0.8}
        >
          <Text style={styles.ctaButtonText}>
            {selectedVideo ? 'START TACTICAL ANALYSIS ➔' : 'SELECT A VIDEO TO PROCEED'}
          </Text>
        </TouchableOpacity>
      </ScrollView>

      {/* Server Config Modal */}
      <ServerConfigModal
        visible={configModalVisible}
        onClose={() => setConfigModalVisible(false)}
        onSaved={() => refreshHealth()}
      />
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
    marginBottom: 20,
    paddingTop: 10,
  },
  appTitle: {
    color: COLORS.textPrimary,
    fontSize: 22,
    fontWeight: '900',
    letterSpacing: 0.8,
  },
  appSubtitle: {
    color: COLORS.primary,
    fontSize: 11,
    fontWeight: '600',
    marginTop: 2,
    letterSpacing: 0.2,
  },
  serverPill: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: COLORS.cardSecondary,
    paddingVertical: 6,
    paddingHorizontal: 10,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  statusDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    marginRight: 6,
  },
  serverPillText: {
    color: COLORS.textSecondary,
    fontSize: 11,
    fontWeight: '700',
    marginRight: 4,
  },
  gearIcon: {
    fontSize: 12,
  },
  card: {
    backgroundColor: COLORS.card,
    borderRadius: 16,
    padding: 16,
    marginBottom: 16,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  sectionHeader: {
    color: COLORS.textPrimary,
    fontSize: 12,
    fontWeight: '800',
    letterSpacing: 0.8,
    marginBottom: 4,
  },
  cardHelp: {
    color: COLORS.textSecondary,
    fontSize: 12,
    lineHeight: 18,
    marginBottom: 14,
  },
  btnRow: {
    flexDirection: 'row',
    gap: 10,
  },
  uploadBtn: {
    flex: 1,
    paddingVertical: 14,
    borderRadius: 12,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
  },
  uploadBtnPrimary: {
    backgroundColor: COLORS.primaryDark,
    borderColor: COLORS.primary,
  },
  uploadBtnSecondary: {
    backgroundColor: COLORS.cardSecondary,
    borderColor: COLORS.borderHighlight,
  },
  uploadBtnIcon: {
    fontSize: 22,
    marginBottom: 6,
  },
  uploadBtnText: {
    color: '#ffffff',
    fontSize: 12,
    fontWeight: '700',
  },
  selectedVideoBox: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: COLORS.cardSecondary,
    borderRadius: 12,
    padding: 12,
    borderWidth: 1,
    borderColor: COLORS.primary,
  },
  videoIconCircle: {
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: COLORS.surface,
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: 12,
  },
  videoIcon: {
    fontSize: 22,
  },
  videoMeta: {
    flex: 1,
  },
  videoName: {
    color: COLORS.textPrimary,
    fontSize: 13,
    fontWeight: '700',
    marginBottom: 3,
  },
  videoDetails: {
    color: COLORS.textSecondary,
    fontSize: 11,
  },
  clearBtn: {
    padding: 8,
  },
  clearBtnText: {
    color: COLORS.textMuted,
    fontSize: 16,
    fontWeight: '700',
  },
  sampleClipBanner: {
    marginTop: 12,
    backgroundColor: 'rgba(59, 130, 246, 0.1)',
    borderRadius: 12,
    padding: 12,
    borderWidth: 1,
    borderColor: 'rgba(59, 130, 246, 0.3)',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  sampleClipLeft: {
    flex: 1,
  },
  sampleBadge: {
    color: COLORS.primary,
    fontSize: 9,
    fontWeight: '800',
    letterSpacing: 0.6,
    marginBottom: 2,
  },
  sampleTitle: {
    color: COLORS.textPrimary,
    fontSize: 12,
    fontWeight: '700',
  },
  sampleSubtitle: {
    color: COLORS.textMuted,
    fontSize: 10,
    marginTop: 2,
  },
  sampleArrow: {
    color: COLORS.primary,
    fontSize: 16,
    fontWeight: '800',
    marginLeft: 10,
  },
  modelScroll: {
    marginTop: 4,
    marginHorizontal: -4,
  },
  modelCard: {
    width: 190,
    backgroundColor: COLORS.cardSecondary,
    borderRadius: 12,
    padding: 12,
    marginHorizontal: 5,
    borderWidth: 1.5,
    borderColor: COLORS.border,
  },
  modelCardActive: {
    borderColor: COLORS.primary,
    backgroundColor: 'rgba(59, 130, 246, 0.15)',
  },
  modelBadgePill: {
    backgroundColor: COLORS.primary,
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 4,
    alignSelf: 'flex-start',
    marginBottom: 6,
  },
  modelBadgeText: {
    color: '#0f172a',
    fontSize: 8,
    fontWeight: '900',
  },
  modelName: {
    color: COLORS.textPrimary,
    fontSize: 14,
    fontWeight: '700',
    marginBottom: 2,
  },
  modelNameActive: {
    color: '#60a5fa',
  },
  modelType: {
    color: COLORS.textMuted,
    fontSize: 10,
    marginBottom: 8,
  },
  modelAccRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    borderTopWidth: 1,
    borderTopColor: COLORS.border,
    paddingTop: 6,
  },
  accLabel: {
    color: COLORS.textMuted,
    fontSize: 9,
    fontWeight: '700',
  },
  accValue: {
    color: COLORS.accent,
    fontSize: 12,
    fontWeight: '800',
  },
  durationHeaderRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 10,
  },
  durationValue: {
    color: COLORS.primary,
    fontSize: 12,
    fontWeight: '800',
  },
  durationChipRow: {
    flexDirection: 'row',
    gap: 10,
  },
  durationChip: {
    flex: 1,
    paddingVertical: 10,
    backgroundColor: COLORS.cardSecondary,
    borderRadius: 8,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  durationChipActive: {
    backgroundColor: COLORS.primary,
    borderColor: COLORS.primary,
  },
  durationChipText: {
    color: COLORS.textSecondary,
    fontWeight: '700',
    fontSize: 13,
  },
  durationChipTextActive: {
    color: '#ffffff',
  },
  pipelineFeatureCard: {
    backgroundColor: 'rgba(19, 29, 54, 0.5)',
    borderRadius: 14,
    padding: 14,
    borderWidth: 1,
    borderColor: COLORS.border,
    marginBottom: 20,
  },
  featureHeader: {
    color: COLORS.secondary,
    fontSize: 10,
    fontWeight: '800',
    letterSpacing: 0.8,
    marginBottom: 8,
  },
  featureItem: {
    color: COLORS.textSecondary,
    fontSize: 11,
    lineHeight: 18,
    marginBottom: 4,
  },
  featureBold: {
    color: COLORS.textPrimary,
    fontWeight: '700',
  },
  ctaButton: {
    backgroundColor: '#2563eb',
    borderRadius: 14,
    paddingVertical: 16,
    alignItems: 'center',
    shadowColor: '#2563eb',
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.4,
    shadowRadius: 8,
    elevation: 6,
  },
  ctaButtonDisabled: {
    backgroundColor: COLORS.surface,
    shadowOpacity: 0,
    elevation: 0,
  },
  ctaButtonText: {
    color: '#ffffff',
    fontSize: 14,
    fontWeight: '900',
    letterSpacing: 0.8,
  },
});

