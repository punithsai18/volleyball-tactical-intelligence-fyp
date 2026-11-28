import React, { useState, useEffect } from 'react';
import {
  Modal,
  View,
  Text,
  TextInput,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
} from 'react-native';
import { COLORS } from '../theme/colors';
import { getServerUrl, setServerUrl, checkServerHealth, getAutoDetectedHost } from '../services/api';

interface ServerConfigModalProps {
  visible: boolean;
  onClose: () => void;
  onSaved: (newUrl: string) => void;
}

export const ServerConfigModal: React.FC<ServerConfigModalProps> = ({
  visible,
  onClose,
  onSaved,
}) => {
  const [url, setUrl] = useState(getServerUrl());
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<{ online: boolean; message: string } | null>(null);

  useEffect(() => {
    if (visible) {
      setUrl(getServerUrl());
      setTestResult(null);
    }
  }, [visible]);

  const handleTestConnection = async () => {
    setTesting(true);
    setTestResult(null);
    setServerUrl(url);

    const res = await checkServerHealth();
    setTesting(false);
    if (res.online) {
      setTestResult({
        online: true,
        message: `Connected! Latency: ${res.latencyMs}ms (${res.details?.available_models || 13} models)`,
      });
    } else {
      setTestResult({
        online: false,
        message: 'Could not reach server. Verify host IP & port.',
      });
    }
  };

  const handleSave = () => {
    setServerUrl(url);
    onSaved(url);
    onClose();
  };

  const setPreset = (presetUrl: string) => {
    setUrl(presetUrl);
    setServerUrl(presetUrl);
    setTestResult(null);
  };

  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <View style={styles.modalCard}>
          <Text style={styles.modalTitle}>Backend Server Settings</Text>
          <Text style={styles.modalSubtitle}>
            Configure the FastAPI endpoint for video upload and tactical ML inference.
          </Text>

          <Text style={styles.inputLabel}>SERVER BASE URL</Text>
          <TextInput
            style={styles.input}
            value={url}
            onChangeText={setUrl}
            placeholder="http://192.168.1.100:8000"
            placeholderTextColor={COLORS.textMuted}
            autoCapitalize="none"
            autoCorrect={false}
          />

          <View style={styles.presetsRow}>
            <TouchableOpacity
              style={styles.presetChip}
              onPress={() => setPreset(getAutoDetectedHost())}
            >
              <Text style={styles.presetText}>⚡ Auto-Detect</Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.presetChip}
              onPress={() => setPreset('http://192.168.137.148:8000')}
            >
              <Text style={styles.presetText}>Wi-Fi (192.168.137.148)</Text>
            </TouchableOpacity>
          </View>

          <View style={styles.presetsRow}>
            <TouchableOpacity
              style={styles.presetChip}
              onPress={() => setPreset('http://10.0.2.2:8000')}
            >
              <Text style={styles.presetText}>Android (10.0.2.2)</Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.presetChip}
              onPress={() => setPreset('http://127.0.0.1:8000')}
            >
              <Text style={styles.presetText}>Localhost (127.0.0.1)</Text>
            </TouchableOpacity>
          </View>

          {testResult && (
            <View
              style={[
                styles.resultBanner,
                {
                  backgroundColor: testResult.online
                    ? 'rgba(34, 197, 94, 0.15)'
                    : 'rgba(239, 68, 68, 0.15)',
                  borderColor: testResult.online ? COLORS.online : COLORS.offline,
                },
              ]}
            >
              <Text
                style={[
                  styles.resultText,
                  { color: testResult.online ? COLORS.online : COLORS.offline },
                ]}
              >
                {testResult.message}
              </Text>
            </View>
          )}

          <View style={styles.actionRow}>
            <TouchableOpacity
              style={[styles.btn, styles.btnTest]}
              onPress={handleTestConnection}
              disabled={testing}
            >
              {testing ? (
                <ActivityIndicator size="small" color={COLORS.primary} />
              ) : (
                <Text style={styles.btnTestText}>Ping Server</Text>
              )}
            </TouchableOpacity>

            <TouchableOpacity style={[styles.btn, styles.btnSave]} onPress={handleSave}>
              <Text style={styles.btnSaveText}>Save & Apply</Text>
            </TouchableOpacity>
          </View>

          <TouchableOpacity style={styles.btnClose} onPress={onClose}>
            <Text style={styles.btnCloseText}>Cancel</Text>
          </TouchableOpacity>
        </View>
      </View>
    </Modal>
  );
};

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: 'rgba(5, 10, 20, 0.85)',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 20,
  },
  modalCard: {
    backgroundColor: COLORS.card,
    borderRadius: 20,
    padding: 24,
    width: '100%',
    maxWidth: 380,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  modalTitle: {
    color: COLORS.textPrimary,
    fontSize: 18,
    fontWeight: '800',
    marginBottom: 6,
  },
  modalSubtitle: {
    color: COLORS.textSecondary,
    fontSize: 12,
    lineHeight: 18,
    marginBottom: 16,
  },
  inputLabel: {
    color: COLORS.textMuted,
    fontSize: 11,
    fontWeight: '700',
    marginBottom: 6,
    letterSpacing: 0.5,
  },
  input: {
    backgroundColor: COLORS.surface,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: COLORS.borderHighlight,
    color: COLORS.textPrimary,
    paddingHorizontal: 14,
    paddingVertical: 10,
    fontSize: 14,
    marginBottom: 12,
  },
  presetsRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 14,
  },
  presetChip: {
    backgroundColor: COLORS.cardSecondary,
    paddingVertical: 6,
    paddingHorizontal: 10,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: COLORS.border,
  },
  presetText: {
    color: COLORS.primary,
    fontSize: 11,
    fontWeight: '600',
  },
  resultBanner: {
    padding: 10,
    borderRadius: 8,
    borderWidth: 1,
    marginBottom: 14,
  },
  resultText: {
    fontSize: 12,
    fontWeight: '600',
    textAlign: 'center',
  },
  actionRow: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 6,
  },
  btn: {
    flex: 1,
    paddingVertical: 12,
    borderRadius: 10,
    alignItems: 'center',
    justifyContent: 'center',
  },
  btnTest: {
    backgroundColor: COLORS.surface,
    borderWidth: 1,
    borderColor: COLORS.borderHighlight,
  },
  btnTestText: {
    color: COLORS.primary,
    fontWeight: '700',
    fontSize: 13,
  },
  btnSave: {
    backgroundColor: COLORS.primary,
  },
  btnSaveText: {
    color: '#ffffff',
    fontWeight: '800',
    fontSize: 13,
  },
  btnClose: {
    marginTop: 12,
    alignItems: 'center',
  },
  btnCloseText: {
    color: COLORS.textMuted,
    fontSize: 12,
  },
});

