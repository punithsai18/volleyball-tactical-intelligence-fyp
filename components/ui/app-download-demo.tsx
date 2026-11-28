// components/ui/app-download-demo.tsx
"use client";

import * as React from "react";
import { AppDownloadSection } from "@/components/ui/app-download-section";
import {
  Activity,
  Award,
  Cpu,
  Crosshair,
  Lock,
  ShieldCheck,
  Zap,
} from "lucide-react";

export const AppDownloadDemo = () => {
  const componentProps = {
    title: "Download VolleyTactix Android App",
    subtitle:
      "FIVB Olympic Volleyball Spatial Tracking, Spike Velocity Radar, and 13-Model Tactical Inference directly in your pocket.",
    features: [
      {
        icon: <Cpu size={24} />,
        title: "13 Offline PyTorch Models",
      },
      {
        icon: <Zap size={24} />,
        title: "126 km/h Spike Radar",
      },
      {
        icon: <Activity size={24} />,
        title: "4 Tactical Classes",
      },
      {
        icon: <Crosshair size={24} />,
        title: "9m × 18m Court Grid",
      },
    ],
    benefits: [
      {
        icon: <ShieldCheck size={20} />,
        title: "Offline Local Inference",
      },
      {
        icon: <Award size={20} />,
        title: "Olympic FIVB Certified Metrics",
      },
      {
        icon: <Lock size={20} />,
        title: "Encrypted Match Telemetry",
      },
    ],
    qrCodeUrl:
      "https://api.qrserver.com/v1/create-qr-code/?size=200x200&data=https%3A%2F%2Fvolleytactix.ai%2Fdownload%2Fapk",
    qrCodeAlt: "Scan QR code to download VolleyTactix Android APK",
    mainImageUrl:
      "https://images.unsplash.com/photo-1592656094267-764a45160876?auto=format&fit=crop&w=1000&q=80",
    mainImageAlt: "VolleyTactix Olympic Intelligence tactical court analytics display",
    apkDownloadUrl: "/api/download/apk",
    apkVersion: "v1.2.0",
    apkSize: "48 MB",
  };

  return (
    <div className="w-full min-h-screen bg-background">
      <AppDownloadSection {...componentProps} />
    </div>
  );
};

export default AppDownloadDemo;

