// components/ui/app-download-section.tsx
"use client";

import * as React from "react";
import { motion } from "framer-motion";
import { cn } from "@/lib/utils";
import { Download, Smartphone } from "lucide-react";

// Define the types for the props to ensure type safety and clarity
export interface Feature {
  icon: React.ReactNode;
  title: string;
}

export interface Benefit {
  icon: React.ReactNode;
  title: string;
}

export interface AppDownloadSectionProps {
  title: string;
  subtitle: string;
  features: Feature[];
  benefits: Benefit[];
  qrCodeUrl: string;
  qrCodeAlt: string;
  mainImageUrl: string;
  mainImageAlt: string;
  /** Optional direct link for APK download */
  apkDownloadUrl?: string;
  apkVersion?: string;
  apkSize?: string;
  className?: string;
}

// Animation variants for Framer Motion
const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: {
      staggerChildren: 0.1,
    },
  },
};

const itemVariants = {
  hidden: { y: 20, opacity: 0 },
  visible: {
    y: 0,
    opacity: 1,
    transition: {
      type: "spring",
      stiffness: 100,
    },
  },
};

const imageVariants = {
  hidden: { x: 50, opacity: 0, scale: 0.9 },
  visible: {
    x: 0,
    opacity: 1,
    scale: 1,
    transition: {
      type: "spring",
      duration: 1.2,
      bounce: 0.3,
    },
  },
};

export const AppDownloadSection = ({
  title,
  subtitle,
  features,
  benefits,
  qrCodeUrl,
  qrCodeAlt,
  mainImageUrl,
  mainImageAlt,
  apkDownloadUrl = "/api/download/apk",
  apkVersion = "v1.2.0",
  apkSize = "48 MB",
  className,
}: AppDownloadSectionProps) => {
  return (
    <section className={cn("w-full bg-background text-foreground py-12 lg:py-24", className)}>
      <motion.div
        className="container mx-auto grid grid-cols-1 lg:grid-cols-2 gap-8 lg:gap-16 items-center px-4"
        initial="hidden"
        whileInView="visible"
        viewport={{ once: true, amount: 0.3 }}
        variants={containerVariants}
      >
        {/* Left Content Column */}
        <div className="flex flex-col space-y-8">
          <motion.div className="space-y-2" variants={itemVariants}>
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold uppercase tracking-wider bg-primary/10 text-primary border border-primary/20 w-fit">
              <Smartphone className="w-3.5 h-3.5" />
              <span>Android Mobile Companion</span>
            </div>
            <h2 className="text-3xl md:text-4xl font-bold tracking-tight">{title}</h2>
            <p className="text-muted-foreground text-lg">{subtitle}</p>
          </motion.div>

          {/* Features Section */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
            {features.map((feature, index) => (
              <motion.div
                key={index}
                className="flex flex-col items-center text-center space-y-2 p-3 rounded-xl bg-card border border-border/50 hover:border-primary/40 transition-colors"
                variants={itemVariants}
              >
                <div className="flex items-center justify-center w-12 h-12 rounded-full bg-muted text-primary">
                  {feature.icon}
                </div>
                <span className="text-sm font-medium">{feature.title}</span>
              </motion.div>
            ))}
          </div>

          {/* QR Code and Direct Download Button Section */}
          <motion.div
            className="flex flex-col sm:flex-row items-center gap-6 p-5 rounded-2xl bg-card border border-border/60 shadow-lg"
            variants={itemVariants}
          >
            <div className="flex flex-col items-center space-y-2">
              <img
                src={qrCodeUrl}
                alt={qrCodeAlt}
                className="w-36 h-36 rounded-lg border bg-white p-2 shadow-inner"
              />
              <p className="text-xs text-muted-foreground font-mono">Scan QR to Install</p>
            </div>

            <div className="flex flex-col space-y-3 text-center sm:text-left flex-1">
              <div>
                <h4 className="text-base font-semibold">Direct APK Installation</h4>
                <p className="text-xs text-muted-foreground">
                  For coaching staff & handheld court analysis. Standalone sideload APK package.
                </p>
              </div>

              {apkDownloadUrl && (
                <div className="flex flex-col sm:flex-row items-center gap-3">
                  <a
                    href={apkDownloadUrl}
                    download="VolleyTactix-v1.0.apk"
                    className="inline-flex items-center justify-center gap-2.5 px-6 py-3 rounded-xl font-semibold text-sm bg-primary text-primary-foreground shadow-md hover:bg-primary/90 transition-all hover:scale-105 active:scale-95 w-full sm:w-auto"
                  >
                    <Download className="w-4 h-4" />
                    <span>Download APK</span>
                    <span className="text-[11px] px-1.5 py-0.5 rounded bg-black/20 font-mono">
                      {apkVersion}
                    </span>
                  </a>
                  <span className="text-xs text-muted-foreground font-mono">
                    {apkSize} • Android 9.0+
                  </span>
                </div>
              )}
            </div>
          </motion.div>

          {/* Benefits Section */}
          <div className="grid grid-cols-2 md:grid-cols-3 gap-6 pt-4">
            {benefits.map((benefit, index) => (
              <motion.div key={index} className="flex items-center space-x-2" variants={itemVariants}>
                <div className="text-primary">{benefit.icon}</div>
                <span className="text-sm font-medium">{benefit.title}</span>
              </motion.div>
            ))}
          </div>
        </div>

        {/* Right Image Column */}
        <motion.div className="flex items-center justify-center relative" variants={imageVariants}>
          <div className="absolute inset-0 bg-primary/10 blur-3xl rounded-full -z-10 transform scale-75" />
          <img
            src={mainImageUrl}
            alt={mainImageAlt}
            className="max-w-md w-full h-auto object-contain rounded-2xl drop-shadow-2xl border border-border/40"
          />
        </motion.div>
      </motion.div>
    </section>
  );
};

export default AppDownloadSection;

