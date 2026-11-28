"use client";

import { useState, useEffect } from "react";
import ScrollExpandMedia from "@/components/ui/scroll-expansion-hero";

interface MediaAbout {
  overview: string;
  conclusion: string;
}

interface MediaContent {
  src: string;
  poster?: string;
  background: string;
  title: string;
  date: string;
  scrollToExpand: string;
  about: MediaAbout;
}

interface MediaContentCollection {
  [key: string]: MediaContent;
}

const sampleMediaContent: MediaContentCollection = {
  video: {
    src: "/static/outputs/coord_attack_demo.mp4",
    poster: "/static/volleyball_poland_usa.jpg",
    background: "/static/volleyball_poland_brazil.jpg",
    title: "VolleyTactix AI Tactical Intelligence",
    date: "Olympic Final Analytics",
    scrollToExpand: "Scroll Down to Expand Arena",
    about: {
      overview:
        "VolleyTactix AI transforms broadcast volleyball match footage into real-time kinetic and tactical intelligence. Dual-camera detection tracks all 6 players and ball coordinates across consecutive frames, classifying coordinated attack, perimeter defense, block formations, and coverage breakdowns.",
      conclusion:
        "Trained across 13 sequence classification architectures including HistGradientBoosting (66.8% LOVO), InceptionTime, TCN, and Mamba state space models. Seamlessly inspect rally telemetry, player velocities, and spatial fingerprints.",
    },
  },
  image: {
    src: "/static/volleyball_poland_usa.jpg",
    background: "/static/volleyball_poland_brazil.jpg",
    title: "Whole-Team Spatial Coordination",
    date: "Paris 2024 Gold Medal Rally",
    scrollToExpand: "Scroll Down to Expand Arena",
    about: {
      overview:
        "Spatial bounding boxes and homography mapping project broadcast pixel coordinates onto standardized 9m x 18m FIVB volleyball court dimensions. Visual radar accurately tracks setter position, attacker approach speed, and block timing.",
      conclusion:
        "The tactical intelligence framework achieves state-of-the-art formation classification, providing coaches, analysts, and broadcast teams with live automated tactical feedback.",
    },
  },
};

const MediaContent = ({ mediaType }: { mediaType: "video" | "image" }) => {
  const currentMedia = sampleMediaContent[mediaType];

  return (
    <div className="max-w-4xl mx-auto text-white">
      <h2 className="text-3xl font-bold mb-6 text-white">
        About VolleyTactix AI Intelligence
      </h2>
      <p className="text-lg mb-8 text-slate-300 leading-relaxed">
        {currentMedia.about.overview}
      </p>

      <p className="text-lg mb-8 text-slate-300 leading-relaxed">
        {currentMedia.about.conclusion}
      </p>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mt-8">
        <div className="p-6 rounded-2xl bg-white/5 border border-white/10 backdrop-blur-md">
          <div className="text-lime-400 text-3xl font-bold mb-2">13 Models</div>
          <p className="text-slate-400 text-sm">Full ensemble comparison from HGB to Deep Mamba SSM.</p>
        </div>
        <div className="p-6 rounded-2xl bg-white/5 border border-white/10 backdrop-blur-md">
          <div className="text-lime-400 text-3xl font-bold mb-2">66.8% LOVO</div>
          <p className="text-slate-400 text-sm">Rigorous Leave-One-Video-Out cross-validation accuracy.</p>
        </div>
        <div className="p-6 rounded-2xl bg-white/5 border border-white/10 backdrop-blur-md">
          <div className="text-lime-400 text-3xl font-bold mb-2">29 Frames</div>
          <p className="text-slate-400 text-sm">Temporal kinetic sequence modeling with ball & 6-player tracking.</p>
        </div>
      </div>
    </div>
  );
};

export default function ScrollExpansionHeroDemo() {
  const [mediaType, setMediaType] = useState<"video" | "image">("video");
  const currentMedia = sampleMediaContent[mediaType];

  useEffect(() => {
    window.scrollTo(0, 0);
    const resetEvent = new Event("resetSection");
    window.dispatchEvent(resetEvent);
  }, [mediaType]);

  return (
    <div className="min-h-screen bg-[#070b14]">
      <div className="fixed top-6 right-6 z-50 flex gap-2">
        <button
          onClick={() => setMediaType("video")}
          className={`px-4 py-2 rounded-xl text-sm font-semibold transition-all ${
            mediaType === "video"
              ? "bg-[#ccff00] text-black shadow-lg shadow-[#ccff00]/30"
              : "bg-black/60 text-white border border-white/20 backdrop-blur-md hover:bg-white/10"
          }`}
        >
          ▶ Video Mode
        </button>

        <button
          onClick={() => setMediaType("image")}
          className={`px-4 py-2 rounded-xl text-sm font-semibold transition-all ${
            mediaType === "image"
              ? "bg-[#ccff00] text-black shadow-lg shadow-[#ccff00]/30"
              : "bg-black/60 text-white border border-white/20 backdrop-blur-md hover:bg-white/10"
          }`}
        >
          📷 Image Mode
        </button>
      </div>

      <ScrollExpandMedia
        mediaType={mediaType}
        mediaSrc={currentMedia.src}
        posterSrc={mediaType === "video" ? currentMedia.poster : undefined}
        bgImageSrc={currentMedia.background}
        title={currentMedia.title}
        date={currentMedia.date}
        scrollToExpand={currentMedia.scrollToExpand}
        textBlend
      >
        <MediaContent mediaType={mediaType} />
      </ScrollExpandMedia>
    </div>
  );
}

