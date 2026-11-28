"use client";

import React, { useState, useEffect } from "react";
import Image from "next/image";
import ScrollExpandMedia from "@/components/ui/scroll-expansion-hero";
import GlyphPortal from "@/components/ui/glyph-portal";

// Types
type ActiveView = "live-hud" | "scroll-hero" | "glyph-portal" | "models-leaderboard";

export default function VolleyballTacticalDashboard() {
  const [activeView, setActiveView] = useState<ActiveView>("glyph-portal");
  const [activeSet, setActiveSet] = useState<number>(1);
  const [liveSpeed, setLiveSpeed] = useState<number>(128);
  const [liveSpin, setLiveSpin] = useState<number>(2850);
  const [liveAngle, setLiveAngle] = useState<number>(24);

  // Live Telemetry Natural Micro-Fluctuations
  useEffect(() => {
    const timer = setInterval(() => {
      setLiveSpeed(Math.floor(126 + Math.random() * 6));
      setLiveSpin(Math.floor(2820 + Math.random() * 70));
      setLiveAngle(Math.floor(23 + Math.random() * 3));
    }, 900);
    return () => clearInterval(timer);
  }, []);

  return (
    <main className="min-h-screen bg-[#070b14] text-white flex flex-col">
      {/* Top Glass Navigation Header */}
      <header className="sticky top-0 z-50 flex items-center justify-between px-6 py-4 bg-[#0e1424]/80 backdrop-blur-xl border-b border-white/10">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-full bg-[#ccff00]/15 border border-[#ccff00]/30 flex items-center justify-center shadow-[0_0_16px_rgba(204,255,0,0.3)]">
            <svg className="w-6 h-6 text-[#ccff00]" viewBox="0 0 24 24" fill="none" stroke="currentColor">
              <circle cx="12" cy="12" r="10" stroke="#ccff00" strokeWidth="2.2" />
              <path d="M12 2c0 5-3 8-7 9.5" stroke="#ccff00" strokeWidth="1.8" strokeLinecap="round" />
              <path d="M2 14c4 1 7.5.5 10-2" stroke="#ccff00" strokeWidth="1.8" strokeLinecap="round" />
              <path d="M12 12c2.5 1.5 4 4.5 4.5 8.5" stroke="#ccff00" strokeWidth="1.8" strokeLinecap="round" />
              <path d="M19 5.5c-3.5 2-5.5 4.5-7 6.5" stroke="#ccff00" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-white flex items-center gap-2">
              VolleyTactix AI
              <span className="text-[10px] font-extrabold uppercase px-2 py-0.5 rounded-full bg-[#ccff00]/20 text-[#ccff00] border border-[#ccff00]/40 tracking-wider">
                Olympic Final
              </span>
            </h1>
            <p className="text-xs text-slate-400">Whole-Team Spatial Tracking & 13 Sequence Classifiers</p>
          </div>
        </div>

        {/* View Switcher Tabs */}
        <div className="flex items-center gap-2 bg-white/5 p-1 rounded-full border border-white/10">
          <button
            onClick={() => setActiveView("live-hud")}
            className={`px-4 py-1.5 rounded-full text-xs font-semibold transition-all ${
              activeView === "live-hud"
                ? "bg-[#ccff00] text-black shadow-lg shadow-[#ccff00]/25"
                : "text-slate-300 hover:text-white"
            }`}
          >
            Live Match HUD
          </button>
          <button
            onClick={() => setActiveView("scroll-hero")}
            className={`px-4 py-1.5 rounded-full text-xs font-semibold transition-all ${
              activeView === "scroll-hero"
                ? "bg-[#ccff00] text-black shadow-lg shadow-[#ccff00]/25"
                : "text-slate-300 hover:text-white"
            }`}
          >
            Scroll Expand Hero
          </button>
          <button
            onClick={() => setActiveView("glyph-portal")}
            className={`px-4 py-1.5 rounded-full text-xs font-semibold transition-all ${
              activeView === "glyph-portal"
                ? "bg-[#ccff00] text-black shadow-lg shadow-[#ccff00]/25"
                : "text-slate-300 hover:text-white"
            }`}
          >
            3D VOLLEY Portal
          </button>
          <button
            onClick={() => setActiveView("models-leaderboard")}
            className={`px-4 py-1.5 rounded-full text-xs font-semibold transition-all ${
              activeView === "models-leaderboard"
                ? "bg-[#ccff00] text-black shadow-lg shadow-[#ccff00]/25"
                : "text-slate-300 hover:text-white"
            }`}
          >
            13 Models Leaderboard
          </button>
        </div>
      </header>

      {/* VIEW 1: LIVE VOLLEYBALL HUD VIEWPORT */}
      {activeView === "live-hud" && (
        <div className="flex-1 p-4 grid grid-cols-1 lg:grid-cols-4 gap-4 max-w-[1800px] mx-auto w-full">
          {/* Main Court Arena (Cols 1-3) */}
          <div className="lg:col-span-3 relative rounded-3xl overflow-hidden border border-white/10 bg-[#040814] shadow-2xl min-h-[640px] flex flex-col justify-between p-6">
            {/* Background Olympic Volleyball Match Image */}
            <div className="absolute inset-0 z-0">
              <img
                src="/static/volleyball_poland_usa.jpg"
                alt="Poland vs USA Olympic Volleyball"
                className="w-full h-full object-cover object-center"
              />
              <div className="absolute inset-0 bg-gradient-to-t from-[#040814]/90 via-transparent to-[#040814]/60" />
            </div>

            {/* Top Match Tag */}
            <div className="relative z-10 flex items-center justify-between">
              <div className="bg-[#0b1220]/80 backdrop-blur-md px-4 py-2 rounded-2xl border border-white/10 flex items-center gap-2">
                <span className="w-2.5 h-2.5 rounded-full bg-[#ccff00] animate-pulse" />
                <span className="text-xs font-semibold text-white">LIVE MATCH &bull; Paris 2024 Gold Medal Final</span>
              </div>
              <div className="bg-[#0b1220]/80 backdrop-blur-md px-4 py-2 rounded-2xl border border-white/10 text-xs font-medium text-slate-300">
                Active Architecture: <span className="text-[#ccff00] font-bold">#1 HistGradientBoosting (66.8% LOVO)</span>
              </div>
            </div>

            {/* Live HUD Telemetry Overlay on Net/Ball */}
            <div className="absolute top-[26%] left-[45%] -translate-x-1/2 -translate-y-1/2 z-20 flex flex-col items-center pointer-events-none">
              <div className="flex items-center gap-6 mb-2">
                <div className="bg-[#0b1220]/80 backdrop-blur-md px-3 py-1.5 rounded-xl border border-white/10 flex flex-col items-center">
                  <span className="text-[10px] uppercase font-bold text-slate-400">Spike Speed</span>
                  <span className="text-2xl font-extrabold text-white font-mono">{liveSpeed} <small className="text-xs text-slate-400 font-sans">km/h</small></span>
                </div>
                <div className="bg-[#0b1220]/80 backdrop-blur-md px-3 py-1.5 rounded-xl border border-white/10 flex flex-col items-center">
                  <span className="text-[10px] uppercase font-bold text-slate-400">Ball Topspin</span>
                  <span className="text-2xl font-extrabold text-white font-mono">{liveSpin} <small className="text-xs text-slate-400 font-sans">rpm</small></span>
                </div>
              </div>

              {/* Arc Dial Visualizer */}
              <div className="relative w-36 h-20 flex items-center justify-center">
                <svg className="w-full h-full" viewBox="0 0 200 110">
                  <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="#ccff00" strokeWidth="3" strokeDasharray="6,4" opacity="0.8" />
                  <line x1="100" y1="100" x2="148" y2="35" stroke="#ccff00" strokeWidth="3" strokeLinecap="round" />
                </svg>
                {/* Reticle */}
                <div className="absolute top-12 left-1/2 -translate-x-1/2 -translate-y-1/2 w-8 h-8 rounded-full border border-dashed border-[#ccff00] animate-spin flex items-center justify-center shadow-[0_0_12px_#ccff00]">
                  <div className="w-2.5 h-2.5 rounded-full bg-[#ccff00]" />
                </div>
              </div>

              <div className="bg-[#0b1220]/80 backdrop-blur-md px-3 py-1 rounded-full border border-white/10 mt-3 text-center">
                <span className="text-[11px] text-slate-400">Downward Attack Angle: </span>
                <span className="text-sm font-bold text-[#ccff00] font-mono">{liveAngle}°</span>
              </div>
            </div>

            {/* Bottom Floating Glass Cards */}
            <div className="relative z-10 flex flex-wrap gap-4 mt-auto">
              {/* Card 1: Heatmap */}
              <div className="bg-[#0b1220]/80 backdrop-blur-xl p-4 rounded-2xl border border-white/10 w-80 shadow-xl">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs font-bold text-white">Attack Heat Map (FIVB 9m × 9m)</span>
                  <div className="flex bg-white/10 p-0.5 rounded-full text-[10px]">
                    {[1, 2, 3].map((set) => (
                      <button
                        key={set}
                        onClick={() => setActiveSet(set)}
                        className={`px-2 py-0.5 rounded-full font-bold transition-all ${
                          activeSet === set ? "bg-[#ccff00] text-black" : "text-slate-300"
                        }`}
                      >
                        Set 0{set}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div className="p-2 rounded-xl bg-black/40 border border-white/5 flex flex-col">
                    <span className="text-slate-400 text-[10px]">Front Row Attack</span>
                    <strong className="text-white text-sm">Zone 4 & 3: 84%</strong>
                    <div className="w-full h-1.5 rounded-full bg-white/10 mt-2 overflow-hidden">
                      <div className="h-full bg-[#ccff00] rounded-full" style={{ width: "84%" }} />
                    </div>
                  </div>
                  <div className="p-2 rounded-xl bg-black/40 border border-white/5 flex flex-col">
                    <span className="text-slate-400 text-[10px]">Floor Dig Coverage</span>
                    <strong className="text-white text-sm">Zone 5 & 6: 79%</strong>
                    <div className="w-full h-1.5 rounded-full bg-white/10 mt-2 overflow-hidden">
                      <div className="h-full bg-sky-400 rounded-full" style={{ width: "79%" }} />
                    </div>
                  </div>
                </div>
              </div>

              {/* Card 2: Match Series Sets */}
              <div className="bg-[#0b1220]/80 backdrop-blur-xl p-4 rounded-2xl border border-white/10 w-96 shadow-xl">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-bold text-white">Sets &bull; 25-22, 23-25, 25-21, 26-24</span>
                  <span className="text-[10px] text-[#ccff00] font-bold">MATCH POINT</span>
                </div>
                <div className="flex items-center justify-between gap-4 mt-2">
                  <div className="flex items-center gap-2">
                    <span className="text-2xl">🇵🇱</span>
                    <div>
                      <div className="text-xs font-bold text-white">Poland (POL)</div>
                      <div className="text-[10px] text-slate-400">Sets Won: 03</div>
                    </div>
                  </div>
                  <div className="text-2xl font-mono font-bold text-white">03 - 01</div>
                  <div className="flex items-center gap-2 text-right">
                    <div>
                      <div className="text-xs font-bold text-white">USA (USA)</div>
                      <div className="text-[10px] text-slate-400">Sets Won: 01</div>
                    </div>
                    <span className="text-2xl">🇺🇸</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Right Floating Glass Telemetry Panel (Col 4) */}
          <div className="bg-[#0e1424]/70 backdrop-blur-xl p-5 rounded-3xl border border-white/10 flex flex-col gap-5 shadow-2xl">
            <div className="flex items-center justify-between border-b border-white/10 pb-3">
              <span className="text-sm font-bold text-white">Head-to-Head Telemetry</span>
              <span className="text-[10px] uppercase font-bold text-[#ccff00] bg-[#ccff00]/10 px-2.5 py-1 rounded-full border border-[#ccff00]/30">
                FIVB Live
              </span>
            </div>

            {/* Comparative Stats (Poland vs USA) */}
            <div className="flex flex-col gap-4 text-xs">
              <div>
                <div className="flex justify-between font-semibold mb-1">
                  <span className="text-[#ccff00]">58%</span>
                  <span className="text-slate-400">Spike Success</span>
                  <span className="text-indigo-400">52%</span>
                </div>
                <div className="flex h-1.5 rounded-full bg-white/10 overflow-hidden gap-1">
                  <div className="bg-[#ccff00] rounded-full" style={{ width: "53%" }} />
                  <div className="bg-indigo-500 rounded-full" style={{ width: "47%" }} />
                </div>
              </div>

              <div>
                <div className="flex justify-between font-semibold mb-1">
                  <span className="text-[#ccff00]">128 km/h</span>
                  <span className="text-slate-400">Max Spike Speed</span>
                  <span className="text-indigo-400">122 km/h</span>
                </div>
                <div className="flex h-1.5 rounded-full bg-white/10 overflow-hidden gap-1">
                  <div className="bg-[#ccff00] rounded-full" style={{ width: "52%" }} />
                  <div className="bg-indigo-500 rounded-full" style={{ width: "48%" }} />
                </div>
              </div>

              <div>
                <div className="flex justify-between font-semibold mb-1">
                  <span className="text-[#ccff00]">72%</span>
                  <span className="text-slate-400">Reception Accuracy</span>
                  <span className="text-indigo-400">68%</span>
                </div>
                <div className="flex h-1.5 rounded-full bg-white/10 overflow-hidden gap-1">
                  <div className="bg-[#ccff00] rounded-full" style={{ width: "51%" }} />
                  <div className="bg-indigo-500 rounded-full" style={{ width: "49%" }} />
                </div>
              </div>

              <div>
                <div className="flex justify-between font-semibold mb-1">
                  <span className="text-[#ccff00]">44%</span>
                  <span className="text-slate-400">Block Efficiency</span>
                  <span className="text-indigo-400">39%</span>
                </div>
                <div className="flex h-1.5 rounded-full bg-white/10 overflow-hidden gap-1">
                  <div className="bg-[#ccff00] rounded-full" style={{ width: "53%" }} />
                  <div className="bg-indigo-500 rounded-full" style={{ width: "47%" }} />
                </div>
              </div>

              <div>
                <div className="flex justify-between font-semibold mb-1">
                  <span className="text-[#ccff00]">0.24s</span>
                  <span className="text-slate-400">Setter Reaction</span>
                  <span className="text-indigo-400">0.28s</span>
                </div>
                <div className="flex h-1.5 rounded-full bg-white/10 overflow-hidden gap-1">
                  <div className="bg-[#ccff00] rounded-full" style={{ width: "54%" }} />
                  <div className="bg-indigo-500 rounded-full" style={{ width: "46%" }} />
                </div>
              </div>
            </div>

            {/* Recent Points Timeline */}
            <div className="mt-2 border-t border-white/10 pt-4 flex flex-col gap-2.5">
              <span className="text-xs font-bold text-white mb-1">Recent Rally Points</span>
              
              <div className="p-2.5 rounded-xl bg-white/5 border border-white/5 flex items-center justify-between text-xs">
                <div>
                  <div className="font-semibold text-white">Pipe Attack Kill</div>
                  <div className="text-[10px] text-slate-400">Bartosz Kurek #6 (POL)</div>
                </div>
                <div className="text-right">
                  <span className="px-1.5 py-0.5 rounded text-[9px] font-bold bg-green-500/20 text-green-400 border border-green-500/40">POINT</span>
                  <div className="text-[11px] font-mono text-slate-400 mt-0.5">25-22</div>
                </div>
              </div>

              <div className="p-2.5 rounded-xl bg-white/5 border border-white/5 flex items-center justify-between text-xs">
                <div>
                  <div className="font-semibold text-white">Triple Block Kill</div>
                  <div className="text-[10px] text-slate-400">Kochanowski / Bieniek</div>
                </div>
                <div className="text-right">
                  <span className="px-1.5 py-0.5 rounded text-[9px] font-bold bg-sky-500/20 text-sky-400 border border-sky-500/40">BLOCK</span>
                  <div className="text-[11px] font-mono text-slate-400 mt-0.5">24-22</div>
                </div>
              </div>

              <div className="p-2.5 rounded-xl bg-white/5 border border-white/5 flex items-center justify-between text-xs">
                <div>
                  <div className="font-semibold text-white">Jump Serve Ace</div>
                  <div className="text-[10px] text-slate-400">Wilfredo León #9 (POL)</div>
                </div>
                <div className="text-right">
                  <span className="px-1.5 py-0.5 rounded text-[9px] font-bold bg-yellow-500/20 text-yellow-400 border border-yellow-500/40">ACE</span>
                  <div className="text-[11px] font-mono text-slate-400 mt-0.5">23-21</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* VIEW 2: SCROLL EXPANSION HERO */}
      {activeView === "scroll-hero" && (
        <div className="flex-1">
          <ScrollExpandMedia
            mediaType="video"
            mediaSrc="/static/outputs/coord_attack_demo.mp4"
            posterSrc="/static/volleyball_poland_usa.jpg"
            bgImageSrc="/static/volleyball_poland_brazil.jpg"
            title="VOLLEYBALL TACTICAL INTELLIGENCE"
            date="Olympic Final &bull; 6-Player Spatial Tracking"
            scrollToExpand="Scroll to Expand Arena"
            textBlend
          >
            <div className="max-w-4xl mx-auto py-12 text-white">
              <h2 className="text-3xl font-bold mb-6">About VolleyTactix AI Architecture</h2>
              <p className="text-lg text-slate-300 mb-8 leading-relaxed">
                VolleyTactix AI transforms broadcast volleyball match footage into real-time kinetic and tactical intelligence. Dual-camera detection tracks all 6 players and ball coordinates across consecutive frames, classifying coordinated attack, perimeter defense, block formations, and coverage breakdowns.
              </p>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div className="p-6 rounded-2xl bg-white/5 border border-white/10">
                  <div className="text-3xl font-bold text-[#ccff00] mb-2">13 Models</div>
                  <p className="text-sm text-slate-400">Evaluated across ML ensembles, TCN, BiLSTM, and Mamba state space models.</p>
                </div>
                <div className="p-6 rounded-2xl bg-white/5 border border-white/10">
                  <div className="text-3xl font-bold text-[#ccff00] mb-2">66.8% LOVO</div>
                  <p className="text-sm text-slate-400">Strict Leave-One-Video-Out cross-validation ensuring zero data leakage.</p>
                </div>
                <div className="p-6 rounded-2xl bg-white/5 border border-white/10">
                  <div className="text-3xl font-bold text-[#ccff00] mb-2">29 Frames</div>
                  <p className="text-sm text-slate-400">14-channel spatial coordinate tracking capturing full rally dynamics.</p>
                </div>
              </div>
            </div>
          </ScrollExpandMedia>
        </div>
      )}

      {/* VIEW 3: FULL-PAGE 3D GLYPH PORTAL CAMERA */}
      {activeView === "glyph-portal" && (
        <div className="fixed inset-0 z-50 w-screen h-screen overflow-y-auto bg-[#030712]">
          <div className="absolute top-6 right-8 z-50">
            <button
              onClick={() => setActiveView("live-hud")}
              className="px-6 py-3 rounded-full bg-[#ccff00] text-black font-extrabold text-sm shadow-[0_0_25px_rgba(204,255,0,0.5)] hover:scale-105 transition-all flex items-center gap-2"
            >
              <span>Enter Live Arena</span>
              <span>↘</span>
            </button>
          </div>
          <GlyphPortal
            word="VOLLEY"
            fontWeight={900}
            scrollLength={2.4}
            interactive={true}
            enterLabel="Step Inside Spatial Core"
            background={
              <div className="absolute inset-0">
                <img
                  src="/static/volleyball_poland_usa.jpg"
                  alt="Poland vs USA Olympic Volleyball"
                  className="w-full h-full object-cover brightness-50 contrast-125"
                />
                <div className="absolute inset-0 bg-gradient-to-t from-[#030712] via-transparent to-[#030712]/70" />
              </div>
            }
            front={
              <div className="p-8 text-center flex flex-col items-center">
                <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-[#ccff00]/15 border border-[#ccff00]/30 text-[#ccff00] text-xs font-bold uppercase tracking-widest mb-3 shadow-[0_0_20px_rgba(204,255,0,0.2)]">
                  FIVB Olympic AI
                </div>
                <h2 className="text-xl font-bold text-white tracking-wider mb-2">VOLLEYTACTIX INTELLIGENCE</h2>
                <p className="text-slate-400 text-sm">Scroll down to drive the camera into the 6-player spatial tracking core.</p>
              </div>
            }
          >
            <div className="max-w-4xl mx-auto p-12 text-center flex flex-col items-center gap-6">
              <h2 className="text-4xl lg:text-5xl font-black text-white tracking-tight">Whole-Court Kinetic Intelligence</h2>
              <p className="text-lg text-slate-300 max-w-2xl">
                Tracking 6 players and ball trajectory synchronized across 29 broadcast video frames calibrated to FIVB 9m × 18m dimensions.
              </p>
              <button
                onClick={() => setActiveView("live-hud")}
                className="mt-4 px-8 py-4 rounded-full bg-[#ccff00] text-black font-extrabold text-base shadow-[0_0_30px_rgba(204,255,0,0.4)] hover:scale-105 transition-all flex items-center gap-3"
              >
                <span>Launch Live Match HUD & Radar Analyzer</span>
                <span>↘</span>
              </button>
            </div>
          </GlyphPortal>
        </div>
      )}

      {/* VIEW 4: 13-MODEL BENCHMARKING LEADERBOARD */}
      {activeView === "models-leaderboard" && (
        <div className="flex-1 p-8 max-w-6xl mx-auto w-full">
          <div className="p-6 rounded-3xl bg-[#0e1424]/80 backdrop-blur-xl border border-white/10 shadow-2xl">
            <h2 className="text-2xl font-bold text-white mb-2">13-Model Benchmarking Leaderboard</h2>
            <p className="text-sm text-slate-400 mb-6">Leave-One-Video-Out (LOVO) cross-validation evaluation on broadcast match footage</p>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400">
                    <th className="py-3 px-4">Rank</th>
                    <th className="py-3 px-4">Model Architecture</th>
                    <th className="py-3 px-4">Category</th>
                    <th className="py-3 px-4">Test Accuracy</th>
                    <th className="py-3 px-4">Test F1 Score</th>
                    <th className="py-3 px-4">Highlights</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  <tr className="hover:bg-white/5">
                    <td className="py-3 px-4 font-bold text-[#ccff00]">#1</td>
                    <td className="py-3 px-4 font-semibold text-white">HistGradientBoosting</td>
                    <td className="py-3 px-4 text-xs font-semibold text-[#ccff00]">ML Ensemble</td>
                    <td className="py-3 px-4 font-bold text-white">66.8%</td>
                    <td className="py-3 px-4 text-slate-300">0.662</td>
                    <td className="py-3 px-4 text-xs text-slate-400">Gold Standard &bull; Best Overall LOVO</td>
                  </tr>
                  <tr className="hover:bg-white/5">
                    <td className="py-3 px-4 font-bold text-[#ccff00]">#2</td>
                    <td className="py-3 px-4 font-semibold text-white">InceptionTime Deep CNN</td>
                    <td className="py-3 px-4 text-xs font-semibold text-sky-400">Deep Learning</td>
                    <td className="py-3 px-4 font-bold text-white">64.9%</td>
                    <td className="py-3 px-4 text-slate-300">0.644</td>
                    <td className="py-3 px-4 text-xs text-slate-400">Best Deep Model &bull; Multi-Scale Inception</td>
                  </tr>
                  <tr className="hover:bg-white/5">
                    <td className="py-3 px-4 font-bold text-[#ccff00]">#3</td>
                    <td className="py-3 px-4 font-semibold text-white">ExtraTrees</td>
                    <td className="py-3 px-4 text-xs font-semibold text-[#ccff00]">ML Ensemble</td>
                    <td className="py-3 px-4 font-bold text-white">64.9%</td>
                    <td className="py-3 px-4 text-slate-300">0.642</td>
                    <td className="py-3 px-4 text-xs text-slate-400">Extremely Randomized &bull; Robust Spatial Split</td>
                  </tr>
                  <tr className="hover:bg-white/5">
                    <td className="py-3 px-4 font-bold text-slate-400">#4</td>
                    <td className="py-3 px-4 font-semibold text-white">GradientBoosting</td>
                    <td className="py-3 px-4 text-xs font-semibold text-[#ccff00]">ML Ensemble</td>
                    <td className="py-3 px-4 font-bold text-white">64.8%</td>
                    <td className="py-3 px-4 text-slate-300">0.645</td>
                    <td className="py-3 px-4 text-xs text-slate-400">Sequential Residual Trees</td>
                  </tr>
                  <tr className="hover:bg-white/5">
                    <td className="py-3 px-4 font-bold text-slate-400">#11</td>
                    <td className="py-3 px-4 font-semibold text-white">Temporal ConvNet (TCN)</td>
                    <td className="py-3 px-4 text-xs font-semibold text-sky-400">Deep Learning</td>
                    <td className="py-3 px-4 font-bold text-white">49.0%</td>
                    <td className="py-3 px-4 text-slate-300">0.485</td>
                    <td className="py-3 px-4 text-xs text-slate-400">Dilated Causal 1D Convolutions</td>
                  </tr>
                  <tr className="hover:bg-white/5">
                    <td className="py-3 px-4 font-bold text-slate-400">#12</td>
                    <td className="py-3 px-4 font-semibold text-white">BiLSTM + Attention</td>
                    <td className="py-3 px-4 text-xs font-semibold text-sky-400">Recurrent DL</td>
                    <td className="py-3 px-4 font-bold text-white">48.9%</td>
                    <td className="py-3 px-4 text-slate-300">0.482</td>
                    <td className="py-3 px-4 text-xs text-slate-400">Bidirectional Temporal Context</td>
                  </tr>
                  <tr className="hover:bg-white/5">
                    <td className="py-3 px-4 font-bold text-slate-400">#13</td>
                    <td className="py-3 px-4 font-semibold text-white">Mamba State Space</td>
                    <td className="py-3 px-4 text-xs font-semibold text-purple-400">SSM Architecture</td>
                    <td className="py-3 px-4 font-bold text-white">47.1%</td>
                    <td className="py-3 px-4 text-slate-300">0.468</td>
                    <td className="py-3 px-4 text-xs text-slate-400">Selective State Space &bull; Linear Scaling</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}

