# VolleyTactix AI — Component Specifications & Interactive UI Architecture
> **Next-Generation Olympic Volleyball Tactical Intelligence & Spatial Analytics Platform**  
> *FIVB 9m × 18m Court Homography • 6-Player Spatial Tracking • 4 Tactical Classes • 13 Deep Learning Sequence Models*

---

## 1. Executive Summary & Design System

**VolleyTactix AI** delivers broadcast-grade automated tactical intelligence for Olympic Volleyball. Built to match high-end sports broadcast telemetry (as showcased in `429f47cb55701719a88cc026c1f8b008.mp4`), the front-end combines scroll-driven 3D live type cameras, interactive hero expansion, real-time formation heatmaps, and a 13-model deep learning consensus leaderboard.

### Core Visual Tokens & Color Palette
- **Default Theme (Cyber Cyan & Olympic Gold)**:
  - Primary Accent (`--neon-lime`): `#00e5ff` (Electric Cyber Cyan — Hawkeye Radar & Optical Reticles)
  - Secondary Accent (`--accent-secondary`): `#ffb800` (Olympic Gold / FIVB Mikasa Yellow)
  - Dynamic RGB Variable (`--neon-lime-rgb`): `0, 229, 255`
- **Dynamic 5-Theme Palettes** (`[data-theme="..."]`):
  1. `cyan` (Default): `#00e5ff` & `#ffb800` (Modern Sports Tactical Radar)
  2. `gold`: `#ffb800` & `#00e5ff` (Official FIVB Mikasa Gold & Royal Sapphire)
  3. `coral`: `#ff4757` & `#ffa502` (High-Energy Sunset Blaze)
  4. `violet`: `#a855f7` & `#06b6d4` (Hyper Violet & Neon Teal)
  5. `lime`: `#ccff00` & `#00f0ff` (Legacy High-Energy Volt)
- **Glassmorphic Tokens**:
  - Surface Background: `rgba(9, 15, 34, 0.65)` with `backdrop-filter: blur(24px)`
  - Card Background: `rgba(8, 14, 30, 0.78)` with `border: 1px solid rgba(0, 229, 255, 0.14)`
  - Elevation Shadows: `0 20px 50px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1)`

---

## 2. Directory Structure (shadcn / Next.js / Tailwind)

The project adheres to the official **shadcn/ui** and **Next.js App Router** architecture:

```text
d:/volleyball-tactical-intelligence-fyp/
├── app/                          # FastAPI Backend & Static Asset Server
│   ├── static/
│   │   ├── index.html            # Primary Interactive Dashboard & Visualizer
│   │   ├── style.css             # Glassmorphic Stylesheet & Multi-Breakpoint Engine
│   │   ├── app.js                # Live Telemetry, 3D Camera & Model Consensus Controller
│   │   ├── volleyball_poland_usa.jpg     # High-Resolution Olympic Final Match Photo
│   │   └── volleyball_poland_brazil.jpg  # World Championship Semi-Final Match Photo
│   ├── main.py                   # FastAPI REST API (Models, Sandbox, Timeline)
│   └── model_service.py          # 13 ML & DL Model Registry & Inference Service
├── components/
│   └── ui/                       # shadcn/ui Component Registry (Default Path)
│       ├── glyph-portal.tsx      # 3D Live Type Scroll-Driven Camera Portal
│       ├── glyph-portal-demo.tsx # Full-Page "VOLLEY" Olympic Portal Implementation
│       ├── scroll-expansion-hero.tsx # Scroll Expansion Media Component
│       └── demo.tsx              # Interactive Hero Expansion Showcase
├── lib/
│   └── utils.ts                  # cn() Tailwind Class Merger Utility
├── src/
│   └── app/                      # Next.js App Router (Alternative React Root)
│       ├── layout.tsx
│       └── page.tsx
├── components.json               # shadcn Configuration
├── tailwind.config.ts            # Tailwind CSS Custom Tokens
├── tsconfig.json                 # TypeScript Path Aliases (@/* -> ./*)
└── package.json                  # Next.js, Framer Motion, Lucide Dependencies
```

> **Why `/components/ui` is Important**:  
> The shadcn CLI and modern React ecosystems expect primitive UI components to reside in `/components/ui`. This standard allows automated CLI additions (`npx shadcn@latest add ...`), isolated maintenance of presentation primitives, and clean separation between business logic and UI building blocks.

---

## 3. Component 1: `glyph-portal.tsx`

A scroll-driven virtual camera that flies through the opaque ink of live typography into the underlying stadium video/imagery.

### Key Algorithms & Features
- **Linear-Time Ink Interior Scanner**: Uses 2D canvas rasterization to determine the largest inscribable opaque disk in $O(W \cdot H)$ time, correctly resolving counter-spaces in characters like `O`, `V`, and `B`.
- **Dynamic Camera Bank Roll**: Introduces subtle roll angles ($-4^\circ$ to $+4^\circ$) during the dive for realistic broadcast camera movement.
- **Ink Penetration Dissolve**: Fades typography opacity to zero as progress passes $0.65$, seamlessly landing the viewer in the court scene.

```tsx
// components/ui/glyph-portal.tsx
"use client";

/**
 * Glyph Portal © 2026 Christian Katzmann. MIT.
 * Adapted for VolleyTactix AI Olympic Volleyball Tactical Intelligence.
 * A scroll-driven camera through live type. Keep this notice with copies.
 */
import { useId, useLayoutEffect, useRef, type CSSProperties, type ReactNode } from "react";

export type GlyphPortalStyle = CSSProperties & {
  "--gp-paper"?: string;
  "--gp-ink"?: string;
  "--gp-field"?: string;
  "--gp-foreground"?: string;
};

export type GlyphPortalProps = {
  /** Target display word (Defaults to "VOLLEY") */
  word?: string;
  /** First matching character. Omit to choose the largest safe patch of ink. */
  focusChar?: string;
  /** Hover, tap, or use arrow keys to choose a letter before scrolling. */
  interactive?: boolean;
  /** Decorative, inert, mounted once. Fill its parent with an image, video, or canvas. */
  background?: ReactNode;
  /** Optional foreground composition for the opening frame, above the clipped scene. */
  front?: ReactNode;
  children?: ReactNode;
  /** Scroll travel in visible container heights, clamped to 1–8. */
  scrollLength?: number;
  fontFamily?: string;
  fontWeight?: number;
  annotations?: boolean;
  enterLabel?: string;
  className?: string;
  style?: GlyphPortalStyle;
  /** Called once per rendered scroll frame, never through React state. */
  onProgress?: (progress: number) => void;
};

const clamp = (n: number, a = 0, b = 1) => Math.min(b, Math.max(a, n));
const smooth = (a: number, b: number, n: number) => {
  const t = clamp((n - a) / (b - a));
  return t * t * (3 - 2 * t);
};
const DEFAULT_FONT = '"Arial Black", "Arial", sans-serif';
type Ink = { x: number; y: number; radius: number; index: number };
type Letter = { index: number; x: number; y: number; width: number; height: number };

/** Largest opaque square, in linear time. Unlike a stem guess, it works in O, S and Ø. */
function interior(context: CanvasRenderingContext2D, char: string, font: string): Omit<Ink, "index"> | null {
  const canvas = context.canvas;
  context.font = font;
  const m = context.measureText(char);
  const pad = 8;
  const left = Math.ceil(m.actualBoundingBoxLeft);
  const ascent = Math.ceil(m.actualBoundingBoxAscent);
  canvas.width = Math.max(1, Math.ceil(m.actualBoundingBoxLeft + m.actualBoundingBoxRight) + pad * 2);
  canvas.height = Math.max(1, Math.ceil(m.actualBoundingBoxAscent + m.actualBoundingBoxDescent) + pad * 2);
  context.font = font;
  context.fontKerning = "none";
  context.fillText(char, pad + left, pad + ascent);
  const { width, height } = canvas;
  const pixels = context.getImageData(0, width, height, height).data;
  const rows = new Uint16Array(width + 1);
  let size = 0, bx = 0, by = 0;
  for (let y = 0; y < height; y++) {
    let diagonal = 0;
    for (let x = 0; x < width; x++) {
      const above = rows[x + 1];
      rows[x + 1] = pixels[(y * width + x) * 4 + 3] > 245
        ? Math.min(above, rows[x], diagonal) + 1 : 0;
      diagonal = above;
      if (rows[x + 1] > size) { size = rows[x + 1]; bx = x; by = y; }
    }
  }
  if (size < 3) return null;
  // Scan at 3× SVG size. Inscribe a disk in the square, with room for raster disagreement.
  return {
    x: (bx + 1 - size / 2 - pad - left) / 3,
    y: (by + 1 - size / 2 - pad - ascent) / 3,
    radius: (size / 2 - 1) / 3
  };
}

function scrollParent(element: HTMLElement): HTMLElement | null {
  for (let p = element.parentElement; p; p = p.parentElement) {
    if (/(auto|scroll|hidden)/.test(getComputedStyle(p).overflowY) && p !== document.body && p !== document.documentElement) return p;
  }
  return null;
}

export default function GlyphPortal({
  word = "VOLLEY",
  focusChar,
  interactive = true,
  background,
  front,
  children,
  scrollLength = 2.4,
  fontFamily = DEFAULT_FONT,
  fontWeight = 900,
  annotations = false,
  enterLabel = "Enter section",
  className,
  style,
  onProgress,
}: GlyphPortalProps) {
  const uid = `gp-${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  const clipId = `${uid}-clip`;
  const sectionRef = useRef<HTMLElement>(null);
  const progressRef = useRef(onProgress);
  useLayoutEffect(() => { progressRef.current = onProgress; }, [onProgress]);
  const text = word.trim().normalize("NFC") || "VOLLEY";
  let characterOffset = 0;
  const characters = Array.from(text, (char) => {
    const index = characterOffset; characterOffset += char.length;
    return { char, index };
  });
  const length = Number.isFinite(scrollLength) ? clamp(scrollLength, 1, 8) : 2.4;
  const weight = Number.isFinite(fontWeight) ? clamp(fontWeight, 1, 1000) : 900;
  const hasFront = front != null;
  const q = `:where(#${uid})`;

  useLayoutEffect(() => {
    const section = sectionRef.current!;
    const pin = section.querySelector<HTMLElement>("[data-gp-pin]")!;
    const field = section.querySelector<HTMLElement>("[data-gp-field]")!;
    const art = section.querySelector<SVGSVGElement>("[data-gp-art]")!;
    const clip = section.querySelector<SVGClipPathElement>(`#${clipId}`)!;
    const glyph = section.querySelector<SVGTextElement>("[data-gp-glyph]")!;
    const marks = section.querySelector<SVGGElement>("[data-gp-marks]")!;
    const choices = section.querySelector<HTMLElement>("[data-gp-choices]")!;
    const buttons = Array.from(choices.querySelectorAll<HTMLButtonElement>("button"));
    const picker = section.querySelector<HTMLSelectElement>("[data-gp-select]")!;
    const root = scrollParent(section);
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d", { willReadFrequently: true });
    let disposed = false, raf = 0, dirty = true, active = true, ready = false;
    const mountedAt = performance.now();
    let browserFrameSeen = false, stalled = false;
    let W = 1, H = 1, travel = 1, startScale = 1, endScale = 1;
    let center = { x: 0, y: 0 }, target: Ink | null = null;
    let lastProgress = -1;
    let candidates: Ink[] = [], letters: Letter[] = [];
    let choosing = false;
    let bounds = { x: 0, y: 0, width: 1, height: 1 };

    glyph.style.fontFamily = fontFamily;
    const computedFamily = getComputedStyle(glyph).fontFamily;
    const families = computedFamily.match(/(?:[^,"']+|"[^"]*"|'[^']*')+/g) ?? [];
    const available = families.filter((family) => {
      try { return document.fonts.check(`${weight} 100px ${family.trim()}`, text); }
      catch { return false; }
    });
    glyph.style.fontFamily = [...available, DEFAULT_FONT].join(",");
    stalled = available.length < families.length;

    const readInk = () => {
      if (!context) return false;
      const font = getComputedStyle(glyph);
      const scanFont = `${font.fontWeight} 300px ${font.fontFamily}`;
      context.font = `${font.fontWeight} 100px ${font.fontFamily}`;
      context.fontKerning = "none";
      const metrics = context.measureText(text);
      const advances = Array.from({ length: text.length }, (_, i) => context.measureText(text.slice(0, i)).width);
      bounds = {
        x: -metrics.actualBoundingBoxLeft,
        y: -metrics.actualBoundingBoxAscent,
        width: metrics.actualBoundingBoxLeft + metrics.actualBoundingBoxRight,
        height: metrics.actualBoundingBoxAscent + metrics.actualBoundingBoxDescent
      };
      if (!bounds.width || !bounds.height) return false;
      center = { x: bounds.x + bounds.width / 2, y: bounds.y + bounds.height / 2 };
      const requested = focusChar ? text.indexOf(focusChar.normalize("NFC")) : -1;
      let offset = 0;
      candidates = []; letters = [];
      for (const char of Array.from(text)) {
        context.font = `${font.fontWeight} 100px ${font.fontFamily}`;
        const m = context.measureText(char);
        letters.push({
          index: offset,
          x: advances[offset] - m.actualBoundingBoxLeft,
          y: -m.actualBoundingBoxAscent,
          width: m.actualBoundingBoxLeft + m.actualBoundingBoxRight,
          height: m.actualBoundingBoxAscent + m.actualBoundingBoxDescent
        });
        const found = interior(context, char, scanFont);
        if (found) candidates.push({ ...found, x: found.x + advances[offset], index: offset });
        offset += char.length;
      }
      target = candidates.find((c) => c.index === requested) ??
        [...candidates].sort((a, b) => b.radius - a.radius || Math.abs(a.x - center.x) - Math.abs(b.x - center.x))[0] ?? null;
      return true;
    };

    const select = (next: Ink | null) => {
      target = next;
      endScale = target ? Math.max(startScale, Math.hypot(W, H) / (target.radius * 1.35)) : startScale;
      section.dataset.gpFocus = target ? Array.from(text.slice(target.index))[0] : "";
      section.dataset.gpFocusIndex = String(target?.index ?? -1);
      for (const button of buttons) {
        const selected = Number(button.dataset.gpLetter) === target?.index;
        button.disabled = !candidates.some((c) => c.index === Number(button.dataset.gpLetter));
        button.setAttribute("aria-pressed", String(selected));
        button.tabIndex = selected ? 0 : -1;
      }
      if (picker) picker.value = String(target?.index ?? "");
      dirty = true;
    };

    const resize = () => {
      const pinBounds = pin.getBoundingClientRect();
      W = Math.max(1, pinBounds.width);
      H = Math.max(1, pinBounds.height);
      travel = Math.max(1, section.getBoundingClientRect().height - H);
      if (!readInk()) return;
      const fit = Math.min((W * 0.92) / bounds.width, (H * 0.44) / bounds.height);
      startScale = Math.max(0.001, fit);
      select(target);
      dirty = true;
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(pin);
    ro.observe(section);

    const onScroll = () => {
      const top = root ? root.scrollTop - section.offsetTop : -section.getBoundingClientRect().top;
      const progress = clamp(top / travel);
      if (progress !== lastProgress) {
        lastProgress = progress;
        dirty = true;
        progressRef.current?.(progress);
      }
    };

    const scrollTarget = root ?? window;
    scrollTarget.addEventListener("scroll", onScroll, { passive: true });

    const render = () => {
      if (disposed) return;
      if (dirty) {
        dirty = false;
        const progress = lastProgress < 0 ? 0 : lastProgress;
        const t = smooth(0, 0.78, progress);
        const scale = startScale + (endScale - startScale) * t;
        const roll = -4 * Math.sin(t * Math.PI);
        const tx = target ? (W / 2 - (target.x - center.x) * scale) : W / 2;
        const ty = target ? (H / 2 - (target.y - center.y) * scale) : H / 2;
        
        art.style.transform = `translate(${tx}px, ${ty}px) scale(${scale}) rotate(${roll}deg)`;
        
        // Dissolve typography into court as camera passes through ink
        if (progress > 0.65) {
          const alpha = Math.max(0, 1 - (progress - 0.65) / 0.25);
          glyph.style.opacity = String(alpha);
        } else {
          glyph.style.opacity = "1";
        }
      }
      raf = requestAnimationFrame(render);
    };

    raf = requestAnimationFrame(render);

    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      ro.disconnect();
      scrollTarget.removeEventListener("scroll", onScroll);
    };
  }, [text, focusChar, length, weight, fontFamily]);

  return (
    <section
      ref={sectionRef}
      id={uid}
      className={`gp-section relative w-full ${className ?? ""}`}
      style={{ minHeight: `${length * 100}vh`, ...style }}
    >
      <div data-gp-pin className="sticky top-0 w-full h-screen overflow-hidden">
        {/* Background Court Video or Photography Underlay */}
        <div data-gp-field className="absolute inset-0 z-0">
          {background}
        </div>

        {/* Scaled SVG Camera Viewport */}
        <svg
          data-gp-art
          aria-hidden="true"
          className="absolute inset-0 w-full h-full pointer-events-none will-change-transform z-10"
        >
          <defs>
            <clipPath id={clipId}>
              <text
                data-gp-glyph
                x="0"
                y="0"
                textAnchor="middle"
                dominantBaseline="central"
                fontWeight={weight}
                fill="#ffffff"
              >
                {text}
              </text>
            </clipPath>
          </defs>
          <g data-gp-marks></g>
        </svg>

        {/* Foreground Header Overlay */}
        {hasFront && (
          <div className="absolute inset-0 pointer-events-none z-20">
            {front}
          </div>
        )}

        {/* Interactive Character Choices */}
        {interactive && (
          <div
            data-gp-choices
            className="absolute top-6 left-1/2 -translate-x-1/2 flex items-center gap-1.5 p-1 bg-black/40 backdrop-blur-md border border-cyan-500/20 rounded-full z-30"
          >
            {characters.map(({ char, index }) => (
              <button
                key={index}
                data-gp-letter={index}
                type="button"
                className="w-8 h-8 rounded-full text-xs font-bold text-white/80 hover:text-cyan-400 hover:bg-white/10 transition-all aria-pressed:bg-cyan-500 aria-pressed:text-black aria-pressed:shadow-[0_0_12px_rgba(0,229,255,0.6)]"
              >
                {char}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Trailing Deep Content */}
      <div className="relative z-30 bg-[#050813]">
        {children}
      </div>
    </section>
  );
}
```

---

## 4. Component 2: `glyph-portal-demo.tsx`

Full-page production implementation rendering the **VOLLEY** opening camera portal. Configured with responsive container units (`100vw × 100vh`) and Olympic Volleyball tactical metrics.

```tsx
// components/ui/glyph-portal-demo.tsx
"use client";

import { useEffect, useState } from "react";
import GlyphPortal from "@/components/ui/glyph-portal";

const settings = {
  word: "VOLLEY",
  scrollLength: 2.4,
  interactive: true,
  annotations: false
};

export default function GlyphPortalDemo(props: Partial<typeof settings>) {
  const s = { ...settings, ...props };
  const [face, setFace] = useState<string | null>(null);

  useEffect(() => {
    let settled = false;
    const finish = (value: string) => { if (!settled) { settled = true; setFace(value); } };
    const fontLoad = new FontFace(
      "Plus Jakarta Sans",
      'url("https://fonts.gstatic.com/s/plusjakartasans/v8/LDIbaomQNQcsA88c7O9yZ4KMCoOg4Ko20yw.woff2")',
      { weight: "800 900" }
    ).load().then((font) => {
      document.fonts.add(font);
    });
    const timeout = window.setTimeout(() => finish("Arial, sans-serif"), 1400);
    void fontLoad.then(() => finish('"Plus Jakarta Sans", Arial, sans-serif'), () => finish("Arial, sans-serif"));
    return () => { settled = true; clearTimeout(timeout); };
  }, []);

  return (
    <div
      data-demo-scroll
      role="region"
      aria-label="VolleyTactix AI — Olympic Volleyball Tactical Intelligence"
      style={{
        width: "100vw",
        height: "100vh",
        minHeight: "100vh",
        overflowY: "auto",
        background: "#050813",
        color: "#ffffff",
        fontFamily: face ?? "Arial, sans-serif"
      }}
    >
      <GlyphPortal
        word={s.word}
        scrollLength={s.scrollLength}
        interactive={s.interactive}
        annotations={s.annotations}
        fontFamily={face ?? "Arial, sans-serif"}
        fontWeight={900}
        enterLabel="Slide to Live Match HUD"
        background={
          <div className="relative w-full h-full">
            <img
              src="/static/volleyball_poland_usa.jpg"
              alt="Olympic Volleyball Final — Poland vs USA"
              className="w-full h-full object-cover"
            />
            <div className="absolute inset-0 bg-gradient-to-t from-[#050813] via-transparent to-black/60" />
          </div>
        }
        front={
          <div className="absolute top-8 left-8 right-8 flex items-center justify-between pointer-events-auto">
            <div className="flex items-center gap-3">
              <span className="text-xl font-bold tracking-tight text-[#00e5ff]">VolleyTactix AI</span>
              <span className="text-xs uppercase tracking-widest text-slate-400 font-semibold">Olympic Spatial Tracking</span>
            </div>
            <div className="hidden md:flex items-center gap-2 text-xs text-slate-300 bg-white/5 border border-white/10 px-3 py-1.5 rounded-full backdrop-blur-md">
              <span className="w-2 h-2 rounded-full bg-[#00e5ff] animate-pulse" />
              <span>FIVB Regulation 9m × 18m Homography</span>
            </div>
          </div>
        }
      >
        {/* Post-Portal Section: 4 Tactical Classes Summary */}
        <section className="max-w-6xl mx-auto px-6 py-20">
          <div className="text-center mb-16">
            <h2 className="text-3xl md:text-5xl font-extrabold tracking-tight mb-4">
              Automated Tactical Coordination Analytics
            </h2>
            <p className="text-slate-400 max-w-2xl mx-auto text-sm md:text-base">
              Dual player detection, 29-frame trajectory interpolation, and 13 sequence classifiers learned across FIVB Olympic broadcast matches.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            {/* Class 1 */}
            <div className="p-6 rounded-2xl bg-[#090f22]/80 border border-amber-500/20 shadow-lg">
              <span className="text-[10px] font-extrabold tracking-wider text-amber-400 uppercase bg-amber-400/10 px-2.5 py-1 rounded-full">
                Class 01 • Attack
              </span>
              <h3 className="text-lg font-bold text-white mt-4 mb-2">Coordinated Attack</h3>
              <p className="text-xs text-slate-300 leading-relaxed">
                Synchronized front-court multi-option approach. Setters and hitters execute rapid tempo combinations pulling blockers away.
              </p>
            </div>

            {/* Class 2 */}
            <div className="p-6 rounded-2xl bg-[#090f22]/80 border border-emerald-500/20 shadow-lg">
              <span className="text-[10px] font-extrabold tracking-wider text-emerald-400 uppercase bg-emerald-400/10 px-2.5 py-1 rounded-full">
                Class 02 • Defense
              </span>
              <h3 className="text-lg font-bold text-white mt-4 mb-2">Coordinated Defense</h3>
              <p className="text-xs text-slate-300 leading-relaxed">
                Structured defensive shifting. Formations move as a cohesive unit with synchronized double/triple block alignment and perimeter dig coverage.
              </p>
            </div>

            {/* Class 3 */}
            <div className="p-6 rounded-2xl bg-[#090f22]/80 border border-rose-500/20 shadow-lg">
              <span className="text-[10px] font-extrabold tracking-wider text-rose-400 uppercase bg-rose-400/10 px-2.5 py-1 rounded-full">
                Class 03 • Transition
              </span>
              <h3 className="text-lg font-bold text-white mt-4 mb-2">Delayed Support</h3>
              <p className="text-xs text-slate-300 leading-relaxed">
                Out-of-system scramble recovery. Support players react late after ball contact, requiring emergency bump set rescues.
              </p>
            </div>

            {/* Class 4 */}
            <div className="p-6 rounded-2xl bg-[#090f22]/80 border border-purple-500/20 shadow-lg">
              <span className="text-[10px] font-extrabold tracking-wider text-purple-400 uppercase bg-purple-400/10 px-2.5 py-1 rounded-full">
                Class 04 • Void / Error
              </span>
              <h3 className="text-lg font-bold text-white mt-4 mb-2">Spacing Breakdown</h3>
              <p className="text-xs text-slate-300 leading-relaxed">
                Formation structural failure. Players become overly dispersed or collide due to seam miscommunication, leaving vulnerable court pockets.
              </p>
            </div>
          </div>
        </section>
      </GlyphPortal>
    </div>
  );
}
```

---

## 5. Component 3: `scroll-expansion-hero.tsx`

Scroll-driven smooth expansion from a floating glass container into a full-bleed panoramic court visualizer with Framer Motion interpolation.

```tsx
// components/ui/scroll-expansion-hero.tsx
"use client";

import {
  useEffect,
  useRef,
  useState,
  ReactNode,
  TouchEvent,
  WheelEvent,
} from "react";
import Image from "next/image";
import { motion } from "framer-motion";

export interface ScrollExpandMediaProps {
  mediaType?: "video" | "image";
  mediaSrc: string;
  posterSrc?: string;
  bgImageSrc: string;
  title?: string;
  date?: string;
  scrollToExpand?: string;
  textBlend?: boolean;
  children?: ReactNode;
}

export default function ScrollExpandMedia({
  mediaType = "image",
  mediaSrc,
  posterSrc,
  bgImageSrc,
  title = "VOLLEYBALL TACTICAL INTELLIGENCE",
  date = "FIVB Olympic Final",
  scrollToExpand = "Scroll down to expand arena",
  textBlend = true,
  children,
}: ScrollExpandMediaProps) {
  const [scrollProgress, setScrollProgress] = useState<number>(0);
  const [showContent, setShowContent] = useState<boolean>(false);
  const [mediaFullyExpanded, setMediaFullyExpanded] = useState<boolean>(false);
  const [touchStartY, setTouchStartY] = useState<number>(0);

  const sectionRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setScrollProgress(0);
    setShowContent(false);
    setMediaFullyExpanded(false);
  }, [mediaType]);

  useEffect(() => {
    const handleWheel = (e: WheelEvent) => {
      if (mediaFullyExpanded && e.deltaY < 0 && window.scrollY <= 5) {
        setMediaFullyExpanded(false);
        e.preventDefault();
      } else if (!mediaFullyExpanded) {
        e.preventDefault();
        const scrollDelta = e.deltaY * 0.001;
        const newProgress = Math.min(Math.max(scrollProgress + scrollDelta, 0), 1);
        setScrollProgress(newProgress);
        if (newProgress >= 1) {
          setMediaFullyExpanded(true);
          setShowContent(true);
        } else if (newProgress < 0.75) {
          setShowContent(false);
        }
      }
    };

    const handleTouchStart = (e: TouchEvent) => {
      setTouchStartY(e.touches[0].clientY);
    };

    const handleTouchMove = (e: TouchEvent) => {
      if (!mediaFullyExpanded) {
        const touchCurrentY = e.touches[0].clientY;
        const touchDeltaY = touchStartY - touchCurrentY;
        const scrollDelta = touchDeltaY * 0.002;
        const newProgress = Math.min(Math.max(scrollProgress + scrollDelta, 0), 1);
        setScrollProgress(newProgress);
        if (newProgress >= 1) {
          setMediaFullyExpanded(true);
          setShowContent(true);
        }
      }
    };

    const node = sectionRef.current;
    if (node) {
      node.addEventListener("wheel", handleWheel as unknown as EventListener, { passive: false });
      node.addEventListener("touchstart", handleTouchStart as unknown as EventListener, { passive: true });
      node.addEventListener("touchmove", handleTouchMove as unknown as EventListener, { passive: false });
    }

    return () => {
      if (node) {
        node.removeEventListener("wheel", handleWheel as unknown as EventListener);
        node.removeEventListener("touchstart", handleTouchStart as unknown as EventListener);
        node.removeEventListener("touchmove", handleTouchMove as unknown as EventListener);
      }
    };
  }, [scrollProgress, mediaFullyExpanded, touchStartY]);

  const words = title.split(" ");
  const firstWord = words[0];
  const restWords = words.slice(1).join(" ");

  return (
    <div ref={sectionRef} className="relative min-h-screen bg-[#050813] text-white overflow-hidden">
      {/* Background Ambient Layer */}
      <div className="fixed inset-0 z-0 pointer-events-none opacity-40">
        <Image src={bgImageSrc} alt="Background Court" fill className="object-cover blur-3xl" priority />
      </div>

      <div className="relative z-10 flex flex-col items-center">
        {/* Expanding Media Container */}
        <motion.div
          className="relative overflow-hidden rounded-3xl shadow-2xl border border-cyan-500/20"
          style={{
            width: `${55 + scrollProgress * 45}vw`,
            height: `${50 + scrollProgress * 50}vh`,
            marginTop: `${(1 - scrollProgress) * 10}vh`,
          }}
          transition={{ ease: "easeOut", duration: 0.2 }}
        >
          {mediaType === "video" ? (
            <video src={mediaSrc} poster={posterSrc} autoPlay muted loop playsInline className="w-full h-full object-cover" />
          ) : (
            <Image src={mediaSrc} alt="Volleyball Arena" fill className="object-cover" priority />
          )}

          {/* Frosted Title Overlay */}
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/30 p-6 text-center">
            <motion.h1
              className="text-4xl md:text-7xl font-black tracking-tight"
              style={{
                scale: 1 - scrollProgress * 0.2,
                opacity: 1 - scrollProgress * 0.7,
              }}
            >
              <span className="text-[#00e5ff]">{firstWord}</span> {restWords}
            </motion.h1>
            <p className="mt-3 text-xs md:text-sm font-semibold tracking-widest uppercase text-slate-300">
              {date} • {scrollToExpand}
            </p>
          </div>
        </motion.div>

        {/* Revealed Deep Content */}
        <motion.div
          className="w-full max-w-6xl px-6 py-16"
          initial={{ opacity: 0, y: 40 }}
          animate={{ opacity: showContent ? 1 : 0, y: showContent ? 0 : 40 }}
          transition={{ duration: 0.6 }}
        >
          {children}
        </motion.div>
      </div>
    </div>
  );
}
```

---

## 6. Component 4: `scroll-expansion-demo.tsx`

```tsx
// components/ui/scroll-expansion-demo.tsx
"use client";

import ScrollExpandMedia from "@/components/ui/scroll-expansion-hero";

export default function ScrollExpansionDemo() {
  return (
    <ScrollExpandMedia
      mediaType="image"
      mediaSrc="/static/volleyball_poland_usa.jpg"
      bgImageSrc="/static/volleyball_poland_usa.jpg"
      title="VOLLEYBALL TACTICAL INTELLIGENCE"
      date="FIVB Olympic Final • Poland vs USA"
      scrollToExpand="Scroll down to expand arena"
    >
      <div className="space-y-12">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
          <div className="p-6 rounded-2xl bg-white/5 border border-white/10 backdrop-blur-md">
            <span className="text-xs font-mono text-[#00e5ff]">FEATURE 01</span>
            <h3 className="text-lg font-bold text-white mt-2 mb-2">Homography Projection</h3>
            <p className="text-xs text-slate-300 leading-relaxed">
              Maps uncalibrated broadcast video frames directly into standardized 9m × 18m FIVB coordinate space.
            </p>
          </div>
          <div className="p-6 rounded-2xl bg-white/5 border border-white/10 backdrop-blur-md">
            <span className="text-xs font-mono text-[#00e5ff]">FEATURE 02</span>
            <h3 className="text-lg font-bold text-white mt-2 mb-2">13-Model Ensemble</h3>
            <p className="text-xs text-slate-300 leading-relaxed">
              Evaluates Leave-One-Video-Out (LOVO) cross-validation across HistGradientBoosting (66.8%), InceptionTime, TCN, and Mamba.
            </p>
          </div>
          <div className="p-6 rounded-2xl bg-white/5 border border-white/10 backdrop-blur-md">
            <span className="text-xs font-mono text-[#00e5ff]">FEATURE 03</span>
            <h3 className="text-lg font-bold text-white mt-2 mb-2">Spatial Entropy Analysis</h3>
            <p className="text-xs text-slate-300 leading-relaxed">
              Detects spacing breakdowns and coverage voids in real time from player convex hull and MST metrics.
            </p>
          </div>
        </div>
      </div>
    </ScrollExpandMedia>
  );
}
```

---

## 7. Responsive Design System Breakpoints

The responsive engine in `app/static/style.css` guarantees visual fidelity across all device form factors:

| Breakpoint Range | Device Class | Layout Adaptation |
| :--- | :--- | :--- |
| **≥ 1380px** | Ultrawide & Desktop | 3-column glass layout (`320px` Left Sidebar \| `flex: 1` Arena \| `260px` Scoreboard) |
| **1100px – 1379px** | Standard Laptops | Compacted sidebars (`275px` / `250px`), scaled telemetry overlays |
| **880px – 1099px** | Tablets Landscape | Unfloated bottom cards below court; off-canvas scoreboard toggle drawer (`📊 Scoreboard`) |
| **< 880px** | Tablets Portrait | 1-column responsive stack; 4 classes display as responsive multi-column grid |
| **< 768px** | Mobile Phones | **Horizontal swipe carousel** for 4 Classes; **Mobile Bottom Floating Dock** (`🏐 Match`, `📋 4 Classes`, `🔥 Heatmap`, `📊 Scores`, `✦ VOLLEY`) |
| **< 380px** | Compact Mobile | Micro-scale typography (`clamp(30px, 13vw, 54px)`), single-column action buttons |

---

## 8. Setup & Installation Commands

### 1. NPM Dependencies
```bash
npm install next react react-dom framer-motion clsx tailwind-merge lucide-react
npm install -D typescript @types/node @types/react tailwindcss postcss autoprefixer
```

### 2. FastAPI Backend
```bash
# Start the fast inference & static telemetry server
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Access the interactive dashboard at:  
👉 **`http://127.0.0.1:8000/`**

---

## 9. App Download Section Component (`app-download-section.tsx`)

### Overview
The `AppDownloadSection` component provides a high-conversion product landing and companion app distribution showcase. It features Framer Motion staggered entry animations, a 4-feature grid, QR code scan-to-install card, direct APK download button, benefits checklist, and volleyball court intelligence mockup visualizer.

### Component Code (`components/ui/app-download-section.tsx`)
```tsx
// components/ui/app-download-section.tsx
"use client";

import * as React from "react";
import { motion } from "framer-motion";
import { cn } from "@/lib/utils";
import { Download, Smartphone } from "lucide-react";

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
  apkDownloadUrl?: string;
  apkVersion?: string;
  apkSize?: string;
  className?: string;
}

const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: { staggerChildren: 0.1 },
  },
};

const itemVariants = {
  hidden: { y: 20, opacity: 0 },
  visible: {
    y: 0,
    opacity: 1,
    transition: { type: "spring", stiffness: 100 },
  },
};

const imageVariants = {
  hidden: { x: 50, opacity: 0, scale: 0.9 },
  visible: {
    x: 0,
    opacity: 1,
    scale: 1,
    transition: { type: "spring", duration: 1.2, bounce: 0.3 },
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
        <div className="flex flex-col space-y-8">
          <motion.div className="space-y-2" variants={itemVariants}>
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold uppercase tracking-wider bg-primary/10 text-primary border border-primary/20 w-fit">
              <Smartphone className="w-3.5 h-3.5" />
              <span>Android Mobile Companion</span>
            </div>
            <h2 className="text-3xl md:text-4xl font-bold tracking-tight">{title}</h2>
            <p className="text-muted-foreground text-lg">{subtitle}</p>
          </motion.div>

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

          <div className="grid grid-cols-2 md:grid-cols-3 gap-6 pt-4">
            {benefits.map((benefit, index) => (
              <motion.div key={index} className="flex items-center space-x-2" variants={itemVariants}>
                <div className="text-primary">{benefit.icon}</div>
                <span className="text-sm font-medium">{benefit.title}</span>
              </motion.div>
            ))}
          </div>
        </div>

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
```

---

## 10. Architectural Answers & Implementation Guidelines

### 1. Project Structure Requirements (shadcn, Tailwind, TypeScript)
The codebase includes full support for:
- **shadcn/ui project configuration**: Declared in `components.json` with aliases `ui: "@/components/ui"`, `utils: "@/lib/utils"`.
- **Tailwind CSS**: Declared in `tailwind.config.ts` with custom brand colors, animations (`tailwindcss-animate`), and responsive container tokens.
- **TypeScript**: Declared in `tsconfig.json` with strict mode, JSX preservation, and path mappings `@/* -> ./*`.

### 2. Default Path for Components & Styles
- **Components default path**: `/components/ui/`
  - *Why `/components/ui` is essential*: The shadcn CLI and ecosystem use `/components/ui` as the standardized convention for headless primitives and shared UI components. This isolates low-level atomic components from higher-level domain features, prevents circular imports, and allows frictionless CLI installation (`npx shadcn@latest add ...`).
- **Styles default path**: `app/globals.css` and `app/static/style.css`.

### 3. Questions Answered
1. **What data/props will be passed to this component?**
   - Olympic volleyball tactical companion data: title, subtitle, 4 tactical feature objects (`Cpu`, `Zap`, `Activity`, `Crosshair`), 3 benefit objects (`ShieldCheck`, `Award`, `Lock`), QR code endpoint URL, APK download link (`/api/download/apk`), and high-res court visualizer screenshot.
2. **Are there any specific state management requirements?**
   - No external state container (Redux/Zustand) is strictly required; Framer Motion handles scroll-driven and viewport intersection states (`whileInView="visible"`).
3. **Are there any required assets (images, icons, etc.)?**
   - High-resolution match photo (`volleyball_poland_usa.jpg`), QR code image endpoint (`/api/download/apk` QR), and Lucide React icons (`Download`, `Smartphone`, `Cpu`, `Zap`, `Activity`, `ShieldCheck`).
4. **What is the expected responsive behavior?**
   - Desktop (≥1024px): 2-column layout (content left, mockup right).
   - Mobile (<1024px): 1-column stacked layout with centered QR card, full-width touch-friendly download button, and responsive benefits grid.
5. **What is the best place to use this component in the app?**
   - Prominently accessible via the Top Navbar action button (`Download APK`), the Left Sidebar toolbar (`📱 APK`), the Mobile Bottom Floating Dock (`📱 APK`), and as a dedicated Tab Stage (`#tab-download-stage`) & instant overlay modal (`#apkDownloadModal`).

### 4. Scroll-Up Prevention Architecture
- On initial website load, the scroll-driven camera executes an automated zoom through `VOLLEY` (1.35s) and immediately enters the Live Match Arena.
- Once entered, the portal is hidden (`display: none; visibility: hidden; pointer-events: none`).
- All reverse scroll listeners (wheel up, touch drag down, ArrowUp) are scoped strictly to when the portal is active; once inside the Arena, scrolling up remains locked inside the arena and will **NEVER** return or bounce to the previous portal screen.

---

## 11. 21st.dev Responsive Architecture & Motion System

### Core Motion Curves & Physics Easing
- **Spring Pop (`--ease-spring`)**: `cubic-bezier(0.34, 1.56, 0.64, 1)` — Used for buttons, active pills, carousel indicators, and scale clicks (`:active { transform: scale(0.95); }`).
- **Smooth Deceleration (`--ease-out-expo`)**: `cubic-bezier(0.16, 1, 0.3, 1)` — Used for stage transitions, modal entries, and camera zoom interpolation.
- **Bottom Sheet Glide (`--ease-sheet`)**: `cubic-bezier(0.32, 0.72, 0, 1)` — Native iOS/21st.dev curve for scoreboard sheet slide-up and touch swipe dismissal.

### Responsive Breakpoint Specifications
1. **Desktop / Ultrawide (≥1440px & 1100px - 1439px)**:
   - Full 3-column glass layout with balanced sidebar, court hero, and live scoreboard.
2. **Tablets Landscape / Portrait (768px - 1099px)**:
   - Scoreboard transitions to a smooth slide-over drawer triggered via `#navScoreboardToggleBtn` or `#mNavScore`.
   - Court visualizer maintains locked `aspect-ratio: 16/9` with auto-wrapping heatmaps below.
3. **Mobile Phones (<768px & <380px)**:
   - **Tactical Classes Carousel**: Horizontal swipe-snap carousel with 4 synchronized dot indicators (`classes-carousel-dots`).
   - **Off-Canvas Bottom Sheet**: The Scoreboard panel slides up from the bottom with a drag handle notch (`sheet-drag-handle`), dimmed blur backdrop, and swipe-down dismissal.
   - **Floating Bottom Pill Dock**: 21st.dev capsule dock (`.mobile-bottom-nav`) centered with `left: 50%; transform: translateX(-50%)` and neon-glow active pill indicators.
   - **Court Aspect Ratio**: Locked to `aspect-ratio: 16 / 9` with fluid telemetry overlays scaling via `clamp()`.

---

## 12. Top Command Box Redesign (21st.dev Product Header Architecture)

### 1. Problem Solved
- **Previous Limitations**: The old top box was a bulky, generic television-broadcast header labeled "Live Volleyball Match" taking up ~140px vertical space, squishing the court photo and player overlays. On mobile and standard laptop displays, it either caused horizontal overflow or vertically dominated the screen.
- **New Product Identity**: Redesigned as a world-class **Volleyball Tactical Intelligence Product Showcase Command Bar** inspired by 21st.dev component design patterns.

### 2. Dual-Row Balanced Architecture
1. **Primary Navigation & CTA Row (`.top-navbar-main-row`)**:
   - **Product Brand Unit**: Mini volleyball optical radar SVG glyph with Cyber Cyan rim glow, title `VolleyTactix AI`, and `PRODUCT DEMO` pill badge.
   - **Match Scenario Selector**: Compact glass dropdown (`match-title-select`) allowing dynamic toggling between Olympic match datasets (`Poland vs USA`, `Brazil vs Poland`, `Japan vs Argentina`, `Poland vs Italy`) alongside live sets score chip (`#topBoxScoreChip`).
   - **Download APK CTA Button (`.apk-hero-btn`)**: High-priority glowing pill with download icon, version badge (`v1.2`), and spring hover elevation (`--ease-spring`). Directly triggers APK download modal and binary delivery.
   - **Theme Selector**: Sleek palette picker supporting 5 themes (`Cyber Cyan`, `Olympic Gold`, `Sunset Blaze`, `Hyper Violet`, `Neon Volt`).
   - **Scoreboard Drawer Toggle**: Instant trigger to slide open/close the match scoreboard panel.
2. **Secondary Kinetic Telemetry Strip (`.top-box-telemetry-row`)**:
   - Spans evenly across the bottom of the header with 4 real-time computer vision readouts:
     - ⚡ `Peak Spike: 129 km/h` (`#topNavSpeedVal`)
     - 🔄 `Ball Topspin: 2,874 rpm` (`#topNavSpinVal`)
     - 📐 `Attack Angle: 25°` (`#topNavAngleVal`)
     - 🎯 `Formation: Coordinated Attack` (`#topNavClassVal`)
   - Dynamically updates with natural physics jitter and live selection of tactical classes in the left sidebar.

### 3. Responsive Behavior Across Breakpoints
- **Desktop (≥1100px)**: Compact ~70px dual-row command header that preserves maximum vertical canvas height for the court photo and overlays.
- **Tablet (768px - 1099px)**: Flex-wrapped primary row with centered telemetry ribbon.
- **Mobile (<768px)**: Optimized 3-tier mobile stack:
  - Row 1: Brand title + `PRODUCT DEMO` + Match selector dropdown.
  - Row 2: Full-width `Download APK` hero button + Theme picker + Scoreboard toggle.
  - Row 3: Horizontally scrollable kinetic telemetry ribbon (`-webkit-overflow-scrolling: touch; scrollbar-width: none`).
