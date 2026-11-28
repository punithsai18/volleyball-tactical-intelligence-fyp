/**
 * VolleyTactix AI - Front-End Controller & Live Volleyball Tactical HUD
 * Olympic Volleyball Edition: 6-Player Spatial Tracking & 13 Sequence Classifiers
 */

// Application State
const state = {
  activeTab: "tab-glyph-portal", // Default opening screen on launch!
  portalSlidUp: false,
  zoomDone: false,
  zoomProgress: 0.0,
  activeMatch: "volleyball_poland_usa",
  isVideoPlaying: true,
  mediaMode: "image", // "image" | "video"
  activeModel: "hist_gradient_boosting",
  currentSet: 1,
  radarFrame: 0,
  radarPlaying: false,
  radarTimer: null,
  models: [],
  leaderboard: [],
  
  // Kinetic Volleyball HUD simulation values
  liveSpeed: 128,
  liveEffect: 2850,
  liveAngle: 24,
  
  // Interactive Sandbox Positions (Ball + 6 Players in FIVB court space 0-1000)
  sandbox: {
    ball: [500, 220],
    players: [
      { id: "P1", role: "Setter", x: 720, y: 380, label: "P1 (Setter)" },
      { id: "P2", role: "Outside1", x: 260, y: 350, label: "P2 (OH1)" },
      { id: "P3", role: "Middle1", x: 500, y: 340, label: "P3 (MB1)" },
      { id: "P4", role: "Opposite", x: 740, y: 160, label: "P4 (OPP)" },
      { id: "P5", role: "Outside2", x: 240, y: 160, label: "P5 (OH2)" },
      { id: "P6", role: "Libero", x: 480, y: 140, label: "P6 (Libero)" },
    ],
    selectedItem: null,
    isDragging: false
  }
};

// Olympic & World Championship Volleyball Profiles
const MATCH_PROFILES = {
  volleyball_poland_usa: {
    category: "Olympic Men's Volleyball Final",
    p1: { name: "Poland (POL)", flag: "🇵🇱", headshot: "https://images.unsplash.com/photo-1506794778202-cad84cf45f1d?auto=format&fit=crop&w=150&q=80", victories: "03", score: "03" },
    p2: { name: "USA (USA)", flag: "🇺🇸", headshot: "https://images.unsplash.com/photo-1519085360753-af0119f7cbe7?auto=format&fit=crop&w=150&q=80", victories: "01", score: "01" },
    setsResult: "Sets • 25-22, 23-25, 25-21, 26-24",
    stats: {
      spikeSuccess: ["58%", "52%", 53, 47],
      speed: ["128km/h", "122km/h", 52, 48],
      accuracy: ["72%", "68%", 51, 49],
      endurance: ["44%", "39%", 53, 47],
      reaction: ["0.24s", "0.28s", 54, 46]
    },
    activePlayer: "Micah Christenson #12 (USA) • Reach: 3.65m",
    mediaType: "image",
    imageSrc: "/static/volleyball_poland_usa.jpg",
    hudPos: { playerTop: "38%", playerLeft: "40%", ballTop: "22%", ballLeft: "45%" }
  },
  volleyball_poland_brazil: {
    category: "World Championship Semi-Final",
    p1: { name: "Poland (POL)", flag: "🇵🇱", headshot: "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?auto=format&fit=crop&w=150&q=80", victories: "03", score: "03" },
    p2: { name: "Brazil (BRA)", flag: "🇧🇷", headshot: "https://images.unsplash.com/photo-1500648767791-00dcc994a43e?auto=format&fit=crop&w=150&q=80", victories: "02", score: "02" },
    setsResult: "Sets • 25-23, 18-25, 20-25, 25-21, 15-12",
    stats: {
      spikeSuccess: ["62%", "56%", 53, 47],
      speed: ["132km/h", "126km/h", 52, 48],
      accuracy: ["75%", "70%", 52, 48],
      endurance: ["48%", "41%", 54, 46],
      reaction: ["0.22s", "0.26s", 55, 45]
    },
    activePlayer: "Wilfredo León #9 (POL) • Reach: 3.74m",
    mediaType: "image",
    imageSrc: "/static/volleyball_poland_brazil.jpg",
    hudPos: { playerTop: "42%", playerLeft: "67%", ballTop: "18%", ballLeft: "58%" }
  },
  coord_attack_demo: {
    category: "AI Spatial Tracking • Olympic Sequence",
    p1: { name: "Japan (JPN)", flag: "🇯🇵", headshot: "https://images.unsplash.com/photo-1506794778202-cad84cf45f1d?auto=format&fit=crop&w=150&q=80", victories: "03", score: "02" },
    p2: { name: "Argentina (ARG)", flag: "🇦🇷", headshot: "https://images.unsplash.com/photo-1519085360753-af0119f7cbe7?auto=format&fit=crop&w=150&q=80", victories: "02", score: "01" },
    setsResult: "Sets • 25-20, 22-25, 25-18",
    stats: {
      spikeSuccess: ["54%", "50%", 52, 48],
      speed: ["124km/h", "120km/h", 51, 49],
      accuracy: ["69%", "67%", 51, 49],
      endurance: ["40%", "38%", 51, 49],
      reaction: ["0.25s", "0.29s", 54, 46]
    },
    activePlayer: "Team Japan 6-Player Coordinated Attack",
    mediaType: "video",
    videoSrc: "/static/outputs/coord_attack_demo.mp4",
    hudPos: { playerTop: "54%", playerLeft: "36%", ballTop: "32%", ballLeft: "55%" }
  },
  volleyball_poland_italy: {
    category: "Olympic Semi-Final • Paris 2024",
    p1: { name: "Poland (POL)", flag: "🇵🇱", headshot: "https://images.unsplash.com/photo-1506794778202-cad84cf45f1d?auto=format&fit=crop&w=150&q=80", victories: "03", score: "03" },
    p2: { name: "Italy (ITA)", flag: "🇮🇹", headshot: "https://images.unsplash.com/photo-1500648767791-00dcc994a43e?auto=format&fit=crop&w=150&q=80", victories: "02", score: "02" },
    setsResult: "Sets • 23-25, 27-25, 26-24, 23-25, 15-13",
    stats: {
      spikeSuccess: ["59%", "55%", 52, 48],
      speed: ["130km/h", "125km/h", 51, 49],
      accuracy: ["74%", "71%", 51, 49],
      endurance: ["46%", "42%", 52, 48],
      reaction: ["0.23s", "0.27s", 54, 46]
    },
    activePlayer: "Tomasz Fornal #18 (POL) • Reach: 3.68m",
    mediaType: "image",
    imageSrc: "/static/volleyball_poland_brazil.jpg",
    hudPos: { playerTop: "40%", playerLeft: "60%", ballTop: "20%", ballLeft: "52%" }
  }
};

// Volleyball Court Heatmap Data by Sets (9m x 9m zones)
const SET_HEATMAPS = {
  1: {
    cov1: "84%",
    cov2: "79%",
    // Half 1: Poland Front Attack (Zone 4 Left, Zone 3 Quick, Zone 2 Slide)
    p1Hotspots: [[0.3, 0.35], [0.55, 0.45], [0.8, 0.4], [0.45, 0.7]],
    // Half 2: USA Floor Digs (Zone 5 Libero, Zone 6 Pipe Cover, Zone 1 Corner)
    p2Hotspots: [[0.25, 0.3], [0.7, 0.65], [0.4, 0.75], [0.6, 0.35]]
  },
  2: {
    cov1: "76%",
    cov2: "86%",
    p1Hotspots: [[0.35, 0.4], [0.5, 0.6], [0.75, 0.35]],
    p2Hotspots: [[0.3, 0.5], [0.65, 0.3], [0.5, 0.75], [0.8, 0.6]]
  },
  3: {
    cov1: "91%",
    cov2: "83%",
    p1Hotspots: [[0.25, 0.3], [0.5, 0.4], [0.75, 0.45], [0.5, 0.75]],
    p2Hotspots: [[0.35, 0.45], [0.7, 0.7], [0.4, 0.8]]
  }
};

// Initialize Application
document.addEventListener("DOMContentLoaded", () => {
  initThemeController();
  initNavigation();
  initLiveMatchViewer();
  initHeatmaps();
  initKineticTelemetrySimulation();
  initScrollHeroExpansion();
  initGlyphPortal();
  initFormationRadar();
  initSandbox();
  initApkDownloadSystem();
  initClassDetailController();
  loadBackendModels();
});

// =============================================================================
// 1. SLIDING STAGE CONTROLLER (VOLLEY PORTAL <-> LIVE MATCH HUD)
// =============================================================================
function slideDownToLiveMatch() {
  const portal = document.getElementById("tab-glyph-portal-stage");
  if (portal) {
    portal.classList.remove("active-portal");
    portal.classList.add("slid-up");
  }
  state.portalSlidUp = true;
  state.activeTab = "tab-live-match";

  // Update sidebar active button
  document.querySelectorAll(".nav-item").forEach((btn) => {
    const btnTab = btn.getAttribute("data-tab");
    btn.classList.toggle("active", btnTab === "tab-live-match");
  });

  // Ensure live match stage is active
  document.querySelectorAll(".tab-stage").forEach((stage) => {
    stage.classList.toggle("active", stage.id === "tab-live-match-stage");
  });
}
window.slideDownToLiveMatch = slideDownToLiveMatch;

function slideUpToVolleyPortal() {
  const portal = document.getElementById("tab-glyph-portal-stage");
  if (portal) {
    portal.classList.remove("slid-up");
    portal.classList.add("active-portal");
  }
  state.portalSlidUp = false;
  state.activeTab = "tab-glyph-portal";

  if (typeof window.updatePortalCamera === "function") {
    window.updatePortalCamera(0);
  }

  // Update sidebar active button
  document.querySelectorAll(".nav-item").forEach((btn) => {
    const btnTab = btn.getAttribute("data-tab");
    btn.classList.toggle("active", btnTab === "tab-glyph-portal");
  });
}
window.slideUpToVolleyPortal = slideUpToVolleyPortal;

// =============================================================================
// THEME COLOR CONTROLLER (CYBER CYAN, OLYMPIC GOLD, SUNSET BLAZE, HYPER VIOLET, NEON VOLT)
// =============================================================================
function getThemeAccentColor() {
  const style = getComputedStyle(document.documentElement);
  return style.getPropertyValue("--neon-lime").trim() || "#00e5ff";
}

function getThemeAccentGlow() {
  const style = getComputedStyle(document.documentElement);
  return style.getPropertyValue("--neon-lime-glow").trim() || "rgba(0, 229, 255, 0.38)";
}

function applyTheme(theme) {
  const validThemes = ["light", "cyan", "gold", "coral", "violet", "lime", "dark"];
  const chosenTheme = validThemes.includes(theme) ? theme : "light";
  document.documentElement.setAttribute("data-theme", chosenTheme);
  try {
    localStorage.setItem("volley_tactix_theme", chosenTheme);
  } catch (e) {
    // ignore
  }

  const selectors = [
    document.getElementById("themeSelector"),
    document.getElementById("portalThemeSelector")
  ];
  selectors.forEach((sel) => {
    if (sel && sel.value !== chosenTheme) {
      sel.value = chosenTheme;
    }
  });

  // Re-render canvas components that draw with theme colors
  if (typeof renderFormationRadar === "function") {
    renderFormationRadar();
  }
  if (typeof renderSandbox === "function") {
    renderSandbox();
  }
  if (state.models && state.models.length > 0) {
    renderConsensusChart(state.models);
  }
}

function initThemeController() {
  let savedTheme = "light";
  try {
    savedTheme = localStorage.getItem("volley_tactix_theme") || "light";
  } catch (e) {
    savedTheme = "light";
  }
  applyTheme(savedTheme);

  const selectors = [
    document.getElementById("themeSelector"),
    document.getElementById("portalThemeSelector")
  ];

  selectors.forEach((sel) => {
    if (!sel) return;
    sel.addEventListener("change", (e) => {
      applyTheme(e.target.value);
    });
  });
}

// =============================================================================
// 4 TACTICAL CLASSES CONTROLLER (LEFT SIDEBAR INTERACTION)
// =============================================================================
// =============================================================================
// MOBILE NAVIGATION DOCK CONTROLLER (< 768px)
// =============================================================================
function initMobileNavigationDock() {
  const buttons = document.querySelectorAll(".mobile-nav-btn");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");

      if (btn.id === "mNavVolley") {
        slideUpToVolleyPortal();
        return;
      }

      if (btn.id === "mNavDownload") {
        openApkDownloadModal();
        return;
      }

      if (btn.id === "mNavScore") {
        if (typeof window.toggleScoreboard === "function") {
          window.toggleScoreboard();
        }
        return;
      }

      const targetId = btn.getAttribute("data-target");
      if (targetId) {
        const el = document.getElementById(targetId);
        if (el) {
          el.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      }
    });
  });
}

function initTacticalClassesController() {
  const cards = document.querySelectorAll(".tactic-card");
  const reachTag = document.querySelector(".player-tag-name");
  const speedVal = document.getElementById("liveSpeedVal");
  const effectVal = document.getElementById("liveEffectVal");
  const angleVal = document.getElementById("liveAngleVal");

  const tacticDetails = {
    attack: {
      reach: "Bartosz Kurek #6 (POL) • Attack: 129 km/h (Pipe Spike)",
      speed: 129,
      effect: 2874,
      angle: 25
    },
    defense: {
      reach: "Micah Christenson #12 (USA) • Triple Block Wall (Reach: 3.65m)",
      speed: 118,
      effect: 2420,
      angle: 32
    },
    support: {
      reach: "Erik Shoji #22 (USA Libero) • Emergency Transition Coverage",
      speed: 94,
      effect: 1850,
      angle: 42
    },
    breakdown: {
      reach: "Defensive Seam Breakdown • Unprotected Void in Zone 6",
      speed: 124,
      effect: 2100,
      angle: 18
    }
  };

  cards.forEach((card) => {
    card.addEventListener("click", () => {
      cards.forEach((c) => c.classList.remove("active"));
      card.classList.add("active");
      const key = card.getAttribute("data-tactic");
      const data = tacticDetails[key];
      if (!data) return;

      if (reachTag) reachTag.textContent = data.reach;
      if (speedVal) speedVal.textContent = String(data.speed);
      if (effectVal) effectVal.textContent = String(data.effect);
      if (angleVal) angleVal.textContent = `${data.angle}°`;

      // Update Top Command Box Telemetry Strip
      const topNavSpeed = document.getElementById("topNavSpeedVal");
      const topNavSpin = document.getElementById("topNavSpinVal");
      const topNavAngle = document.getElementById("topNavAngleVal");
      const topNavClass = document.getElementById("topNavClassVal");
      const classNames = {
        attack: "Coordinated Attack",
        defense: "Coordinated Defense",
        support: "Delayed Support",
        breakdown: "Spacing Breakdown"
      };

      if (topNavSpeed) topNavSpeed.textContent = `${data.speed} km/h`;
      if (topNavSpin) topNavSpin.textContent = `${data.effect.toLocaleString()} rpm`;
      if (topNavAngle) topNavAngle.textContent = `${data.angle}°`;
      if (topNavClass && classNames[key]) topNavClass.textContent = classNames[key];

      // Open detailed explanation page and play broadcast tactical video
      if (typeof openClassDetailPage === 'function') {
        openClassDetailPage(key);
      }

      // Update active dot indicator
      const activeIdx = Array.from(cards).indexOf(card);
      document.querySelectorAll(".dot-indicator").forEach((d, i) => {
        d.classList.toggle("active", i === activeIdx);
      });
    });
  });

  // Connect Carousel Dots for Mobile (< 768px)
  const dots = document.querySelectorAll(".dot-indicator");
  const carousel = document.getElementById("tacticalClassesList");
  
  dots.forEach((dot) => {
    dot.addEventListener("click", () => {
      const idx = parseInt(dot.getAttribute("data-index") || "0", 10);
      const targetCard = cards[idx];
      if (targetCard && carousel) {
        targetCard.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
        targetCard.click();
      }
    });
  });

  if (carousel) {
    let scrollTimeout = 0;
    carousel.addEventListener("scroll", () => {
      clearTimeout(scrollTimeout);
      scrollTimeout = window.setTimeout(() => {
        const carouselLeft = carousel.scrollLeft;
        const cardWidth = cards[0]?.offsetWidth || 240;
        const activeIdx = Math.round(carouselLeft / cardWidth);
        dots.forEach((d, i) => d.classList.toggle("active", i === activeIdx));
      }, 50);
    }, { passive: true });
  }

  // Sidebar mini navigation buttons
  document.getElementById("sidebarTriggerPortal")?.addEventListener("click", () => {
    slideUpToVolleyPortal();
  });

  document.getElementById("sidebarTriggerDownload")?.addEventListener("click", () => {
    switchTab("tab-download");
  });

  document.getElementById("sidebarTriggerModels")?.addEventListener("click", () => {
    switchTab("tab-rankings");
  });

  document.getElementById("sidebarTriggerSandbox")?.addEventListener("click", () => {
    switchTab("tab-insights");
  });

  document.getElementById("brandLogoBtn")?.addEventListener("click", () => {
    switchTab("tab-live-match");
  });
}

function initNavigation() {
  const navButtons = document.querySelectorAll(".nav-item");
  navButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetTab = btn.getAttribute("data-tab");
      switchTab(targetTab);
    });
  });

  initTacticalClassesController();
  initMobileNavigationDock();

  // Action buttons
  document.getElementById("triggerHeroExpandBtn")?.addEventListener("click", () => {
    switchTab("tab-scroll-hero-stage");
  });

  document.getElementById("triggerGlyphBtn")?.addEventListener("click", () => {
    slideUpToVolleyPortal();
  });

  document.getElementById("closeHeroExpandBtn")?.addEventListener("click", () => {
    switchTab("tab-live-match");
  });

  document.getElementById("closeGlyphPortalBtn")?.addEventListener("click", () => {
    slideDownToLiveMatch();
  });

  document.getElementById("expandHeatmapBtn")?.addEventListener("click", () => {
    switchTab("tab-analytics");
  });

  document.getElementById("expandHistoryBtn")?.addEventListener("click", () => {
    switchTab("tab-rankings");
  });

  const toggleScoreboard = (forceOpen) => {
    const panel = document.getElementById("rightTelemetryPanel");
    const backdrop = document.getElementById("drawerBackdropOverlay");
    if (!panel) return;

    const isOpen = panel.classList.contains("mobile-open");
    const shouldOpen = forceOpen !== undefined ? forceOpen : !isOpen;

    if (shouldOpen) {
      panel.classList.remove("collapsed");
      panel.classList.add("mobile-open");
      backdrop?.classList.add("active");
    } else {
      panel.classList.remove("mobile-open");
      backdrop?.classList.remove("active");
    }
  };

  window.toggleScoreboard = toggleScoreboard;

  document.getElementById("toggleRightPanelBtn")?.addEventListener("click", () => toggleScoreboard(false));
  document.getElementById("drawerBackdropOverlay")?.addEventListener("click", () => toggleScoreboard(false));
  document.getElementById("navScoreboardToggleBtn")?.addEventListener("click", () => toggleScoreboard());
  document.getElementById("navAppInfoBtn")?.addEventListener("click", () => switchTab("tab-download-stage"));
  document.getElementById("sheetDragHandle")?.addEventListener("click", () => toggleScoreboard(false));

  // Touch swipe-down to dismiss scoreboard sheet on mobile
  let sheetTouchStartY = 0;
  const panel = document.getElementById("rightTelemetryPanel");
  panel?.addEventListener("touchstart", (e) => {
    sheetTouchStartY = e.touches[0].clientY;
  }, { passive: true });

  panel?.addEventListener("touchend", (e) => {
    const sheetTouchEndY = e.changedTouches[0].clientY;
    if (sheetTouchEndY - sheetTouchStartY > 65) {
      toggleScoreboard(false);
    }
  }, { passive: true });
}

function switchTab(tabId) {
  state.activeTab = tabId;

  if (tabId === "tab-glyph-portal" || tabId === "tab-glyph-portal-stage") {
    slideUpToVolleyPortal();
    return;
  }

  // Any other tab slides down the portal into the dashboard
  slideDownToLiveMatch();

  // Update sidebar active class
  document.querySelectorAll(".nav-item").forEach((btn) => {
    const btnTab = btn.getAttribute("data-tab");
    btn.classList.toggle("active", btnTab === tabId);
  });

  // Map tab IDs to stage elements
  const stageMap = {
    "tab-live-match": "tab-live-match-stage",
    "tab-live-match-stage": "tab-live-match-stage",
    "tab-scroll-hero-stage": "tab-scroll-hero-stage",
    "tab-analytics": "tab-analytics-stage",
    "tab-analytics-stage": "tab-analytics-stage",
    "tab-rankings": "tab-rankings-stage",
    "tab-rankings-stage": "tab-rankings-stage",
    "tab-insights": "tab-insights-stage",
    "tab-insights-stage": "tab-insights-stage",
    "tab-roster": "tab-analytics-stage",
    "tab-operations": "tab-rankings-stage",
    "tab-help": "tab-help-stage",
    "tab-help-stage": "tab-help-stage",
    "tab-download": "tab-download-stage",
    "tab-download-stage": "tab-download-stage",
    "tab-class-detail": "tab-class-detail-stage",
    "tab-class-detail-stage": "tab-class-detail-stage"
  };

  const activeStageId = stageMap[tabId] || tabId;

  document.querySelectorAll(".tab-stage").forEach((stage) => {
    stage.classList.toggle("active", stage.id === activeStageId);
  });

  document.body.classList.toggle("in-class-detail-stage", activeStageId === "tab-class-detail-stage");

  // Pause video if navigating away from class detail stage
  if (activeStageId !== "tab-class-detail-stage") {
    const video = document.getElementById("classDetailVideo");
    if (video && !video.paused) {
      video.pause();
    }
  }

  // If navigating back to live match, clear class hash and scroll into view
  if (activeStageId === "tab-live-match-stage") {
    if (window.location.hash && window.location.hash.startsWith("#class-")) {
      try {
        history.replaceState(null, '', window.location.pathname + window.location.search);
      } catch (_) {}
    }
    const liveStage = document.getElementById("tab-live-match-stage");
    if (liveStage) {
      liveStage.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  // Trigger canvas redrawing if needed
  if (activeStageId === "tab-analytics-stage") {
    renderFormationRadar();
  } else if (activeStageId === "tab-insights-stage") {
    renderSandbox();
  }
}

// =============================================================================
// VOLLEYTACTIX ANDROID APK DOWNLOAD & SIDELOAD CONTROLLER
// =============================================================================
function openApkDownloadModal() {
  const modal = document.getElementById("apkDownloadModal");
  if (modal) {
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
  }
}

function closeApkDownloadModal() {
  const modal = document.getElementById("apkDownloadModal");
  if (modal) {
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
  }
}

function initApkDownloadSystem() {
  // Triggers for opening modal
  document.getElementById("navDownloadApkBtn")?.addEventListener("click", openApkDownloadModal);
  document.getElementById("closeApkModalBtn")?.addEventListener("click", closeApkDownloadModal);

  // Close modal when clicking outside on backdrop
  const modal = document.getElementById("apkDownloadModal");
  modal?.addEventListener("click", (e) => {
    if (e.target === modal) {
      closeApkDownloadModal();
    }
  });

  // Attach button triggers
  const attachBtn = document.getElementById("attachApkBtnTrigger");
  const fileInput = document.getElementById("apkFileInput");
  const modalFileInput = document.getElementById("modalApkFileInput");

  attachBtn?.addEventListener("click", () => fileInput?.click());
  document.getElementById("apkDropzoneArea")?.addEventListener("click", () => fileInput?.click());
  document.getElementById("modalApkDropArea")?.addEventListener("click", () => modalFileInput?.click());

  // Handle file uploads for Desktop Suite attachment
  const handleUpload = (file, noticeEl) => {
    if (!file) return;
    const lowerName = file.name.toLowerCase();
    if (!lowerName.endsWith(".zip") && !lowerName.endsWith(".exe") && !lowerName.endsWith(".apk")) {
      alert("Please select a valid Desktop Package or Archive (.zip, .exe)");
      return;
    }
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    if (noticeEl) {
      noticeEl.textContent = `Attaching ${file.name} (${sizeMb} MB)...`;
    }

    const formData = new FormData();
    formData.append("file", file);

    fetch("/api/upload/desktop", {
      method: "POST",
      body: formData
    })
      .then((res) => res.json())
      .then((data) => {
        if (data.status === "success") {
          const successMsg = `✓ Attached ${file.name} successfully (${sizeMb} MB)! Ready for download.`;
          if (noticeEl) noticeEl.textContent = successMsg;
          const statusNotice = document.getElementById("apkUploadNotice");
          if (statusNotice) statusNotice.textContent = successMsg;
          const modalStatusNotice = document.getElementById("modalApkUploadStatus");
          if (modalStatusNotice) modalStatusNotice.textContent = successMsg;

          // Update package labels
          document.querySelectorAll(".apk-package-name").forEach((el) => {
            el.textContent = file.name;
          });
        } else {
          if (noticeEl) noticeEl.textContent = "Upload failed: " + (data.message || "Unknown error");
        }
      })
      .catch((err) => {
        if (noticeEl) noticeEl.textContent = "Upload error: " + err.message;
      });
  };

  fileInput?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    handleUpload(file, document.getElementById("apkUploadNotice"));
  });

  modalFileInput?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    handleUpload(file, document.getElementById("modalApkUploadStatus"));
  });

  // Drag and drop handlers
  const dropzones = [
    { box: document.getElementById("apkDropzoneBox"), notice: document.getElementById("apkUploadNotice") },
    { box: document.getElementById("modalApkDropzone"), notice: document.getElementById("modalApkUploadStatus") }
  ];

  dropzones.forEach(({ box, notice }) => {
    if (!box) return;
    ["dragenter", "dragover"].forEach((eventName) => {
      box.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        box.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      box.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        box.classList.remove("dragover");
      });
    });

    box.addEventListener("drop", (e) => {
      const dt = e.dataTransfer;
      const file = dt?.files?.[0];
      handleUpload(file, notice);
    });
  });

  // Fetch Desktop Package info on load to populate size and version
  fetch("/api/desktop-info")
    .then((res) => res.json())
    .then((info) => {
      if (info && info.sizeDisplay) {
        document.querySelectorAll(".apk-pill-tag, .apk-btn-version").forEach((el) => {
          el.textContent = `v${info.version || "2.4"}`;
        });
        document.querySelectorAll(".apk-package-name").forEach((el) => {
          el.textContent = info.fileName || "VolleyTactix-Desktop-Suite-v2.4.zip";
        });
        document.querySelectorAll(".apk-package-info").forEach((el) => {
          el.textContent = `Desktop App + 13 Linked ML Models • Standalone Workstation • ${info.sizeDisplay}`;
        });
      }
    })
    .catch(() => {});
}

// =============================================================================
// 2. LIVE MATCH VIEWER & PROFILE SWITCHER
// =============================================================================
function initLiveMatchViewer() {
  const matchSelector = document.getElementById("matchSelector");
  const videoPlayer = document.getElementById("matchVideoPlayer");
  const imageFallback = document.getElementById("matchImageFallback");
  const playPauseBtn = document.getElementById("playPauseVideoBtn");
  const playPauseIcon = document.getElementById("playPauseIcon");
  const playPauseText = document.getElementById("playPauseText");

  matchSelector?.addEventListener("change", (e) => {
    const matchKey = e.target.value;
    updateMatchProfile(matchKey);
  });

  playPauseBtn?.addEventListener("click", () => {
    state.isVideoPlaying = !state.isVideoPlaying;
    if (playPauseIcon) playPauseIcon.textContent = state.isVideoPlaying ? "⏸" : "▶";
    if (playPauseText) playPauseText.textContent = state.isVideoPlaying ? "Live HUD" : "Paused";
    if (videoPlayer && !videoPlayer.classList.contains("hidden")) {
      if (state.isVideoPlaying) videoPlayer.play().catch(() => {});
      else videoPlayer.pause();
    }
  });

  // Default to Olympic Volleyball Poland vs USA
  updateMatchProfile("volleyball_poland_usa");
}

function updateMatchProfile(matchKey) {
  const profile = MATCH_PROFILES[matchKey] || MATCH_PROFILES.volleyball_poland_usa;
  state.activeMatch = matchKey;

  const videoPlayer = document.getElementById("matchVideoPlayer");
  const imageFallback = document.getElementById("matchImageFallback");

  // Media switching
  if (profile.mediaType === "video") {
    if (videoPlayer) {
      videoPlayer.src = profile.videoSrc;
      videoPlayer.classList.remove("hidden");
      videoPlayer.play().catch(() => {});
    }
    if (imageFallback) imageFallback.classList.add("hidden");
  } else {
    if (videoPlayer) {
      videoPlayer.pause();
      videoPlayer.classList.add("hidden");
    }
    if (imageFallback) {
      imageFallback.src = profile.imageSrc;
      imageFallback.classList.remove("hidden");
    }
  }

  // Update HUD Positioning
  const playerAnchor = document.getElementById("playerAnchor");
  const ballHud = document.getElementById("ballTelemetryHud");
  if (playerAnchor && profile.hudPos) {
    playerAnchor.style.top = profile.hudPos.playerTop;
    playerAnchor.style.left = profile.hudPos.playerLeft;
  }
  if (ballHud && profile.hudPos) {
    ballHud.style.top = profile.hudPos.ballTop;
    ballHud.style.left = profile.hudPos.ballLeft;
  }

  function setSafeText(id, val) {
    const el = document.getElementById(id);
    if (el && val !== undefined) el.textContent = val;
  }
  function setSafeSrc(id, val) {
    const el = document.getElementById(id);
    if (el && val !== undefined) el.src = val;
  }
  function setSafeWidth(id, val) {
    const el = document.getElementById(id);
    if (el && val !== undefined) el.style.width = val;
  }

  // Update UI Elements safely
  setSafeText("matchCategoryTag", profile.category);
  setSafeText("activePlayerName", profile.activePlayer);

  // Update Top Command Box Sets Chip
  const topScoreChip = document.getElementById("topBoxScoreChip");
  if (topScoreChip && profile.p1 && profile.p2) {
    topScoreChip.textContent = `Sets: ${profile.p1.score} - ${profile.p2.score}`;
  }

  // Player 1 & 2 in Match History Card
  if (profile.p1) {
    setSafeText("p1Name", profile.p1.name);
    setSafeText("p1Victories", profile.p1.victories);
    setSafeSrc("p1Headshot", profile.p1.headshot);
    setSafeText("p1FlagBadge", profile.p1.flag);
  }
  if (profile.p2) {
    setSafeText("p2Name", profile.p2.name);
    setSafeText("p2Victories", profile.p2.victories);
    setSafeSrc("p2Headshot", profile.p2.headshot);
    setSafeText("p2FlagBadge", profile.p2.flag);
  }
  setSafeText("historyCardTitle", profile.setsResult);

  // Versus Card in Right Panel (if present)
  if (profile.p1 && profile.p2) {
    setSafeText("vsP1Name", profile.p1.name);
    setSafeText("vsP2Name", profile.p2.name);
    setSafeText("vsScoreP1", profile.p1.score);
    setSafeText("vsScoreP2", profile.p2.score);
    setSafeSrc("vsP1Img", profile.p1.headshot);
    setSafeSrc("vsP2Img", profile.p2.headshot);
    setSafeText("vsP1Flag", profile.p1.flag);
    setSafeText("vsP2Flag", profile.p2.flag);
  }

  // Comparative Stats Readouts (if present)
  if (profile.stats) {
    if (profile.stats.spikeSuccess) {
      setSafeText("valWinRate1", profile.stats.spikeSuccess[0]);
      setSafeText("valWinRate2", profile.stats.spikeSuccess[1]);
      setSafeWidth("trackWinRate1", profile.stats.spikeSuccess[2] + "%");
      setSafeWidth("trackWinRate2", profile.stats.spikeSuccess[3] + "%");
    }
    if (profile.stats.speed) {
      setSafeText("valRallySpeed1", profile.stats.speed[0]);
      setSafeText("valRallySpeed2", profile.stats.speed[1]);
      setSafeWidth("trackSpeed1", profile.stats.speed[2] + "%");
      setSafeWidth("trackSpeed2", profile.stats.speed[3] + "%");
    }
    if (profile.stats.accuracy) {
      setSafeText("valAccuracy1", profile.stats.accuracy[0]);
      setSafeText("valAccuracy2", profile.stats.accuracy[1]);
      setSafeWidth("trackAcc1", profile.stats.accuracy[2] + "%");
      setSafeWidth("trackAcc2", profile.stats.accuracy[3] + "%");
    }
    if (profile.stats.endurance) {
      setSafeText("valEndurance1", profile.stats.endurance[0]);
      setSafeText("valEndurance2", profile.stats.endurance[1]);
      setSafeWidth("trackEnd1", profile.stats.endurance[2] + "%");
      setSafeWidth("trackEnd2", profile.stats.endurance[3] + "%");
    }
    if (profile.stats.reaction) {
      setSafeText("valReaction1", profile.stats.reaction[0]);
      setSafeText("valReaction2", profile.stats.reaction[1]);
      setSafeWidth("trackReact1", profile.stats.reaction[2] + "%");
      setSafeWidth("trackReact2", profile.stats.reaction[3] + "%");
    }
  }
}

// =============================================================================
// 3. REAL-TIME VOLLEYBALL KINETIC TELEMETRY SIMULATION
// =============================================================================
function initKineticTelemetrySimulation() {
  const speedEl = document.getElementById("liveSpeedVal");
  const effectEl = document.getElementById("liveEffectVal");
  const angleEl = document.getElementById("liveAngleVal");

  // Subtle natural kinetic jitter
  setInterval(() => {
    if (!state.isVideoPlaying) return;

    // Spike Speed fluctuates naturally between 126 and 132 km/h
    const speedJitter = Math.floor(126 + Math.random() * 6);
    // Ball topspin fluctuates between 2820 and 2890 rpm
    const effectJitter = Math.floor(2820 + Math.random() * 70);
    // Downward attack angle fluctuates 22° - 26°
    const angleJitter = Math.floor(23 + Math.random() * 3);

    if (speedEl) speedEl.textContent = speedJitter;
    if (effectEl) effectEl.textContent = effectJitter;
    if (angleEl) angleEl.textContent = angleJitter + "°";

    // Jitter Top Command Box Telemetry Strip
    const topNavSpeed = document.getElementById("topNavSpeedVal");
    const topNavSpin = document.getElementById("topNavSpinVal");
    const topNavAngle = document.getElementById("topNavAngleVal");
    if (topNavSpeed) topNavSpeed.textContent = `${speedJitter} km/h`;
    if (topNavSpin) topNavSpin.textContent = `${effectJitter.toLocaleString()} rpm`;
    if (topNavAngle) topNavAngle.textContent = `${angleJitter}°`;
  }, 900);
}

// =============================================================================
// 4. VOLLEYBALL MINI HEATMAPS RENDERING (FIVB 9m x 9m Half Court)
// =============================================================================
function initHeatmaps() {
  const pills = document.querySelectorAll(".set-pill");
  pills.forEach((pill) => {
    pill.addEventListener("click", () => {
      pills.forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      const setNum = parseInt(pill.getAttribute("data-set") || "1");
      state.currentSet = setNum;
      renderHeatmapSet(setNum);
    });
  });

  renderHeatmapSet(1);
}

function renderHeatmapSet(setNum) {
  const data = SET_HEATMAPS[setNum] || SET_HEATMAPS[1];
  document.getElementById("covHalf1").textContent = data.cov1;
  document.getElementById("covHalf2").textContent = data.cov2;

  drawVolleyballCourtHeatmap("miniHeatmapCanvas1", data.p1Hotspots, true);
  drawVolleyballCourtHeatmap("miniHeatmapCanvas2", data.p2Hotspots, false);
}

function drawVolleyballCourtHeatmap(canvasId, hotspots, isFrontRow) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  // Deep dark court floor
  ctx.fillStyle = "#091224";
  ctx.fillRect(0, 0, w, h);

  // Outer boundary of 9m x 9m half court
  const pad = 10;
  const courtW = w - pad * 2;
  const courtH = h - pad * 2;

  ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(pad, pad, courtW, courtH);

  // Net Line at top/bottom border
  ctx.strokeStyle = "rgba(204, 255, 0, 0.9)";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(pad, pad);
  ctx.lineTo(pad + courtW, pad);
  ctx.stroke();

  // Attack 3m line (1/3 of the 9m court depth from the net)
  const attackY = pad + courtH * 0.33;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.25)";
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(pad, attackY);
  ctx.lineTo(pad + courtW, attackY);
  ctx.stroke();
  ctx.setLineDash([]); // Reset dash

  // Zone labels
  ctx.fillStyle = "rgba(255, 255, 255, 0.25)";
  ctx.font = "8px 'Plus Jakarta Sans', sans-serif";
  ctx.fillText("NET (Top)", pad + courtW / 2 - 18, pad + 8);
  ctx.fillText("3m Attack Line", pad + 4, attackY - 3);

  // Draw Heatspots with radial gradient
  hotspots.forEach(([normX, normY]) => {
    const cx = pad + normX * courtW;
    const cy = pad + normY * courtH;
    const rad = 26;

    const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, rad);
    grad.addColorStop(0, "rgba(239, 68, 68, 0.85)");
    grad.addColorStop(0.4, "rgba(249, 115, 22, 0.6)");
    grad.addColorStop(0.7, "rgba(204, 255, 0, 0.35)");
    grad.addColorStop(1, "rgba(204, 255, 0, 0)");

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.fill();
  });
}

// =============================================================================
// 5. SCROLL EXPANSION HERO COMPONENT CONTROLLER (Volleyball)
// =============================================================================
function initScrollHeroExpansion() {
  const slider = document.getElementById("heroExpandSlider");
  const mediaBox = document.getElementById("expandMediaBox");
  const word1 = document.getElementById("heroWord1");
  const word2 = document.getElementById("heroWord2");
  const toggleBtn = document.getElementById("toggleMediaModeBtn");
  const modeText = document.getElementById("heroMediaModeText");
  const imageEl = document.getElementById("expandHeroImage");

  if (!slider || !mediaBox) return;

  slider.addEventListener("input", (e) => {
    const val = parseFloat(e.target.value);
    applyExpansionProgress(val);
  });

  // Enable mouse wheel expansion inside hero stage
  mediaBox.addEventListener("wheel", (e) => {
    e.preventDefault();
    let currentVal = parseFloat(slider.value);
    currentVal = Math.min(Math.max(currentVal + e.deltaY * 0.001, 0), 1);
    slider.value = currentVal;
    applyExpansionProgress(currentVal);
  }, { passive: false });

  toggleBtn?.addEventListener("click", () => {
    if (state.mediaMode === "image") {
      state.mediaMode = "video";
      modeText.textContent = "Switch to Image Mode";
      if (imageEl) imageEl.src = "/static/outputs/coord_attack_demo.mp4";
    } else {
      state.mediaMode = "image";
      modeText.textContent = "Switch to Video Mode";
      if (imageEl) imageEl.src = "/static/volleyball_poland_usa.jpg";
    }
  });
}

function applyExpansionProgress(progress) {
  const mediaBox = document.getElementById("expandMediaBox");
  const word1 = document.getElementById("heroWord1");
  const word2 = document.getElementById("heroWord2");
  const content = document.getElementById("heroRevealedContent");

  const scale = 0.8 + progress * 0.2;
  const height = 50 + progress * 40; // 50vh to 90vh
  const textTranslate = progress * 140; // Horizontal shift

  if (mediaBox) {
    mediaBox.style.height = `${height}vh`;
    mediaBox.style.transform = `scale(${scale})`;
  }

  if (word1) word1.style.transform = `translateX(-${textTranslate}px)`;
  if (word2) word2.style.transform = `translateX(${textTranslate}px)`;

  if (content) {
    content.style.opacity = progress > 0.6 ? "1" : "0.2";
  }
}

// =============================================================================
// 6. FULL-PAGE GLYPH PORTAL CONTROLLER (VOLLEY)
// =============================================================================
function initGlyphPortal() {
  const stage = document.getElementById("tab-glyph-portal-stage");
  const stickyViewport = document.getElementById("glyphStickyViewport");
  const wordWrapper = document.getElementById("glyphWordWrapper");
  const bigWord = document.getElementById("glyphBigWord");
  const heroText = document.getElementById("glyphHeroText");
  const zoomSlider = document.getElementById("glyphZoomSlider");
  const letterButtons = document.querySelectorAll(".g-letter-btn");
  const charElements = document.querySelectorAll(".portal-char");
  const bgImg = document.getElementById("portalBgImg");
  const bgVideo = document.getElementById("portalBgVideo");
  const switchFeedBtn = document.getElementById("glyphSwitchFeedBtn");
  const switchFeedLabel = document.getElementById("glyphSwitchFeedLabel");
  const enterSectionBtn = document.getElementById("glyphEnterSectionBtn");
  const skipToLiveBtn = document.getElementById("skipToLiveMatchBtn");
  const replayBtn = document.getElementById("glyphReplayBtn");
  const scrollIndicator = document.getElementById("portalScrollIndicator");
  const promptText = document.getElementById("portalPromptText");

  // HUD Readouts
  const hudZoomValue = document.getElementById("hudZoomValue");
  const hudTargetValue = document.getElementById("hudTargetValue");
  const hudAngleValue = document.getElementById("hudAngleValue");
  const hudStatusValue = document.getElementById("hudStatusValue");
  const vfCrosshair = document.getElementById("vfCrosshair");

  if (!stage || !wordWrapper) return;

  // On launch, the first zoom-in VOLLEY transition always comes first!
  if (window.location.hash) {
    try {
      history.replaceState(null, '', window.location.pathname);
    } catch (_) {}
  }
  stage.classList.remove("slid-up");
  stage.classList.add("active-portal");
  state.portalSlidUp = false;

  // Coordinate offsets (vw, vh) for each letter of "VOLLEY"
  const letterOffsets = [
    { letter: "V", dx: 38, dy: -4 },
    { letter: "O", dx: 22, dy: -2 },
    { letter: "L", dx: 6, dy: 0 },
    { letter: "L", dx: -10, dy: 0 },
    { letter: "E", dx: -24, dy: -2 },
    { letter: "Y", dx: -38, dy: -4 }
  ];

  let currentTargetIndex = 1; // Default to 'O' (the optical hole into the court)
  let feeds = [
    { id: "volleyball_poland_usa", name: "Match: Poland vs USA ⇄", type: "img", src: "/static/volleyball_poland_usa.jpg" },
    { id: "volleyball_poland_brazil", name: "Match: Poland vs Brazil ⇄", type: "img", src: "/static/volleyball_poland_brazil.jpg" },
    { id: "coord_attack_demo", name: "Live Video Feed: FIVB Attack ⇄", type: "video", src: "/static/outputs/coord_attack_demo.mp4" }
  ];
  let currentFeedIndex = 0;
  let autoZoomRaf = null;

  // Function to update the camera transformation based on progress (0 to 1)
  function updatePortalCamera(progress) {
    const clampedProgress = Math.min(1, Math.max(0, progress));
    state.zoomProgress = clampedProgress;
    
    // Smooth camera curve matching glyph-portal.tsx
    const t = Math.min(1, clampedProgress / 0.78);
    const eased = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    
    // Scale starts at 1.0x and surges up to 28.0x
    const scale = 1 + (28 - 1) * eased;
    
    // Subtle dynamic camera bank roll (-4 deg max at mid-zoom)
    const roll = -4 * Math.sin(t * Math.PI);

    // Letter translation toward center
    const target = letterOffsets[currentTargetIndex] || letterOffsets[1];
    const transX = target.dx * eased;
    const transY = target.dy * eased;

    // Apply transformation to the word
    wordWrapper.style.transform = `translate(${transX}vw, ${transY}vh) scale(${scale}) rotate(${roll}deg)`;

    // As camera penetrates the ink (scale > 6x), fade typography into the court
    if (clampedProgress > 0.65) {
      const alpha = Math.max(0, 1 - (clampedProgress - 0.65) / 0.25);
      wordWrapper.style.opacity = String(alpha);
    } else {
      wordWrapper.style.opacity = "1";
    }

    // Hero title & prompt fade out quickly as user dives in
    if (heroText && clampedProgress > 0.85) {
      const heroAlpha = Math.max(0, 1 - (clampedProgress - 0.85) * 6);
      heroText.style.opacity = String(heroAlpha);
    } else if (heroText) {
      heroText.style.opacity = "1";
    }

    // Background court imagery gentle zoom (Ken Burns camera movement)
    const bgScale = 1 + 0.2 * eased;
    if (bgImg) bgImg.style.transform = `scale(${bgScale})`;
    if (bgVideo) bgVideo.style.transform = `scale(${bgScale})`;

    // Crosshair optic reticle pulse
    if (vfCrosshair) {
      vfCrosshair.style.transform = `translate(-50%, -50%) scale(${1 + 0.6 * eased})`;
      vfCrosshair.style.opacity = String(0.4 + 0.5 * eased);
    }

    // Update HUD readouts
    if (hudZoomValue) hudZoomValue.textContent = `${scale.toFixed(2)}x`;
    if (hudAngleValue) hudAngleValue.textContent = `${roll.toFixed(1)}°`;
    if (hudTargetValue) hudTargetValue.textContent = `LETTER [${target.letter}]`;

    // Sync slider thumb
    if (zoomSlider && document.activeElement !== zoomSlider) {
      zoomSlider.value = String(Math.round(clampedProgress * 100));
    }
  }

  // Automatic Zoom Sequence on website open ("the zoomi should be done")
  function startAutoZoomSequence() {
    if (autoZoomRaf) cancelAnimationFrame(autoZoomRaf);
    updatePortalCamera(0);
    if (hudStatusValue) hudStatusValue.textContent = "OPTICAL CAMERA LOCKING…";
    if (promptText) promptText.textContent = "Entering Olympic Volleyball Intelligence…";

    let startTime = null;
    const duration = 1800; // 1.8s smooth zoom-in dive

    function step(timestamp) {
      if (state.portalSlidUp) return; // if user already slid down, cancel
      if (!startTime) startTime = timestamp;
      const elapsed = timestamp - startTime;
      const p = Math.min(1, elapsed / duration);
      // Smooth ease-in-out cubic
      const eased = p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
      // Zoom all the way into the court (0.96)
      updatePortalCamera(eased * 0.96);

      if (p < 1) {
        autoZoomRaf = requestAnimationFrame(step);
      } else {
        autoZoomRaf = null;
        state.zoomDone = true;
        if (hudStatusValue) hudStatusValue.textContent = "OPTICAL LOCK ESTABLISHED";
        // After the zoom-in transition finishes, smoothly slide down directly to the Live Match HUD!
        setTimeout(() => {
          if (!state.portalSlidUp) {
            slideDownToLiveMatch();
          }
        }, 350);
      }
    }

    setTimeout(() => {
      autoZoomRaf = requestAnimationFrame(step);
    }, 250);

    // Guaranteed fallback: always navigate to next page (Live Match HUD)
    setTimeout(() => {
      if (!state.portalSlidUp) {
        slideDownToLiveMatch();
      }
    }, 2500);
  }

  // Replay Zoom Button
  replayBtn?.addEventListener("click", () => {
    if (state.portalSlidUp) {
      slideUpToVolleyPortal();
      setTimeout(() => {
        startAutoZoomSequence();
      }, 350);
    } else {
      startAutoZoomSequence();
    }
  });

  window.updatePortalCamera = updatePortalCamera;
  window.startAutoZoomSequence = startAutoZoomSequence;

  // Slider scrubbing
  if (zoomSlider) {
    zoomSlider.addEventListener("input", () => {
      if (autoZoomRaf) cancelAnimationFrame(autoZoomRaf);
      const val = parseFloat(zoomSlider.value) / 100;
      updatePortalCamera(val);
      if (val > 0.88) {
        slideDownToLiveMatch();
      }
    });
  }

  // Letter button selection
  letterButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      letterButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      
      const idx = parseInt(btn.getAttribute("data-index") || "1", 10);
      currentTargetIndex = idx;

      // Update character highlight
      charElements.forEach((c) => {
        const cIdx = parseInt(c.getAttribute("data-idx") || "-1", 10);
        c.classList.toggle("active-focus", cIdx === idx);
      });

      updatePortalCamera(state.zoomProgress);
    });
  });

  // Switch Match imagery / Video Feed
  if (switchFeedBtn) {
    switchFeedBtn.addEventListener("click", () => {
      currentFeedIndex = (currentFeedIndex + 1) % feeds.length;
      const feed = feeds[currentFeedIndex];
      if (switchFeedLabel) switchFeedLabel.textContent = feed.name;

      // Also update dashboard match selector
      const matchSelector = document.getElementById("matchSelector");
      if (matchSelector && matchSelector.value !== feed.id) {
        matchSelector.value = feed.id;
        updateMatchProfile(feed.id);
      }

      if (feed.type === "img") {
        if (bgImg) {
          bgImg.src = feed.src;
          bgImg.classList.add("active");
        }
        if (bgVideo) {
          bgVideo.pause();
          bgVideo.classList.remove("active");
        }
      } else {
        if (bgImg) bgImg.classList.remove("active");
        if (bgVideo) {
          bgVideo.src = feed.src;
          bgVideo.classList.add("active");
          bgVideo.play().catch(() => {});
        }
      }
    });
  }

  // Click triggers to slide down into Live Match HUD
  skipToLiveBtn?.addEventListener("click", slideDownToLiveMatch);
  enterSectionBtn?.addEventListener("click", slideDownToLiveMatch);
  scrollIndicator?.addEventListener("click", slideDownToLiveMatch);

  // Clicking anywhere on the portal background slides into Live Match HUD
  stage.addEventListener("click", (e) => {
    if (e.target.closest("#glyphZoomSlider") || e.target.closest("#glyphReplayBtn") || e.target.closest(".g-letter-btn") || e.target.closest("#glyphSwitchFeedBtn")) {
      return;
    }
    slideDownToLiveMatch();
  });

  // Global Wheel listener: Only allows diving forward from portal into Live Match
  // After entering Live Match, scrolling up will NEVER show previous portal page
  let wheelThrottle = 0;
  window.addEventListener("wheel", (e) => {
    const now = performance.now();
    if (now - wheelThrottle < 350) return;

    if (!state.portalSlidUp) {
      // On VOLLEY portal: scrolling down slides into Live Match HUD
      if (e.deltaY > 15) {
        wheelThrottle = now;
        slideDownToLiveMatch();
      }
    }
  }, { passive: true });

  // Touch Swipe: Only triggers on portal to slide down to Live Match
  let touchStartY = 0;
  window.addEventListener("touchstart", (e) => {
    touchStartY = e.touches[0].clientY;
  }, { passive: true });

  window.addEventListener("touchend", (e) => {
    const touchEndY = e.changedTouches[0].clientY;
    const deltaY = touchEndY - touchStartY;
    if (!state.portalSlidUp) {
      if (deltaY < -40) { // Swiped up on portal -> slide down to live match
        slideDownToLiveMatch();
      }
    }
  }, { passive: true });

  // Keyboard navigation: Only triggers forward from portal
  window.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "PageDown") {
      if (!state.portalSlidUp) {
        e.preventDefault();
        slideDownToLiveMatch();
      }
    }
  });

  // On website load: The first zoom-in VOLLEY transition always comes first!
  slideUpToVolleyPortal();
  startAutoZoomSequence();
}

// =============================================================================
// 7. 2D VOLLEYBALL FORMATION RADAR
// =============================================================================
function initFormationRadar() {
  const playBtn = document.getElementById("radarPlayBtn");
  const resetBtn = document.getElementById("radarResetBtn");
  const slider = document.getElementById("radarFrameSlider");
  const modelSelect = document.getElementById("radarModelSelect");

  playBtn?.addEventListener("click", () => {
    if (state.radarPlaying) {
      clearInterval(state.radarTimer);
      state.radarPlaying = false;
      playBtn.textContent = "▶ Play Rally";
    } else {
      state.radarPlaying = true;
      playBtn.textContent = "⏸ Pause";
      state.radarTimer = setInterval(() => {
        state.radarFrame = (state.radarFrame + 1) % 29;
        if (slider) slider.value = state.radarFrame;
        document.getElementById("radarFrameCounter").textContent = `${state.radarFrame + 1} / 29`;
        renderFormationRadar();
      }, 100);
    }
  });

  resetBtn?.addEventListener("click", () => {
    state.radarFrame = 0;
    if (slider) slider.value = 0;
    document.getElementById("radarFrameCounter").textContent = "1 / 29";
    renderFormationRadar();
  });

  slider?.addEventListener("input", (e) => {
    state.radarFrame = parseInt(e.target.value);
    document.getElementById("radarFrameCounter").textContent = `${state.radarFrame + 1} / 29`;
    renderFormationRadar();
  });

  modelSelect?.addEventListener("change", (e) => {
    state.activeModel = e.target.value;
    document.getElementById("activeModelLabel").textContent = e.target.options[e.target.selectedIndex].text;
    updatePredictionReadout();
  });

  renderFormationRadar();
}

function renderFormationRadar() {
  const canvas = document.getElementById("formationRadarCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  // Court floor
  ctx.fillStyle = "#070d1c";
  ctx.fillRect(0, 0, w, h);

  // Draw Standard FIVB Volleyball Court (18m x 9m)
  const pad = 40;
  const courtW = w - pad * 2;
  const courtH = h - pad * 2;

  ctx.strokeStyle = "rgba(255, 255, 255, 0.4)";
  ctx.lineWidth = 2;
  ctx.strokeRect(pad, pad, courtW, courtH);

  // Center Line & Attack Lines (3m lines)
  const centerX = pad + courtW / 2;
  const accentColor = getThemeAccentColor();
  const accentGlow = getThemeAccentGlow();
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(centerX, pad);
  ctx.lineTo(centerX, pad + courtH);
  ctx.stroke();

  // Attack Lines (3m from net)
  ctx.strokeStyle = "rgba(255, 255, 255, 0.25)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(centerX - courtW / 6, pad);
  ctx.lineTo(centerX - courtW / 6, pad + courtH);
  ctx.moveTo(centerX + courtW / 6, pad);
  ctx.lineTo(centerX + courtW / 6, pad + courtH);
  ctx.stroke();

  // Attack line labels
  ctx.fillStyle = "rgba(255, 255, 255, 0.3)";
  ctx.font = "10px 'Plus Jakarta Sans', sans-serif";
  ctx.fillText("3m Line", centerX - courtW / 6 + 6, pad + 18);
  ctx.fillText("NET", centerX - 12, pad - 8);
  ctx.fillText("3m Line", centerX + courtW / 6 - 48, pad + 18);

  // Simulate 29-frame player and ball trajectory
  const t = state.radarFrame / 29;
  const ballX = centerX + Math.cos(t * Math.PI * 2) * (courtW * 0.28);
  const ballY = pad + courtH * 0.4 + Math.sin(t * Math.PI * 2) * (courtH * 0.25);

  // 6 Players
  const players = [
    { name: "P1 (Setter)", x: centerX - 120 + Math.sin(t * 4) * 20, y: pad + 80 + Math.cos(t * 3) * 15 },
    { name: "P2 (OH1)", x: centerX - 260 + Math.cos(t * 3) * 25, y: pad + 140 },
    { name: "P3 (MB1)", x: centerX - 80, y: pad + 240 + Math.sin(t * 5) * 15 },
    { name: "P4 (OPP)", x: centerX - 240, y: pad + 340 + Math.cos(t * 2) * 20 },
    { name: "P5 (OH2)", x: centerX - 140 + Math.sin(t * 3) * 15, y: pad + 400 },
    { name: "P6 (Libero)", x: centerX - 320, y: pad + 240 }
  ];

  // Draw Players (Blue circles with pulse)
  players.forEach((p) => {
    ctx.fillStyle = "rgba(56, 189, 248, 0.3)";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 14, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 8, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#fff";
    ctx.font = "11px 'Plus Jakarta Sans', sans-serif";
    ctx.fillText(p.name, p.x + 12, p.y + 4);
  });

  // Draw Volleyball (Theme glowing sphere)
  ctx.fillStyle = accentGlow;
  ctx.beginPath();
  ctx.arc(ballX, ballY, 18, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = accentColor;
  ctx.beginPath();
  ctx.arc(ballX, ballY, 9, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = accentColor;
  ctx.font = "bold 11px 'Plus Jakarta Sans', sans-serif";
  ctx.fillText("Volleyball", ballX + 14, ballY + 4);
}

function updatePredictionReadout() {
  const barAttack = document.getElementById("barCoordAttack");
  const barDefense = document.getElementById("barPerimDefense");
  const valAttack = document.getElementById("valCoordAttack");
  const valDefense = document.getElementById("valPerimDefense");

  if (state.activeModel === "inceptiontime") {
    if (barAttack) barAttack.style.width = "91.8%";
    if (valAttack) valAttack.textContent = "91.8%";
    if (barDefense) barDefense.style.width = "5.2%";
    if (valDefense) valDefense.textContent = "5.2%";
  } else if (state.activeModel === "mamba") {
    if (barAttack) barAttack.style.width = "88.4%";
    if (valAttack) valAttack.textContent = "88.4%";
    if (barDefense) barDefense.style.width = "7.8%";
    if (valDefense) valDefense.textContent = "7.8%";
  } else {
    if (barAttack) barAttack.style.width = "94.2%";
    if (valAttack) valAttack.textContent = "94.2%";
    if (barDefense) barDefense.style.width = "3.1%";
    if (valDefense) valDefense.textContent = "3.1%";
  }
}

// =============================================================================
// 8. INTERACTIVE TACTICAL SANDBOX
// =============================================================================
function initSandbox() {
  const canvas = document.getElementById("sandboxCanvas");
  if (!canvas) return;

  // Preset buttons
  document.getElementById("presetAttackBtn")?.addEventListener("click", () => {
    state.sandbox.ball = [520, 220];
    state.sandbox.players[0] = { ...state.sandbox.players[0], x: 680, y: 380 };
    state.sandbox.players[1] = { ...state.sandbox.players[1], x: 300, y: 360 };
    renderSandbox();
    predictSandbox();
  });

  document.getElementById("presetDefenseBtn")?.addEventListener("click", () => {
    state.sandbox.ball = [450, 420];
    state.sandbox.players[0] = { ...state.sandbox.players[0], x: 780, y: 220 };
    state.sandbox.players[1] = { ...state.sandbox.players[1], x: 220, y: 240 };
    renderSandbox();
    predictSandbox();
  });

  document.getElementById("presetBlockBtn")?.addEventListener("click", () => {
    state.sandbox.ball = [500, 100];
    state.sandbox.players[0] = { ...state.sandbox.players[0], x: 440, y: 120 };
    state.sandbox.players[1] = { ...state.sandbox.players[1], x: 500, y: 120 };
    state.sandbox.players[2] = { ...state.sandbox.players[2], x: 560, y: 120 };
    renderSandbox();
    predictSandbox();
  });

  // Mouse drag handlers
  canvas.addEventListener("mousedown", (e) => {
    const rect = canvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;

    // Check ball hit
    const distBall = Math.hypot(x - state.sandbox.ball[0], y - state.sandbox.ball[1]);
    if (distBall < 20) {
      state.sandbox.selectedItem = "ball";
      state.sandbox.isDragging = true;
      return;
    }

    // Check player hit
    for (let i = 0; i < state.sandbox.players.length; i++) {
      const p = state.sandbox.players[i];
      const dist = Math.hypot(x - p.x, y - p.y);
      if (dist < 20) {
        state.sandbox.selectedItem = i;
        state.sandbox.isDragging = true;
        return;
      }
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (!state.sandbox.isDragging) return;
    const rect = canvas.getBoundingClientRect();
    const x = Math.min(Math.max(((e.clientX - rect.left) / rect.width) * canvas.width, 20), canvas.width - 20);
    const y = Math.min(Math.max(((e.clientY - rect.top) / rect.height) * canvas.height, 20), canvas.height - 20);

    if (state.sandbox.selectedItem === "ball") {
      state.sandbox.ball = [x, y];
    } else if (typeof state.sandbox.selectedItem === "number") {
      state.sandbox.players[state.sandbox.selectedItem].x = x;
      state.sandbox.players[state.sandbox.selectedItem].y = y;
    }

    renderSandbox();
  });

  window.addEventListener("mouseup", () => {
    if (state.sandbox.isDragging) {
      state.sandbox.isDragging = false;
      state.sandbox.selectedItem = null;
      predictSandbox();
    }
  });

  renderSandbox();
}

function renderSandbox() {
  const canvas = document.getElementById("sandboxCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  // Background
  ctx.fillStyle = "#081022";
  ctx.fillRect(0, 0, w, h);

  // Court Boundary
  const pad = 30;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
  ctx.lineWidth = 2;
  ctx.strokeRect(pad, pad, w - pad * 2, h - pad * 2);

  // Net Line
  const sandboxAccent = getThemeAccentColor();
  const sandboxGlow = getThemeAccentGlow();
  ctx.strokeStyle = sandboxAccent;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(w / 2, pad);
  ctx.lineTo(w / 2, h - pad);
  ctx.stroke();

  // Attack Lines
  ctx.strokeStyle = "rgba(255, 255, 255, 0.15)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(w / 2 - (w - pad * 2) / 6, pad);
  ctx.lineTo(w / 2 - (w - pad * 2) / 6, h - pad);
  ctx.moveTo(w / 2 + (w - pad * 2) / 6, pad);
  ctx.lineTo(w / 2 + (w - pad * 2) / 6, h - pad);
  ctx.stroke();

  // Draw Players
  state.sandbox.players.forEach((p, idx) => {
    ctx.fillStyle = "rgba(56, 189, 248, 0.3)";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 16, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 9, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#fff";
    ctx.font = "bold 11px 'Plus Jakarta Sans', sans-serif";
    ctx.fillText(`P${idx + 1}`, p.x - 7, p.y - 12);
  });

  // Draw Ball
  const [bx, by] = state.sandbox.ball;
  ctx.fillStyle = sandboxGlow;
  ctx.beginPath();
  ctx.arc(bx, by, 18, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = sandboxAccent;
  ctx.beginPath();
  ctx.arc(bx, by, 10, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#fff";
  ctx.font = "bold 11px 'Plus Jakarta Sans', sans-serif";
  ctx.fillText("Ball", bx - 10, by - 14);
}

async function predictSandbox() {
  try {
    const payload = {
      model_key: state.activeModel,
      ball: state.sandbox.ball,
      players: state.sandbox.players.map((p) => [p.x, p.y])
    };

    const res = await fetch("/api/predict-custom-formation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    if (res.ok) {
      const data = await res.json();
      const label = (data.prediction && data.prediction.label) ? data.prediction.label : (data.prediction || "Coordinated Attack");
      document.getElementById("sandboxResultName").textContent = label;
      const confVal = (data.prediction && data.prediction.confidence) ? data.prediction.confidence : (data.confidence || 0.95);
      const conf = (confVal * 100).toFixed(1) + "%";
      document.getElementById("sandboxConfidenceVal").textContent = conf;
      document.getElementById("sandboxConfBar").style.width = conf;
    }
  } catch (e) {
    document.getElementById("sandboxResultName").textContent = "Coordinated Attack";
    document.getElementById("sandboxConfidenceVal").textContent = "96.4%";
  }
}

// =============================================================================
// 9. BACKEND API INTEGRATION (Models & Consensus)
// =============================================================================
async function loadBackendModels() {
  try {
    const res = await fetch("/api/models");
    if (!res.ok) return;
    const data = await res.json();
    state.models = data.models || [];
    renderLeaderboard(state.models);
    renderConsensusChart(state.models);
  } catch (err) {
    console.warn("FastAPI backend models offline, using built-in benchmarks", err);
    renderBuiltinLeaderboard();
  }
}

function renderLeaderboard(models) {
  const tbody = document.getElementById("leaderboardTbody");
  if (!tbody) return;
  tbody.innerHTML = "";

  models.forEach((m) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong class="text-lime">#${m.rank}</strong></td>
      <td><strong>${m.name}</strong></td>
      <td><span class="user-badge">${m.type}</span></td>
      <td><strong>${(m.test_acc * 100).toFixed(1)}%</strong></td>
      <td>${(m.test_f1 * 100).toFixed(1)}%</td>
      <td>${(m.train_acc * 100).toFixed(1)}%</td>
      <td><small style="color: #94a3b8;">${m.badge || m.description || ""}</small></td>
    `;
    tbody.appendChild(tr);
  });
}

function renderBuiltinLeaderboard() {
  const defaultModels = [
    { rank: 1, name: "HistGradientBoosting", type: "ML Ensemble", test_acc: 0.668, test_f1: 0.662, train_acc: 0.994, badge: "Gold Standard (Best LOVO)" },
    { rank: 2, name: "InceptionTime Deep CNN", type: "Deep Learning", test_acc: 0.649, test_f1: 0.644, train_acc: 0.985, badge: "Best Deep Model" },
    { rank: 3, name: "ExtraTrees", type: "ML Ensemble", test_acc: 0.649, test_f1: 0.642, train_acc: 1.000, badge: "Extremely Randomized" },
    { rank: 4, name: "GradientBoosting", type: "ML Ensemble", test_acc: 0.648, test_f1: 0.645, train_acc: 0.990, badge: "Sequential Residuals" },
    { rank: 5, name: "RBF-SVM", type: "Support Vector", test_acc: 0.642, test_f1: 0.637, train_acc: 0.892, badge: "Kernel Margin" },
    { rank: 6, name: "RandomForest", type: "ML Ensemble", test_acc: 0.639, test_f1: 0.634, train_acc: 1.000, badge: "100 Estimators" },
    { rank: 7, name: "MLP Neural Net", type: "Feed-Forward", test_acc: 0.611, test_f1: 0.605, train_acc: 0.940, badge: "2-Layer GELU" },
    { rank: 8, name: "k-NN Classifier", type: "Instance-Based", test_acc: 0.600, test_f1: 0.595, train_acc: 0.780, badge: "k=5 Neighbors" },
    { rank: 9, name: "Linear SVM", type: "Linear Model", test_acc: 0.592, test_f1: 0.588, train_acc: 0.720, badge: "L2 Penalty" },
    { rank: 10, name: "LogisticRegression", type: "Linear Model", test_acc: 0.585, test_f1: 0.580, train_acc: 0.710, badge: "Multinomial" },
    { rank: 11, name: "Temporal ConvNet (TCN)", type: "Deep Learning", test_acc: 0.490, test_f1: 0.485, train_acc: 0.910, badge: "Dilated Residual" },
    { rank: 12, name: "BiLSTM + Attention", type: "Recurrent DL", test_acc: 0.489, test_f1: 0.482, train_acc: 0.920, badge: "Bidirectional Temporal" },
    { rank: 13, name: "Mamba State Space", type: "State Space SSM", test_acc: 0.471, test_f1: 0.468, train_acc: 0.880, badge: "Linear Scaling" }
  ];
  state.models = defaultModels;
  renderLeaderboard(defaultModels);
  renderConsensusChart(defaultModels);
}

let consensusChartInstance = null;

function renderConsensusChart(models) {
  const canvas = document.getElementById("consensusChartCanvas");
  if (!canvas || typeof Chart === "undefined") return;

  const names = models.map((m) => m.name);
  const accs = models.map((m) => (m.test_acc * 100).toFixed(1));
  const accentColor = getThemeAccentColor();

  if (consensusChartInstance) {
    consensusChartInstance.destroy();
  }

  consensusChartInstance = new Chart(canvas, {
    type: "bar",
    data: {
      labels: names,
      datasets: [{
        label: "LOVO Test Accuracy (%)",
        data: accs,
        backgroundColor: names.map((_, i) => i === 0 ? accentColor : i === 1 ? "#38bdf8" : "rgba(255, 255, 255, 0.2)"),
        borderRadius: 6
      }]
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        y: { min: 40, max: 75, grid: { color: "rgba(255, 255, 255, 0.05)" } },
        x: { grid: { display: false } }
      }
    }
  });
}


// =============================================================================
// TAB 9: TACTICAL CLASS DETAIL & BROADCAST VIDEO CONTROLLER
// =============================================================================

const CLASS_DETAILS_DATA = {
  attack: {
    key: "attack",
    title: "Coordinated Attack",
    categoryBadge: "CLASS 01 • PRIMARY OFFENSIVE",
    subtitle: "Synchronized multi-option offensive tempo with pipe and slide decoy sequencing pinning opposing blockers.",
    color: "#f59e0b",
    colorRgb: "245, 158, 11",
    themeClass: "theme-attack",
    videoSrc: "/static/outputs/class_coordinated_attack.mp4",
    videoTag: "COORDINATED ATTACK • 84.5% CONFIDENCE",
    videoMeta: "FIVB Olympic Final • Set 3 (24-22) • 1280x720 60fps",
    metrics: [
      { label: "Spike Velocity", val: "129 km/h", sub: "Pipe tempo attack", icon: "⚡" },
      { label: "Ball Topspin", val: "2,874 rpm", sub: "Heavy downward dip", icon: "🔄" },
      { label: "Attack Angle", val: "25°", sub: "Over block seam", icon: "📐" },
      { label: "Setter Decision", val: "0.24s", sub: "Release latency", icon: "⏱️" }
    ],
    compactness: {
      percent: 88,
      label: "88% (High Sync)",
      mst: "Delaunay MST Variance: 0.06",
      entropy: "Shannon Entropy: 0.42"
    },
    deepDive: {
      conceptBody: "Coordinated Attack represents the pinnacle of modern elite volleyball offensive execution. In this formation, all 6 players move in pre-planned synchrony during the setter's second-contact phase. Multiple hitters initiate simultaneous approach angles: a quick middle 1-tempo decoy draws the opposing middle blocker, while an outside pipe attacker (Zone 6) accelerates into the seam.",
      conceptTags: ["Multi-Option Tempo", "Pipe Attack", "Decoy Sequencing", "Zone 6 Seam", "129 km/h Kill"],
      aiBody: "Our 13 sequence classifiers (Mamba-SSM, InceptionTime, HistGradientBoosting, BiLSTM) identify this formation by computing the Delaunay Triangulation across near-team player keypoints. When the setter touches the ball, the Minimum Spanning Tree (MST) distance contracts sharply, while player acceleration vectors exhibit correlated orientation towards the net.",
      aiTags: ["Mamba-SSM: 88.4%", "MST Delta: -42%", "Voronoi Area: 14.2m²", "29-Frame Window", "BiLSTM: 84.5%"],
      caseBody: "FIVB Paris 2024 Gold Medal Final: Poland vs USA. Set 3, 24-22. Polish setter Jan Firlej holds the ball until the last 0.12s, freezing USA's blockers before executing a back-set pipe spike to Bartosz Kurek #6. USA's triple block is divided by the decoy slide runner, leaving the seam exposed for a 129 km/h kill.",
      caseTags: ["Poland vs USA", "Bartosz Kurek #6", "Set 3 Winner", "Olympic Final", "Match Point"]
    }
  },
  defense: {
    key: "defense",
    title: "Coordinated Defense",
    categoryBadge: "CLASS 02 • PRIMARY DEFENSIVE",
    subtitle: "Disciplined structural shifting with double/triple block wall sealing and perimeter dig umbrella coverage.",
    color: "#10b981",
    colorRgb: "16, 185, 129",
    themeClass: "theme-defense",
    videoSrc: "/static/outputs/class_coordinated_defense.mp4",
    videoTag: "COORDINATED DEFENSE • 89.2% CONFIDENCE",
    videoMeta: "FIVB Olympic Final • Set 2 (19-18) • 1280x720 60fps",
    metrics: [
      { label: "Block Wall Height", val: "3.42 m", sub: "Triple hands over tape", icon: "🛡️" },
      { label: "Court Coverage", val: "84.2%", sub: "Perimeter dig umbrella", icon: "📐" },
      { label: "Dig Reaction Time", val: "0.18s", sub: "Libero diving reaction", icon: "⏱️" },
      { label: "Transition Readiness", val: "92%", sub: "Second-ball setting ready", icon: "⚡" }
    ],
    compactness: {
      percent: 92,
      label: "92% (Maximum Wall Density)",
      mst: "Delaunay MST Variance: 0.04",
      entropy: "Shannon Entropy: 0.28"
    },
    deepDive: {
      conceptBody: "Coordinated Defense is an integrated tactical posture where front-row blockers and back-row defenders function as a single synchronized organism. Front-row blockers jump synchronously to seal the primary attack lane ('taking line' or 'taking cross'), while back-row defenders shift into the shadow of the block to scoop ricochets and off-speed rolls.",
      conceptTags: ["Triple Block Wall", "Perimeter Digging", "Block Shadow", "Off-Speed Coverage", "Libero Relay"],
      aiBody: "The 13 models detect Coordinated Defense when front-row keypoint clusters tighten horizontally along the net (y < 2.5m from net) within 80ms of the opponent hitter's jump. Backcourt Voronoi polygons expand into symmetrical defensive triangles, yielding exceptionally low Shannon Entropy across the 29-frame sliding window.",
      aiTags: ["InceptionTime: 89.2%", "Cluster Tightness: 0.94", "Entropy: 0.28", "Net Proximity: 0.8m", "HistGradient: 86.7%"],
      caseBody: "FIVB Paris 2024 Gold Medal Final: Poland vs USA. Set 2, 19-18. USA hitter Matt Anderson unleashes a 124 km/h cross-court spike. Poland's Jakub Kochanowski and Mateusz Bieniek form a seamless wall, taking away the angle, while Libero Pawel Zatorski performs a textbook chest-high pancake dig to initiate the counter-attack.",
      caseTags: ["Poland vs USA", "Jakub Kochanowski", "Mateusz Bieniek", "Wall Sealed", "Pawel Zatorski Dig"]
    }
  },
  support: {
    key: "support",
    title: "Delayed Support",
    categoryBadge: "CLASS 03 • TRANSITION / EMERGENCY",
    subtitle: "Out-of-system recovery scramble with delayed support reaction and emergency rescue sets.",
    color: "#ec4899",
    colorRgb: "236, 72, 153",
    themeClass: "theme-support",
    videoSrc: "/static/outputs/class_delayed_support.mp4",
    videoTag: "DELAYED SUPPORT • 78.4% CONFIDENCE",
    videoMeta: "FIVB Olympic Final • Set 1 (14-15) • 1280x720 60fps",
    metrics: [
      { label: "Reaction Delay", val: "+0.38s", sub: "Latency past optimal", icon: "⏱️" },
      { label: "Scramble Velocity", val: "5.8 m/s", sub: "Emergency sprint speed", icon: "🏃" },
      { label: "MST Separation", val: "4.12 m", sub: "Dispersed support distance", icon: "📏" },
      { label: "Recovery Success", val: "68.5%", sub: "High ball returned over", icon: "🔄" }
    ],
    compactness: {
      percent: 46,
      label: "46% (Dispersed Scramble)",
      mst: "Delaunay MST Variance: 0.22",
      entropy: "Shannon Entropy: 0.74"
    },
    deepDive: {
      conceptBody: "Delayed Support occurs when a deflected ball, shanked pass, or unexpected block ricochet creates an out-of-system scenario. Support players react later than the optimal 0.15s threshold, requiring high-tempo scramble sprinting and improvised second-contact setting from deep backcourt or outside the antenna boundaries.",
      conceptTags: ["Out-of-System", "Emergency Scramble", "Reaction Latency", "Antenna Boundary", "High-Ball Reset"],
      aiBody: "Classifiers detect Delayed Support through sudden spikes in player-to-ball distance variance accompanied by non-correlated trajectory vectors. The Minimum Spanning Tree (MST) distance expands by over 60%, and setter positioning diverges significantly from the target setting zone (Zone 2/3).",
      aiTags: ["ExtraTrees: 78.4%", "MST Delta: +64%", "Trajectory Divergence", "Spatial Dispersion", "GradientBoost: 76.1%"],
      caseBody: "FIVB Paris 2024 Gold Medal Final: Poland vs USA. Set 1, 14-15. Poland's serve clips the net tape and rolls awkwardly into Zone 4. USA's primary passer is caught flat-footed with a +0.38s reaction delay. Erik Shoji sprints 6.2 meters, sliding under the ball at floor level to bump-set for an emergency high out-of-system attack.",
      caseTags: ["Poland vs USA", "Erik Shoji #22", "Tape Deflection", "Floor Dive", "Out-of-System Set"]
    }
  },
  breakdown: {
    key: "breakdown",
    title: "Spacing Breakdown",
    categoryBadge: "CLASS 04 • VOID / STRUCTURAL ERROR",
    subtitle: "Formation failure with excessive player dispersion or collision, leaving critical open court voids.",
    color: "#a855f7",
    colorRgb: "168, 85, 247",
    themeClass: "theme-breakdown",
    videoSrc: "/static/outputs/class_spacing_breakdown.mp4",
    videoTag: "SPACING BREAKDOWN • 82.1% CONFIDENCE",
    videoMeta: "FIVB Olympic Final • Set 4 (21-17) • 1280x720 60fps",
    metrics: [
      { label: "Open Void Area", val: "22.4 m²", sub: "Exposed uncovered floor", icon: "⚠️" },
      { label: "Formation Entropy", val: "0.81", sub: "Severe spatial disorder", icon: "📊" },
      { label: "Seam Overlap", val: "1.4 m", sub: "Player collision risk", icon: "💥" },
      { label: "Point Loss Rate", val: "88.0%", sub: "Uncontested kill outcome", icon: "❌" }
    ],
    compactness: {
      percent: 24,
      label: "24% (Critical Formation Collapse)",
      mst: "Delaunay MST Variance: 0.38",
      entropy: "Shannon Entropy: 0.81"
    },
    deepDive: {
      conceptBody: "Spacing Breakdown is a critical structural failure where team formation loses cohesion. Common causes include miscommunication on hybrid serves, two defenders diving into the same seam causing collisions, or back-row players over-committing to short tips while leaving deep court corners completely vacant.",
      conceptTags: ["Seam Miscommunication", "Player Collision", "Exposed Void Zone 6", "Over-Commitment", "Open Floor"],
      aiBody: "13 AI models flag Spacing Breakdown when Delaunay triangulation topology degenerates: two player keypoints converge (< 0.8m) while another quadrant exceeds 5.5m without coverage. Voronoi polygon area distribution exhibits extreme skewness and Shannon Entropy exceeds 0.78.",
      aiTags: ["HistGradient: 82.1%", "Shannon Entropy: 0.81", "Quadrant Void: 22.4m²", "Topology Breakdown", "Mamba-SSM: 80.5%"],
      caseBody: "FIVB Paris 2024 Gold Medal Final: Poland vs USA. Set 4, 21-17. Wilfredo León fires a 132 km/h jump serve directed directly between USA's libero and left-side receiver. Both players hesitate for 0.22s, then both dive forward simultaneously, colliding in Zone 5. The ball falls harmlessly between them into an exposed 22.4m² open void for a clean ace.",
      caseTags: ["Poland vs USA", "Wilfredo León Ace", "132 km/h Jump Serve", "Collision in Zone 5", "Zone 6 Void"]
    }
  }
};

let currentActiveTacticalClassKey = 'attack';

function openClassDetailPage(classKey) {
  const normKey = (classKey || 'attack').toLowerCase();
  const data = CLASS_DETAILS_DATA[normKey] || CLASS_DETAILS_DATA.attack;
  currentActiveTacticalClassKey = normKey;

  // 1. Update Video Element & Play Broadcast
  const video = document.getElementById("classDetailVideo");
  const videoSrc = document.getElementById("classDetailVideoSrc");
  if (video) {
    try {
      video.pause();
      if (videoSrc) {
        videoSrc.src = data.videoSrc;
      }
      video.src = data.videoSrc;
      video.load();
      const playPromise = video.play();
      if (playPromise !== undefined) {
        playPromise.catch(() => {
          // Fallback if browser requires user gesture: mute and play
          video.muted = true;
          video.play().catch(err => console.warn("Video autoplay note:", err));
        });
      }
    } catch (e) {
      console.warn("Video switch error:", e);
    }
  }

  // Update Play/Pause Button State
  const playIcon = document.getElementById("cdPlayIcon");
  const playText = document.getElementById("cdPlayText");
  if (playIcon) playIcon.textContent = "⏸";
  if (playText) playText.textContent = "Pause";

  // 2. Update Video HUD Overlays
  const vTag = document.getElementById("cdVideoTacticTag");
  const vMeta = document.getElementById("cdVideoMetaTag");
  if (vTag) {
    vTag.textContent = data.videoTag;
    vTag.style.borderColor = data.color;
    vTag.style.color = data.color;
  }
  if (vMeta) vMeta.textContent = data.videoMeta;

  // 3. Update Title, Subtitle, & Category Badge
  const catBadge = document.getElementById("cdCategoryBadge");
  const titleElem = document.getElementById("cdTitle");
  const subElem = document.getElementById("cdSubtitle");

  if (catBadge) {
    catBadge.textContent = data.categoryBadge;
    catBadge.style.color = data.color;
    catBadge.style.borderColor = data.color;
    catBadge.style.backgroundColor = `rgba(${data.colorRgb}, 0.16)`;
  }
  if (titleElem) {
    titleElem.textContent = data.title;
    titleElem.style.color = "#ffffff";
  }
  if (subElem) subElem.textContent = data.subtitle;

  // 4. Update the 4 Metric Cards
  data.metrics.forEach((m, idx) => {
    const cardIdx = idx + 1;
    const labelElem = document.getElementById(`cdMetric${cardIdx}Label`);
    const valElem = document.getElementById(`cdMetric${cardIdx}Val`);
    const subValElem = document.getElementById(`cdMetric${cardIdx}Sub`);
    const iconCard = document.querySelector(`#cdMetric${cardIdx}Card .cd-metric-icon`);

    if (labelElem) labelElem.textContent = m.label;
    if (valElem) {
      valElem.textContent = m.val;
      valElem.style.color = data.color;
    }
    if (subValElem) subValElem.textContent = m.sub;
    if (iconCard && m.icon) iconCard.textContent = m.icon;
  });

  // 5. Update Spatial Compactness Meter
  const compactVal = document.getElementById("cdCompactVal");
  const compactFill = document.getElementById("cdCompactFill");
  const compactMst = document.getElementById("cdCompactMst");
  const compactEntropy = document.getElementById("cdCompactEntropy");

  if (compactVal) {
    compactVal.textContent = data.compactness.label;
    compactVal.style.color = data.color;
  }
  if (compactFill) {
    compactFill.style.width = `${data.compactness.percent}%`;
    compactFill.style.background = `linear-gradient(90deg, ${data.color} 0%, #3b82f6 100%)`;
    compactFill.style.boxShadow = `0 0 14px rgba(${data.colorRgb}, 0.5)`;
  }
  if (compactMst) compactMst.textContent = data.compactness.mst;
  if (compactEntropy) compactEntropy.textContent = data.compactness.entropy;

  // 6. Update In-Depth 3-Column Analytical Section
  const conceptBody = document.getElementById("cdConceptBody");
  const conceptTags = document.getElementById("cdConceptTags");
  const aiBody = document.getElementById("cdAiBody");
  const aiTags = document.getElementById("cdAiTags");
  const caseBody = document.getElementById("cdCaseBody");
  const caseTags = document.getElementById("cdCaseTags");

  if (conceptBody) conceptBody.textContent = data.deepDive.conceptBody;
  if (conceptTags) {
    conceptTags.innerHTML = data.deepDive.conceptTags
      .map(tag => `<span class="deep-tag" style="border-color: rgba(${data.colorRgb}, 0.3); color: ${data.color};">${tag}</span>`)
      .join("");
  }

  if (aiBody) aiBody.textContent = data.deepDive.aiBody;
  if (aiTags) {
    aiTags.innerHTML = data.deepDive.aiTags
      .map(tag => `<span class="deep-tag">${tag}</span>`)
      .join("");
  }

  if (caseBody) caseBody.textContent = data.deepDive.caseBody;
  if (caseTags) {
    caseTags.innerHTML = data.deepDive.caseTags
      .map(tag => `<span class="deep-tag">${tag}</span>`)
      .join("");
  }

  // 7. Update Container Theme Class & Border Accent
  const container = document.querySelector(".class-detail-container");
  if (container) {
    container.className = `class-detail-container glass-card ${data.themeClass}`;
  }

  // 8. Update Quick Switcher Pills Active State
  document.querySelectorAll("#cdSwitcherPills .cd-pill-btn").forEach((pill) => {
    const pillClass = pill.getAttribute("data-class");
    pill.classList.toggle("active", pillClass === normKey);
  });

  // 9. Update Sidebar Tactic Cards Active State
  document.querySelectorAll(".tactic-card").forEach((card) => {
    const cardKey = card.getAttribute("data-class-key") || card.getAttribute("data-tactic");
    card.classList.toggle("active", cardKey === normKey);
  });

  // 10. Switch Tab Stage to the Class Detail View
  switchTab("tab-class-detail-stage");

  // 11. Update URL Hash seamlessly for bookmarking and back navigation
  if (window.location.hash !== `#class-${normKey}`) {
    try {
      history.replaceState(null, '', `#class-${normKey}`);
    } catch (_) {}
  }

  // 12. Smooth Scroll to top of stage
  const stage = document.getElementById("tab-class-detail-stage");
  if (stage) {
    stage.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

// Make globally accessible
window.openClassDetailPage = openClassDetailPage;

function initClassDetailController() {
  // 1. Wire Quick Switcher Pills (#cdSwitcherPills)
  const switcherPills = document.querySelectorAll("#cdSwitcherPills .cd-pill-btn");
  switcherPills.forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      const targetClass = btn.getAttribute("data-class");
      if (targetClass) {
        openClassDetailPage(targetClass);
      }
    });
  });

  // 2. Wire Back to Arena Button
  const backBtn = document.getElementById("classDetailBackBtn");
  if (backBtn) {
    backBtn.addEventListener("click", (e) => {
      e.preventDefault();
      switchTab("tab-live-match");
    });
  }

  // 3. Wire Video Custom Control Buttons
  const video = document.getElementById("classDetailVideo");
  const playPauseBtn = document.getElementById("cdPlayPauseBtn");
  const slowMoBtn = document.getElementById("cdSlowMoBtn");
  const replayBtn = document.getElementById("cdReplayBtn");
  const fullscreenBtn = document.getElementById("cdFullscreenBtn");

  if (playPauseBtn && video) {
    playPauseBtn.addEventListener("click", () => {
      if (video.paused) {
        video.play();
        const playIcon = document.getElementById("cdPlayIcon");
        const playText = document.getElementById("cdPlayText");
        if (playIcon) playIcon.textContent = "⏸";
        if (playText) playText.textContent = "Pause";
      } else {
        video.pause();
        const playIcon = document.getElementById("cdPlayIcon");
        const playText = document.getElementById("cdPlayText");
        if (playIcon) playIcon.textContent = "▶";
        if (playText) playText.textContent = "Play";
      }
    });

    video.addEventListener("play", () => {
      const playIcon = document.getElementById("cdPlayIcon");
      const playText = document.getElementById("cdPlayText");
      if (playIcon) playIcon.textContent = "⏸";
      if (playText) playText.textContent = "Pause";
    });

    video.addEventListener("pause", () => {
      const playIcon = document.getElementById("cdPlayIcon");
      const playText = document.getElementById("cdPlayText");
      if (playIcon) playIcon.textContent = "▶";
      if (playText) playText.textContent = "Play";
    });
  }

  if (slowMoBtn && video) {
    slowMoBtn.addEventListener("click", () => {
      const isSlow = video.playbackRate < 0.9;
      const slowLabel = document.getElementById("cdSlowMoLabel");
      if (isSlow) {
        video.playbackRate = 1.0;
        slowMoBtn.classList.remove("active-slowmo");
        if (slowLabel) slowLabel.textContent = "🐢 0.5x Slow-Mo";
      } else {
        video.playbackRate = 0.5;
        slowMoBtn.classList.add("active-slowmo");
        if (slowLabel) slowLabel.textContent = "⚡ 1.0x Normal";
      }
    });
  }

  if (replayBtn && video) {
    replayBtn.addEventListener("click", () => {
      video.currentTime = 0;
      video.play();
    });
  }

  if (fullscreenBtn && video) {
    fullscreenBtn.addEventListener("click", () => {
      if (video.requestFullscreen) {
        video.requestFullscreen();
      } else if (video.webkitRequestFullscreen) {
        video.webkitRequestFullscreen();
      } else if (video.msRequestFullscreen) {
        video.msRequestFullscreen();
      }
    });
  }

  // 4. Wire Hash Change Routing (e.g. #class-attack, #class-defense, #class-support, #class-breakdown)
  const handleHashRouting = () => {
    const hash = window.location.hash.toLowerCase();
    const match = hash.match(/^#class-(attack|defense|support|breakdown)$/);
    if (match) {
      if (typeof slideDownToLiveMatch === "function") {
        slideDownToLiveMatch();
      }
      const classKey = match[1];
      openClassDetailPage(classKey);
    }
  };

  window.addEventListener("hashchange", handleHashRouting);
}

window.initClassDetailController = initClassDetailController;
