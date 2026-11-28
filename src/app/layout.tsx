import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VolleyTactix AI - Olympic Volleyball Tactical Intelligence",
  description:
    "Next-Generation Volleyball Tactical Intelligence. Whole-team 6-player spatial tracking, ball velocity & spin HUD, 9m court heatmaps, and 13 deep-learning sequence classifiers.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="bg-[#070b14] text-white min-h-screen antialiased selection:bg-[#ccff00] selection:text-black">
        {children}
      </body>
    </html>
  );
}

