import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono, Instrument_Serif, Newsreader } from "next/font/google";
import { AppShell } from "@/components/AppShell";
import { LiveProvider, ToastProvider } from "@/lib/live";
import "./globals.css";

const sans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const mono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });
const display = Instrument_Serif({
  variable: "--font-display",
  subsets: ["latin"],
  weight: "400",
  style: ["normal", "italic"],
});
const read = Newsreader({
  variable: "--font-read",
  subsets: ["latin"],
  style: ["normal", "italic"],
  axes: ["opsz"],
});

export const metadata: Metadata = {
  title: { default: "whisper+", template: "%s · whisper+" },
  description:
    "Private, accurate transcription with speaker labels, your own vocabulary and a review desk that hears every correction.",
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f3efe6" },
    { media: "(prefers-color-scheme: dark)", color: "#0f0e0b" },
  ],
};

// Set the theme before first paint, so a dark-mode user never sees a flash.
const themeScript = `(function(){try{var t=localStorage.getItem("wp-theme");if(!t){t=matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"}document.documentElement.dataset.theme=t}catch(e){}})()`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${sans.variable} ${mono.variable} ${display.variable} ${read.variable} h-full`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body className="grain min-h-full bg-paper text-ink">
        <ToastProvider>
          <LiveProvider>
            <AppShell>{children}</AppShell>
          </LiveProvider>
        </ToastProvider>
      </body>
    </html>
  );
}
