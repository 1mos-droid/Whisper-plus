import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // app/api/**/route.go: the Go side of the app (uploads, jobs, review).
  experimental: { goRoutes: true },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
