import type { NextConfig } from "next";

const api = process.env.API_URL ?? "http://127.0.0.1:8060";

const nextConfig: NextConfig = {
  output: "standalone",
  devIndicators: false,
  rewrites: async () => [{ source: "/api/:path*", destination: `${api}/api/:path*` }],
  turbopack: {
    rules: {
      "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" },
    },
  },
};

export default nextConfig;
