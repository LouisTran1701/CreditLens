// Set this in the Vercel project only after validating the Render deployment.
const origin = new URL(process.env.RENDER_API_ORIGIN ?? "");
if (
  origin.protocol !== "https:" ||
  !origin.hostname.endsWith(".onrender.com") ||
  origin.href !== origin.origin + "/"
) {
  throw new Error("Set RENDER_API_ORIGIN to the HTTPS origin of the Render service.");
}

export const config = {
  framework: "vite",
  rewrites: [
    { source: "/api/:path*", destination: `${origin.origin}/api/:path*` },
    ...["simulator", "what-if", "batch", "insights"].map((route) => ({
      source: `/${route}`,
      destination: "/index.html",
    })),
  ],
  git: { deploymentEnabled: false },
};
