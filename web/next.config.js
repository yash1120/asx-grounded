const { PHASE_DEVELOPMENT_SERVER, PHASE_PRODUCTION_BUILD } = require("next/constants");

/**
 * The browser calls the API directly at NEXT_PUBLIC_API_BASE, so the API's per-IP
 * rate limit sees each visitor. Proxying through this app's server would make every
 * visitor share one address and one allowance. The API must list this site's origin
 * in ALLOWED_ORIGINS.
 *
 * Production is a static export: there is no Next.js server.
 *
 * @returns {import('next').NextConfig}
 */
module.exports = (phase) => {
  const base = {
    images: { unoptimized: true },
    // Both stop `next dev` from writing an AGENTS.md file into web/.
    agentRules: false,
    experimental: { agentUpgrade: false },
  };

  if (phase === PHASE_DEVELOPMENT_SERVER) {
    // Without NEXT_PUBLIC_API_BASE, `next dev` forwards /api/* to a local API.
    return {
      ...base,
      async rewrites() {
        return [{ source: "/api/:path*", destination: "http://localhost:8000/:path*" }];
      },
    };
  }

  if (phase === PHASE_PRODUCTION_BUILD && !process.env.NEXT_PUBLIC_API_BASE) {
    const message = "NEXT_PUBLIC_API_BASE is not set: the built site will not be able to reach the API.";
    if (process.env.VERCEL) throw new Error(message);
    console.warn(message);
  }
  return { ...base, output: "export" };
};
