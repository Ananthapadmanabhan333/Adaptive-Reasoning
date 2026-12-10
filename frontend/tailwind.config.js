/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        lab: {
          bg: "#0B0D12",
          surface: "#11151E",
          elevated: "#171C28",
          border: "#222A3A",
          borderSoft: "#1A202E",
          text: "#E6EAF2",
          muted: "#8C96AA",
          subtle: "#5D667A",
          blue: "#4F86F7",
          violet: "#8B7CF6",
          emerald: "#2BB673",
          amber: "#D99B26",
          rose: "#E05A6D",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};
