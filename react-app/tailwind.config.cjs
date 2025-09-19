/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./index.html","./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors:{
        bg:"#0d0f12",
        panel:"#161a20",
        border:"#232a34",
        text:"#e9eef5",
        muted:"#9aa4b2",
        primary:"#4e9cff",
        accent:"#60d394",
        warn:"#ffb020"
      }
    },
  },
  plugins: [],
}