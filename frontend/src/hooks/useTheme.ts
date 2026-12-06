import { useEffect, useState } from "react";

export function useTheme() {
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    const saved = localStorage.getItem("researchmate_theme");
    if (saved) return saved === "dark";
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
  });

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
      localStorage.setItem("researchmate_theme", "dark");
    } else {
      root.classList.remove("dark");
      localStorage.setItem("researchmate_theme", "light");
    }
  }, [darkMode]);

  return { darkMode, toggleTheme: () => setDarkMode((prev) => !prev) };
}
