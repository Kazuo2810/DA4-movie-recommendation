(() => {
 "use strict";

 const themeKey = "cinematch-display";
 const root = document.documentElement;

 try {
  root.dataset.theme = localStorage.getItem(themeKey) === "dark" ? "dark" : "light";
 } catch {
  root.dataset.theme = "light";
 }

 document.addEventListener("DOMContentLoaded", () => {
  const choices = document.querySelectorAll("[data-theme-choice]");
  function updateTheme(theme) {
   root.dataset.theme = theme;
   for (const choice of choices) {
    choice.setAttribute("aria-pressed", String(choice.dataset.themeChoice === theme));
   }
  }

  updateTheme(root.dataset.theme);
  for (const choice of choices) {
   choice.addEventListener("click", () => {
    const theme = choice.dataset.themeChoice;
    updateTheme(theme);
    try {
     localStorage.setItem(themeKey, theme);
    } catch {
     // The selected theme remains active for this page.
    }
   });
  }
 });
})();
