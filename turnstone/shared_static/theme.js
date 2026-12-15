/* Shared theme toggle — turnstone design system
   Hook: window.onThemeChange(nextTheme) called after toggle */

function toggleTheme() {
  var next = document.documentElement.dataset.theme === "light" ? "" : "light";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("turnstone_interface.theme", next || "dark");
  if (typeof window.onThemeChange === "function") window.onThemeChange(next);
}

/* Shared timestamp-visibility toggle — turnstone design system
   Reads the persisted interface.show_timestamps setting from localStorage.
   Hook: window.onTimestampsChange(nextValue) called after toggle. */

function toggleTimestamps() {
  var next = !window.__turnstoneShowTimestamps();
  localStorage.setItem("turnstone_interface.show_timestamps", next ? "true" : "false");
  if (typeof window.onTimestampsChange === "function") window.onTimestampsChange(next);
}

function __turnstoneShowTimestamps() {
  var stored = localStorage.getItem("turnstone_interface.show_timestamps");
  if (stored === null) return true; // default on
  return stored === "true";
}

window.__turnstoneShowTimestamps = __turnstoneShowTimestamps;
window.toggleTimestamps = toggleTimestamps;

(function initTheme() {
  // Check both keys for backwards compatibility (old key: "turnstone-theme")
  var stored =
    localStorage.getItem("turnstone_interface.theme") ||
    localStorage.getItem("turnstone-theme");
  if (stored === "light") {
    document.documentElement.dataset.theme = "light";
  } else if (
    !stored &&
    window.matchMedia &&
    window.matchMedia("(prefers-color-scheme: light)").matches
  ) {
    document.documentElement.dataset.theme = "light";
  }
})();
