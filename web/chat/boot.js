// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/boot.js"
// ============================================================================
// Starts the page. Kept out of the HTML so a strict Content-Security-Policy can forbid inline
// scripts.
import { init } from "./chat.js";

try {
  init(document);
} catch (e) {
  const error = document.getElementById("error");
  error.hidden = false;
  error.textContent = `The page could not start: ${e.message}`;
}
