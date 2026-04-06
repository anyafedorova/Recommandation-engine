/* main.js — Page 1: Recommendations */

const TIER_LABELS = {
  1: "High reliability",
  2: "High reliability",
  3: "Medium reliability",
  4: "Low reliability",
  5: "Very low reliability",
};

/* ── Health polling ─────────────────────────────────────────────────── */
async function waitForReady() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.cache_loaded) {
      document.getElementById("loadingOverlay").classList.add("hidden");
      loadUsers();
    } else if (data.status === "error") {
      document.querySelector(".pr-loading-overlay__text").textContent =
        "Engine error: " + (data.error || "unknown");
    } else {
      setTimeout(waitForReady, 2000);
    }
  } catch {
    setTimeout(waitForReady, 3000);
  }
}

/* ── Searchable combobox ─────────────────────────────────────────────── */
let allUsers = [];
let selectedUserId = "";
let focusedIndex = -1;

async function loadUsers() {
  const res = await fetch("/api/users");
  const data = await res.json();
  allUsers = data.users.map((u) => u.user_id);

  const input = document.getElementById("userInput");
  const dropdown = document.getElementById("userDropdown");
  input.disabled = false;

  function getFiltered() {
    // If input matches exactly the selected user ID (because it hasn't been cleared), 
    // we want to list everything, but we handle that by clearing on focus.
    const q = input.value.trim().toLowerCase();
    return q ? allUsers.filter((id) => id.toLowerCase().includes(q)) : allUsers;
  }

  function renderList(items) {
    focusedIndex = -1;
    if (items.length === 0) {
      dropdown.innerHTML = '<div class="pr-combobox__empty">No matches</div>';
    } else {
      dropdown.innerHTML = items
        .slice(0, 100) // limit DOM nodes for performance
        .map((id, i) => {
          const sel =
            id === selectedUserId ? " pr-combobox__item--selected" : "";
          return `<div class="pr-combobox__item${sel}" data-id="${escHtml(id)}" data-idx="${i}">${escHtml(id)}</div>`;
        })
        .join("");
    }
    dropdown.classList.add("open");
  }

  function closeDropdown() {
    dropdown.classList.remove("open");
    focusedIndex = -1;
  }

  function selectUser(userId) {
    selectedUserId = userId;
    input.value = userId;
    closeDropdown();
    onUserChange(userId);
  }

  input.addEventListener("input", () => renderList(getFiltered()));

  input.addEventListener("focus", () => {
    input.value = "";
    renderList(getFiltered());
  });

  input.addEventListener("blur", () => {
    // We delay slightly to allow mousedown on dropdown items to fire and call preventDefault
    setTimeout(() => {
      // Revert if no new user was confirmed and it's not focused
      if (document.activeElement !== input) {
        input.value = selectedUserId;
        closeDropdown();
      }
    }, 150);
  });

  input.addEventListener("keydown", (e) => {
    const items = dropdown.querySelectorAll(".pr-combobox__item");
    if (!dropdown.classList.contains("open") && e.key !== "Escape" && e.key !== "Enter" && e.key !== "Tab") {
      renderList(getFiltered());
    }
    if (e.key === "ArrowDown") {
      e.preventDefault();
      focusedIndex = Math.min(focusedIndex + 1, items.length - 1);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      focusedIndex = Math.max(focusedIndex - 1, 0);
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (focusedIndex >= 0 && items[focusedIndex]) {
        selectUser(items[focusedIndex].dataset.id);
      } else {
        const exact = allUsers.find(id => id.toLowerCase() === input.value.trim().toLowerCase());
        if (exact) {
          selectUser(exact);
        } else if (items.length > 0) {
          selectUser(items[0].dataset.id);
        } else {
          input.value = selectedUserId;
          closeDropdown();
        }
      }
      return;
    } else if (e.key === "Escape") {
      input.value = selectedUserId;
      closeDropdown();
      input.blur();
      return;
    }
    // Update focused class
    items.forEach((el, i) =>
      el.classList.toggle("pr-combobox__item--focused", i === focusedIndex)
    );
    if (items[focusedIndex])
      items[focusedIndex].scrollIntoView({ block: "nearest" });
  });

  dropdown.addEventListener("mousedown", (e) => {
    const item = e.target.closest(".pr-combobox__item");
    if (item) {
      e.preventDefault(); // Prevents blur
      selectUser(item.dataset.id);
    }
  });

  document.addEventListener("mousedown", (e) => {
    if (!document.getElementById("userCombobox").contains(e.target)) {
      input.value = selectedUserId;
      closeDropdown();
    }
  });
}

/* ── User selection handler ─────────────────────────────────────────── */
async function onUserChange(userId) {
  const badge = document.getElementById("ratingBadge");
  const mainContent = document.querySelector(".pr-main");

  if (!userId) {
    if (mainContent) mainContent.classList.add("pr-main--empty");
    badge.textContent = "— products rated";
    renderRatedPlaceholder();
    renderRecsPlaceholder();
    return;
  }

  if (mainContent) mainContent.classList.remove("pr-main--empty");

  badge.textContent = "Loading…";
  const res = await fetch(
    `/api/recommendations?user_id=${encodeURIComponent(userId)}`,
  );
  const data = await res.json();

  badge.textContent = `${data.rating_count} product${data.rating_count !== 1 ? "s" : ""} rated`;

  renderRatedItems(data.rated_items, data.in_cf_matrix, data.rating_count);
  renderRecommendations(data.recommendations, data.in_cf_matrix);
}

/* ── Render helpers ─────────────────────────────────────────────────── */
function starString(rating) {
  const full = Math.floor(rating);
  const half = rating - full >= 0.5 ? 1 : 0;
  const empty = 5 - full - half;
  return "★".repeat(full) + (half ? "½" : "") + "☆".repeat(empty);
}

function reliabilityLabel(tier) {
  return TIER_LABELS[tier] || "Unknown";
}

/* ── Render rated items ─────────────────────────────────────────────── */
function renderRatedPlaceholder() {
  document.getElementById("ratedList").innerHTML =
    '<div class="pr-placeholder">Select a customer to see their rated items</div>';
}

function renderRatedItems(items, inCF, ratingCount) {
  const container = document.getElementById("ratedList");

  if (!inCF || items.length === 0) {
    const msg =
      ratingCount > 0 && !inCF
        ? `This customer has rated ${ratingCount} product${ratingCount !== 1 ? "s" : ""}, but ${ratingCount === 1 ? "it doesn't" : "none"} appear in the recommendation model — products need at least 2 ratings from different customers to be included.`
        : "No rated items found in the recommendation matrix for this customer.";
    container.innerHTML = `<div class="pr-placeholder">${msg}</div>`;
    return;
  }

  const starsColorClass = (tier) =>
    tier <= 3 ? "pr-stars--white" : "pr-stars--dark";

  container.innerHTML = items
    .map((item) => {
      const tier = item.reliability_tier;
      const label = reliabilityLabel(tier);
      return `
      <div class="pr-card pr-card--tier-${tier}">
        <div class="pr-card__info">
          <div class="pr-card__name">${escHtml(item.product_name)}</div>
          <div class="pr-card__meta">${item.total_ratings.toLocaleString()} total ratings | ${label}</div>
        </div>
        <div class="pr-card__right">
          <span class="pr-stars ${starsColorClass(tier)}">${starString(item.rating)}</span>
          <span class="pr-card__rating">${item.rating.toFixed(1)}</span>
        </div>
      </div>`;
    })
    .join("");
}

/* ── Render recommendations ─────────────────────────────────────────── */
function renderRecsPlaceholder() {
  document.getElementById("recList").innerHTML =
    '<div class="pr-placeholder">Select a customer to see recommendations</div>';
}

function renderRecommendations(recs, inCF) {
  const container = document.getElementById("recList");
  let html = "";

  if (!inCF) {
    html += `<div class="pr-cold-start-notice">
      Showing popular items — not enough rating history for personalised recommendations.
    </div>`;
  }

  if (!recs || recs.length === 0) {
    container.innerHTML =
      html + '<div class="pr-placeholder">No recommendations available.</div>';
    return;
  }

  html += recs
    .map((rec) => {
      const cls =
        rec.confidence === "high" ? "pr-rec-card--high" : "pr-rec-card--lower";
      const sentPos = rec.sentiment_pct_positive;
      return `
      <div class="pr-rec-card ${cls}">
        <div class="pr-rec-card__top">
          <div class="pr-rec-card__rank-name">
            <span class="pr-rec-card__rank">${rec.rank}.</span>
            <span class="pr-rec-card__name">${escHtml(rec.product_name)}</span>
          </div>
          <span class="pr-rec-card__pred">Pred: ${rec.predicted_rating.toFixed(1)}★</span>
        </div>
        <div class="pr-sentiment-row">
          <div class="pr-sentiment-bar">
            <div class="pr-sentiment-bar__fill" style="width:${sentPos}%"></div>
          </div>
          <span class="pr-sentiment-label">${sentPos}% positive</span>
        </div>
      </div>`;
    })
    .join("");

  container.innerHTML = html;
}

/* ── Utility ────────────────────────────────────────────────────────── */
function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* ── Boot ───────────────────────────────────────────────────────────── */
waitForReady();
