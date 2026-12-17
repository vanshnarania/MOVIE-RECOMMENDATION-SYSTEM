const state = {
  mode: "title",
  catalog: [],
  autocompleteTimer: null,
};

const els = {
  tabs: document.querySelectorAll(".tab-btn"),
  form: document.getElementById("search-form"),
  input: document.getElementById("search-input"),
  submitBtn: document.getElementById("submit-btn"),
  autocompleteList: document.getElementById("autocomplete-list"),
  quickPicks: document.getElementById("quick-picks"),
  genreSelect: document.getElementById("genre-select"),
  minRating: document.getElementById("min-rating"),
  minRatingVal: document.getElementById("min-rating-val"),
  hybridField: document.getElementById("hybrid-field"),
  hybridWeight: document.getElementById("hybrid-weight"),
  hybridVal: document.getElementById("hybrid-val"),
  topNField: document.getElementById("topn-field"),
  topN: document.getElementById("top-n"),
  sortField: document.getElementById("sort-field"),
  sortBy: document.getElementById("sort-by"),
  statusBanner: document.getElementById("status-banner"),
  sourceSection: document.getElementById("source-section"),
  resultsHeading: document.getElementById("results-heading"),
  resultsCount: document.getElementById("results-count"),
  resultsGrid: document.getElementById("results-grid"),
};

function setStatus(message, isError = false) {
  if (!message) {
    els.statusBanner.classList.add("hidden");
    els.statusBanner.textContent = "";
    return;
  }
  els.statusBanner.textContent = message;
  els.statusBanner.classList.toggle("error", isError);
  els.statusBanner.classList.remove("hidden");
}

function createEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

function renderMovieCard(movie, { isSource = false, showMatch = true } = {}) {
  const card = createEl("article", isSource ? "source-card" : "movie-card");

  const top = createEl("div", "card-top");
  const titleWrap = createEl("div");
  const h3 = createEl("h3", "card-title", `${movie.title} `);
  const year = createEl("span", "year-tag", `(${movie.year})`);
  h3.appendChild(year);
  titleWrap.appendChild(h3);

  const badges = createEl("div", "score-badges");
  badges.appendChild(createEl("span", "rating-pill", `★ ${movie.vote_average.toFixed(1)}`));
  if (showMatch && typeof movie.match_percent === "number") {
    badges.appendChild(createEl("span", "match-pill", `${movie.match_percent.toFixed(0)}% match`));
  }

  top.append(titleWrap, badges);
  card.appendChild(top);

  const genresRow = createEl("div", "genres-row");
  (movie.genres || []).forEach((g) => {
    genresRow.appendChild(createEl("span", "genre-tag", g));
  });
  card.appendChild(genresRow);

  card.appendChild(createEl("p", "overview", movie.overview));

  const credits = createEl("div", "credits");
  const directors = (movie.director || []).join(", ");
  const cast = (movie.cast || []).slice(0, 3).join(", ");
  credits.textContent = `Director: ${directors} · Cast: ${cast}`;
  card.appendChild(credits);

  if (Array.isArray(movie.reasons) && movie.reasons.length > 0) {
    const reasonsBox = createEl("div", "reasons-box", `Why it matches: ${movie.reasons.join(" · ")}`);
    card.appendChild(reasonsBox);
  }

  if (!isSource) {
    const actions = createEl("div", "card-actions");
    const simBtn = createEl("button", "similar-btn", "Find Similar");
    simBtn.type = "button";
    simBtn.addEventListener("click", () => {
      switchMode("title");
      els.input.value = movie.title;
      runAction();
    });
    actions.appendChild(simBtn);
    card.appendChild(actions);
  }

  return card;
}

function renderResults({ heading, movies, sourceMovie = null, showMatch = true }) {
  els.sourceSection.innerHTML = "";
  if (sourceMovie) {
    const label = createEl("div", "section-header");
    label.appendChild(createEl("h2", "", "Based On"));
    els.sourceSection.appendChild(label);
    els.sourceSection.appendChild(renderMovieCard(sourceMovie, { isSource: true, showMatch: false }));
    els.sourceSection.classList.remove("hidden");
  } else {
    els.sourceSection.classList.add("hidden");
  }

  els.resultsHeading.textContent = heading;
  els.resultsCount.textContent = `${movies.length} ${movies.length === 1 ? "movie" : "movies"}`;
  els.resultsGrid.innerHTML = "";

  if (movies.length === 0) {
    setStatus("No movies matched your current filters. Try lowering the minimum rating or clearing the genre filter.");
    return;
  }

  movies.forEach((m) => {
    els.resultsGrid.appendChild(renderMovieCard(m, { showMatch }));
  });
}

async function fetchJson(url) {
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "Request failed.");
  }
  return data;
}

async function runAction() {
  setStatus("");
  hideAutocomplete();

  const q = els.input.value.trim();
  const genre = els.genreSelect.value;
  const minRating = els.minRating.value;
  const hybridWeight = els.hybridWeight.value;
  const topN = els.topN.value;

  try {
    if (state.mode === "title") {
      if (!q) {
        setStatus("Enter a movie title or pick one of the suggestions above.", true);
        return;
      }
      const params = new URLSearchParams({
        title: q,
        top_n: topN,
        min_rating: minRating,
        hybrid_weight: hybridWeight,
      });
      if (genre) params.set("genre", genre);
      const data = await fetchJson(`/api/recommend?${params.toString()}`);
      renderResults({
        heading: `Movies Similar to "${data.source_movie.title}"`,
        movies: data.recommendations,
        sourceMovie: data.source_movie,
        showMatch: true,
      });
    } else if (state.mode === "query") {
      if (!q) {
        setStatus("Describe a plot, theme, mood, actor, or director (e.g. 'time loop sci-fi', 'Nolan space', 'dark mystery').", true);
        return;
      }
      const params = new URLSearchParams({
        q,
        top_n: topN,
        min_rating: minRating,
        hybrid_weight: hybridWeight,
      });
      if (genre) params.set("genre", genre);
      const data = await fetchJson(`/api/recommend/query?${params.toString()}`);
      if (!data.has_semantic_match) {
        setStatus("No direct keyword matches found; showing top-rated candidates for your filters instead.");
      }
      renderResults({
        heading: `Best Matches for "${data.query}"`,
        movies: data.recommendations,
        showMatch: true,
      });
    } else {
      const params = new URLSearchParams({
        q,
        min_rating: minRating,
        sort_by: els.sortBy.value,
      });
      if (genre) params.set("genre", genre);
      const data = await fetchJson(`/api/movies?${params.toString()}`);
      renderResults({
        heading: "Movie Catalog",
        movies: data.movies,
        showMatch: false,
      });
    }
  } catch (err) {
    els.sourceSection.classList.add("hidden");
    els.resultsGrid.innerHTML = "";
    els.resultsCount.textContent = "";
    setStatus(err.message, true);
  }
}

function switchMode(mode) {
  state.mode = mode;
  els.tabs.forEach((btn) => {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });

  const isBrowse = mode === "browse";
  els.hybridField.classList.toggle("hidden", isBrowse);
  els.topNField.classList.toggle("hidden", isBrowse);
  els.sortField.classList.toggle("hidden", !isBrowse);
  els.quickPicks.classList.toggle("hidden", mode !== "title");
  hideAutocomplete();

  if (mode === "title") {
    els.input.placeholder = "Enter a movie title (e.g. Inception, Parasite, Spirited Away)...";
    els.submitBtn.textContent = "Recommend";
  } else if (mode === "query") {
    els.input.placeholder = "Describe mood, themes, or keywords (e.g. 'mind-bending heist dreams' or 'animated spirits')...";
    els.submitBtn.textContent = "Find Matches";
  } else {
    els.input.placeholder = "Filter catalog by title, director, actor, or keyword (optional)...";
    els.submitBtn.textContent = "Filter Catalog";
    runAction();
  }
}

function hideAutocomplete() {
  els.autocompleteList.classList.add("hidden");
  els.autocompleteList.innerHTML = "";
}

function showAutocomplete(matches) {
  els.autocompleteList.innerHTML = "";
  if (matches.length === 0) {
    hideAutocomplete();
    return;
  }
  matches.slice(0, 7).forEach((movie) => {
    const li = createEl("li", "autocomplete-item");
    li.appendChild(createEl("span", "", movie.title));
    li.appendChild(createEl("span", "autocomplete-meta", `${movie.year} · ★ ${movie.vote_average.toFixed(1)}`));
    li.addEventListener("click", () => {
      els.input.value = movie.title;
      hideAutocomplete();
      runAction();
    });
    els.autocompleteList.appendChild(li);
  });
  els.autocompleteList.classList.remove("hidden");
}

async function init() {
  try {
    const data = await fetchJson("/api/movies");
    state.catalog = data.movies;
  } catch {
    state.catalog = [];
  }

  els.tabs.forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.mode));
  });

  els.quickPicks.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      els.input.value = chip.dataset.title;
      runAction();
    });
  });

  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    runAction();
  });

  els.minRating.addEventListener("input", () => {
    els.minRatingVal.textContent = Number(els.minRating.value).toFixed(1);
  });

  els.hybridWeight.addEventListener("input", () => {
    els.hybridVal.textContent = `${Math.round(Number(els.hybridWeight.value) * 100)}%`;
  });

  [els.genreSelect, els.minRating, els.hybridWeight, els.topN, els.sortBy].forEach((control) => {
    control.addEventListener("change", () => {
      if (state.mode === "browse" || els.input.value.trim()) {
        runAction();
      }
    });
  });

  els.input.addEventListener("input", () => {
    if (state.mode !== "title") return;
    const term = els.input.value.trim().toLowerCase();
    if (!term) {
      hideAutocomplete();
      return;
    }
    const matches = state.catalog.filter((m) => m.title.toLowerCase().includes(term));
    showAutocomplete(matches);
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".input-wrap")) {
      hideAutocomplete();
    }
  });

  // Load an initial recommendation showcase on startup
  els.input.value = "Inception";
  runAction();
}

init();
