/* BY_RAG_V2 — Unified Modern Workspace Controller */
(() => {
  const TOKEN_KEY = "by_rag_v2_token";
  const THEME_KEY = "by_rag_v2_theme";

  const state = {
    token: localStorage.getItem(TOKEN_KEY) || "",
    user: null,
    authMode: "login",
    queryMode: "auto",
    corpusStats: null,
    selectedFiles: [],
    ontology: null,
    kg: null,
    isSubgraph: false,
    jobPollTimer: null,
    searchDebounce: null,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  // --- Utilities -----------------------------------------------------------
  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdown(md) {
    const escaped = escapeHtml(md || "");
    let html = escaped.replace(/```([\s\S]*?)```/g, (_, code) => `<pre><code>${code.trim()}</code></pre>`);
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    const lines = html.split("\n");
    const out = [];
    let inList = false;
    for (const raw of lines) {
      const line = raw.trim();
      if (/^[-*•]\s+/.test(line) || /^\d+\.\s+/.test(line)) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push(`<li>${line.replace(/^(?:[-*•]|\d+\.)\s+/, "")}</li>`);
      } else {
        if (inList) { out.push("</ul>"); inList = false; }
        if (line.startsWith("### ")) out.push(`<h4>${line.slice(4)}</h4>`);
        else if (line.startsWith("## ")) out.push(`<h3>${line.slice(3)}</h3>`);
        else if (line) out.push(`<p>${line}</p>`);
      }
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  function toast(message, type = "ok") {
    const container = $("#toast-container");
    const el = document.createElement("div");
    el.className = `toast toast-${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      setTimeout(() => el.remove(), 220);
    }, 3200);
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function buildOntologyMaps(ont) {
    const colorMap = {};
    const typeLabelMap = {};
    const relLabelMap = {};
    (ont?.entity_types || []).forEach((e) => {
      colorMap[e.name] = e.color || "#38bdf8";
      colorMap[e.label] = e.color || "#38bdf8";
      typeLabelMap[e.name] = e.label || e.name;
    });
    (ont?.relation_types || []).forEach((r) => {
      relLabelMap[r.name] = r.label || r.name;
    });
    return { colorMap, typeLabelMap, relLabelMap };
  }

  async function apiFetch(path, options = {}) {
    const headers = new Headers(options.headers || {});
    if (state.token) headers.set("Authorization", `Bearer ${state.token}`);
    const resp = await fetch(path, { ...options, headers });
    if (resp.status === 401 && state.token && !path.includes("/api/auth/")) {
      logout("登录凭证已过期，请重新登录");
      throw new Error("Unauthorized");
    }
    const ct = resp.headers.get("content-type") || "";
    const data = ct.includes("application/json") ? await resp.json() : await resp.text();
    if (!resp.ok) {
      const detail = typeof data === "object" && data?.detail ? data.detail : String(data || resp.statusText);
      throw new Error(detail);
    }
    return data;
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
    if (state.kg) state.kg._needsDraw = true;
  }

  // --- Auth ----------------------------------------------------------------
  function showAuthScreen() {
    $("#app-shell").classList.add("hidden");
    $("#auth-screen").classList.remove("hidden");
    $("#auth-error").classList.add("hidden");
  }

  function showAppShell() {
    $("#auth-screen").classList.add("hidden");
    $("#app-shell").classList.remove("hidden");
  }

  function logout(msg) {
    state.token = "";
    state.user = null;
    localStorage.removeItem(TOKEN_KEY);
    if (state.jobPollTimer) { clearInterval(state.jobPollTimer); state.jobPollTimer = null; }
    showAuthScreen();
    if (msg) toast(msg, "err");
  }

  function updatePasswordHints() {
    const pw = $("#auth-password").value;
    const checks = { len: pw.length >= 8, upper: /[A-Z]/.test(pw), lower: /[a-z]/.test(pw), digit: /\d/.test(pw) };
    Object.entries(checks).forEach(([k, ok]) => {
      const el = $(`#password-rules span[data-rule="${k}"]`);
      if (el) el.classList.toggle("pass", ok);
    });
  }

  function bindAuth() {
    $$(".auth-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        $$(".auth-tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        state.authMode = tab.dataset.authMode;
        const isReg = state.authMode === "register";
        $("#tenant-name-field").classList.toggle("hidden", !isReg);
        $("#password-rules").classList.toggle("hidden", !isReg);
        $("#auth-submit .btn-label").textContent = isReg ? "创建租户并进入" : "继续";
        $("#auth-error").classList.add("hidden");
        if (isReg) updatePasswordHints();
      });
    });

    $("#auth-password").addEventListener("input", updatePasswordHints);

    $("#auth-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const username = $("#auth-username").value.trim();
      const password = $("#auth-password").value;
      const tenantName = $("#auth-tenant-name").value.trim();
      const errBox = $("#auth-error");
      const btn = $("#auth-submit");
      errBox.classList.add("hidden");
      btn.disabled = true;

      try {
        if (state.authMode === "register") {
          await apiFetch("/api/auth/register", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ username, password, tenant_name: tenantName || undefined }),
          });
        }
        const form = new URLSearchParams();
        form.set("username", username);
        form.set("password", password);
        const tok = await apiFetch("/api/auth/token", {
          method: "POST",
          headers: { "Content-Type": "application/x-www-form-urlencoded" },
          body: form.toString(),
        });
        state.token = tok.access_token;
        localStorage.setItem(TOKEN_KEY, state.token);
        await bootstrapSession();
      } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("hidden");
      } finally {
        btn.disabled = false;
      }
    });
  }

  async function bootstrapSession() {
    if (!state.token) { showAuthScreen(); return; }
    try {
      state.user = await apiFetch("/api/me");
      $("#user-name").textContent = state.user.username;
      $("#user-avatar").textContent = state.user.username.slice(0, 1).toUpperCase();
      $("#user-tenant").textContent = state.user.tenant_id.slice(0, 10);
      showAppShell();
      await refreshCorpusStats();
      loadSuggestedQuestions();
    } catch {
      logout();
    }
  }

  // --- Navigation ----------------------------------------------------------
  function switchView(viewName) {
    $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${viewName}`));
    if (viewName === "corpus") { refreshCorpusStats(); refreshJobs(); }
    if (viewName === "graph") { initGraphView(); }
    if (viewName === "system") { refreshClusterAndMetrics(); refreshTenantUsers(); }
  }

  function bindNavigation() {
    $$(".nav-item").forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));
    $$("[data-goto-view]").forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.gotoView)));
    $("#logout-btn").addEventListener("click", () => logout("已退出登录"));
    $("#theme-toggle").addEventListener("click", () => {
      applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
    });
    $("#copy-tenant-btn").addEventListener("click", async () => {
      if (!state.user) return;
      try { await navigator.clipboard.writeText(state.user.tenant_id); toast("已复制 Tenant ID"); }
      catch { toast(state.user.tenant_id); }
    });
  }

  // --- Chat / Streaming Q&A (Perplexity Citations Strip) -------------------
  function appendUserMessage(text) {
    $("#chat-empty-state").classList.add("hidden");
    const el = document.createElement("div");
    el.className = "msg msg-user";
    el.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
    $("#chat-messages").appendChild(el);
    $("#chat-messages").scrollTop = $("#chat-messages").scrollHeight;
  }

  function appendLoadingMessage() {
    const el = document.createElement("div");
    el.className = "msg msg-assistant";
    el.innerHTML = `<div class="msg-bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>`;
    $("#chat-messages").appendChild(el);
    $("#chat-messages").scrollTop = $("#chat-messages").scrollHeight;
    return el;
  }

  function mountCitations(container, data) {
    const sources = data.source_documents || [];
    const graphCtx = data.graph_context;
    const relQs = data.related_questions || [];
    const bar = container.querySelector(".citations-slot");
    if (!bar || (!sources.length && !graphCtx?.summary && !relQs.length)) return;

    const channelLabel = { question_vector: "Q2Q", document_vector: "Vec", bm25: "BM25" };
    const pills = sources.map((s, idx) => {
      const score = s.rerank_score != null ? ` · ${s.rerank_score.toFixed(2)}` : (s.rrf_score != null ? ` · RRF ${s.rrf_score.toFixed(3)}` : "");
      return `<button type="button" class="cite-pill" data-cite-idx="${idx}"><span class="cite-idx">[${idx + 1}]</span><span>${escapeHtml(s.source || s.id || "片段")}</span><span class="muted">${score}</span></button>`;
    });
    if (graphCtx && (graphCtx.entities?.length || graphCtx.relations?.length)) {
      pills.push(`<button type="button" class="cite-pill" data-cite-graph="1"><span class="cite-idx">[G]</span><span>${graphCtx.entities?.length || 0} 实体 · ${graphCtx.relations?.length || 0} 关系</span></button>`);
    }

    bar.innerHTML = `
      <div class="citations-bar">
        <div class="citations-pills">${pills.join("")}</div>
        <div class="cite-preview hidden"></div>
      </div>
    `;

    const preview = bar.querySelector(".cite-preview");
    bar.querySelectorAll("[data-cite-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const wasActive = btn.classList.contains("active");
        bar.querySelectorAll(".cite-pill").forEach((p) => p.classList.remove("active"));
        if (wasActive) { preview.classList.add("hidden"); return; }
        btn.classList.add("active");
        const s = sources[Number(btn.dataset.citeIdx)];
        const via = (s.matched_via || []).map((m) => channelLabel[m] || m).join(" / ");
        preview.textContent = `[来源: ${s.source || s.id}${via ? " · 通道: " + via : ""}]\n\n${s.text}`;
        preview.classList.remove("hidden");
      });
    });

    bar.querySelector("[data-cite-graph]")?.addEventListener("click", (ev) => {
      const btn = ev.currentTarget;
      const wasActive = btn.classList.contains("active");
      bar.querySelectorAll(".cite-pill").forEach((p) => p.classList.remove("active"));
      if (wasActive) { preview.classList.add("hidden"); return; }
      btn.classList.add("active");
      preview.textContent = graphCtx.summary || "";
      preview.classList.remove("hidden");
    });
  }

  function renderAssistantBubble(container, data) {
    const rd = data.routing_decision;
    const activeChannels = rd
      ? [rd.use_bm25 && "BM25", rd.use_rerank && "Rerank", rd.use_graph && "Graph"].filter(Boolean).join(" + ") || "Vector"
      : "";
    const gd = data.groundedness;
    const verdictLabel = (v) => ({
      grounded: "已核验", partial: "部分核验", insufficient: "资料不足",
      ungrounded: "与资料矛盾", unknown: "未核验",
    }[v] || "未核验");
    const groundBadge = gd
      ? `<span class="badge ${gd.verdict === "grounded" ? "badge-ok" : "badge-warn"}">${escapeHtml(verdictLabel(gd.verdict))} · ${Number(gd.checked_claims || 0)}/${Number(gd.total_claims || 0)}</span>`
      : "";
    const characters = Array.from(data.answer || "");
    const checks = (gd?.checks || []).map((check) => {
      const claim = characters.slice(check.start, check.end).join("").trim();
      const refs = [...new Set((check.evidence || []).map((e) => `[${e.ref}]`))].join(" ");
      const reason = {budget: "达到核验次数上限", service_error: "核验服务不可用", missing_evidence: "缺少对应资料"}[check.reason];
      return `<li><strong>${escapeHtml(verdictLabel(check.verdict))}</strong> ${escapeHtml(reason || refs)} · ${escapeHtml(claim)}</li>`;
    }).join("");

    container.innerHTML = `
      <div class="msg-bubble">
        <div class="msg-meta">
          <span class="badge badge-accent">Hybrid GraphRAG</span>
          ${activeChannels ? `<span class="badge">Route: ${escapeHtml(activeChannels)}</span>` : ""}
          ${data.graph_enhanced ? `<span class="badge badge-ok">KG Enhanced</span>` : ""}
          ${groundBadge}
          ${data.cache_hit ? `<span class="badge badge-ok">Cache Hit</span>` : ""}
          ${data.latency_ms != null ? `<span class="badge mono">${data.latency_ms} ms</span>` : ""}
          <button type="button" class="btn btn-ghost btn-sm copy-ans-btn" style="margin-left:auto;height:24px;">复制</button>
        </div>
        <div class="answer-body">${renderMarkdown(data.answer)}</div>
        <div class="citations-slot"></div>
        ${checks ? `<details class="ground-checks"><summary>查看逐条核验依据</summary><ol>${checks}</ol></details>` : ""}
      </div>
    `;
    mountCitations(container, data);
    container.querySelector(".copy-ans-btn")?.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(data.answer || ""); toast("已复制回答"); }
      catch { toast("复制失败", "err"); }
    });
    $("#chat-messages").scrollTop = $("#chat-messages").scrollHeight;
  }

  async function submitStreamingQuery(loadingEl, bodyObj) {
    const resp = await fetch("/api/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${state.token}` },
      body: JSON.stringify(bodyObj),
    });
    if (!resp.ok) {
      const txt = await resp.text();
      try {
        const parsed = JSON.parse(txt);
        throw new Error(parsed.detail || txt || resp.statusText);
      } catch (e) {
        if (e instanceof SyntaxError) throw new Error(txt || resp.statusText);
        throw e;
      }
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let metaData = { source_documents: [], related_questions: [], graph_context: null, graph_enhanced: false };
    let answerText = "";
    let initialized = false;
    let completed = false;

    const ensureLayout = () => {
      if (initialized) return;
      initialized = true;
      loadingEl.innerHTML = `
        <div class="msg-bubble">
          <div class="msg-meta">
            <span class="badge badge-accent">Streaming</span>
            ${metaData.graph_enhanced ? `<span class="badge badge-ok">KG Enhanced</span>` : ""}
          </div>
          <div class="answer-body" id="stream-answer-body"><div class="typing-dots"><span></span><span></span><span></span></div></div>
          <div class="citations-slot"></div>
        </div>
      `;
      mountCitations(loadingEl, metaData);
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const block of parts) {
        let evName = "message";
        let dataStr = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) evName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);

        if (evName === "meta") {
          metaData = payload;
          ensureLayout();
        } else if (evName === "delta") {
          ensureLayout();
          answerText += payload.content || "";
          const ansEl = loadingEl.querySelector("#stream-answer-body");
          if (ansEl) ansEl.innerHTML = renderMarkdown(answerText);
          $("#chat-messages").scrollTop = $("#chat-messages").scrollHeight;
        } else if (evName === "done") {
          completed = true;
          renderAssistantBubble(loadingEl, {
            ...metaData,
            answer: payload.answer || answerText,
            groundedness: payload.groundedness || null,
            latency_ms: payload.latency_ms,
          });
        } else if (evName === "error") {
          throw new Error(payload.detail || "Streaming error");
        }
      }
    }
    if (!completed) throw new Error("回答传输中断，请重新提问。");
  }

  function applyQueryMode(mode) {
    state.queryMode = mode;
    $$(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.qmode === mode));
    const summaryEl = $("#mode-summary-text");
    if (mode === "auto") {
      $("#opt-bm25").checked = false;
      $("#opt-graph").checked = false;
      $("#opt-rerank").checked = true;
      $("#opt-autoroute").checked = true;
      $("#opt-grounded").checked = true;
      $("#opt-stream").checked = true;
      $("#opt-topk").value = "5";
      summaryEl.textContent = "AI 自动路由检索通道、精排与忠实度核验";
    } else if (mode === "fast") {
      $("#opt-bm25").checked = false;
      $("#opt-graph").checked = false;
      $("#opt-rerank").checked = false;
      $("#opt-autoroute").checked = false;
      $("#opt-grounded").checked = false;
      $("#opt-stream").checked = false;
      $("#opt-topk").value = "3";
      summaryEl.textContent = "跳过精排与图谱，优先延迟与缓存命中";
    } else if (mode === "deep") {
      $("#opt-bm25").checked = Boolean(state.corpusStats?.bm25_available);
      $("#opt-graph").checked = true;
      $("#opt-rerank").checked = true;
      $("#opt-autoroute").checked = false;
      $("#opt-grounded").checked = true;
      $("#opt-stream").checked = true;
      $("#opt-topk").value = "8";
      summaryEl.textContent = "全通道最高召回：Q2Q + Vector + BM25 + Rerank + Graph";
    } else {
      summaryEl.textContent = "自定义检索参数";
    }
  }

  async function submitQuery() {
    const input = $("#query-input");
    const question = input.value.trim();
    if (!question) return;

    const isAuto = state.queryMode === "auto";
    const bodyObj = {
      question,
      use_bm25: isAuto ? false : $("#opt-bm25").checked,
      use_graph: isAuto ? false : $("#opt-graph").checked,
      use_rerank: isAuto ? null : $("#opt-rerank").checked,
      auto_route: $("#opt-autoroute").checked,
      check_groundedness: $("#opt-grounded").checked,
      top_k: parseInt($("#opt-topk").value, 10) || 5,
    };
    const useStream = $("#opt-stream").checked;

    input.value = "";
    appendUserMessage(question);
    const loadingEl = appendLoadingMessage();
    $("#query-send-btn").disabled = true;

    try {
      if (useStream) await submitStreamingQuery(loadingEl, bodyObj);
      else {
        const data = await apiFetch("/api/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(bodyObj),
        });
        renderAssistantBubble(loadingEl, data);
      }
    } catch (err) {
      loadingEl.innerHTML = `<div class="msg-bubble"><div class="inline-error" style="margin:0;">查询失败：${escapeHtml(err.message)}</div></div>`;
    } finally {
      $("#query-send-btn").disabled = false;
      input.focus();
    }
  }

  function bindChat() {
    applyQueryMode("auto");
    $$(".mode-btn").forEach((btn) => btn.addEventListener("click", () => applyQueryMode(btn.dataset.qmode)));
    $("#toggle-advanced-btn").addEventListener("click", () => {
      const opening = $("#composer-advanced").classList.toggle("hidden") === false;
      $("#toggle-advanced-btn").textContent = opening ? "收起" : "参数";
    });
    ["#opt-bm25", "#opt-rerank", "#opt-graph", "#opt-autoroute", "#opt-grounded", "#opt-stream", "#opt-topk"].forEach((sel) => {
      $(sel)?.addEventListener("change", () => {
        state.queryMode = "custom";
        $$(".mode-btn").forEach((b) => b.classList.remove("active"));
        $("#mode-summary-text").textContent = "自定义检索参数";
      });
    });
    $("#query-form").addEventListener("submit", (e) => { e.preventDefault(); submitQuery(); });
    $("#query-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submitQuery(); }
    });
    $("#clear-chat-btn").addEventListener("click", () => {
      const empty = $("#chat-empty-state");
      $("#chat-messages").innerHTML = "";
      empty.classList.remove("hidden");
      $("#chat-messages").appendChild(empty);
    });
  }

  // --- Knowledge Graph Studio (Canvas 2D + Floating Bars + Drawer) ---------
  function ensureKgCanvas() {
    if (state.kg) return state.kg;
    state.kg = new window.KnowledgeGraphCanvas($("#kg-canvas-host"), {
      onSelect: (node, rels) => openNodeDrawer(node, rels),
      onDoubleClick: (node) => loadEntityNeighborhood(node.name, 1),
      onClearSelect: () => $("#kg-drawer").classList.add("hidden"),
    });
    return state.kg;
  }

  function openNodeDrawer(node, rels) {
    const { typeLabelMap, relLabelMap } = buildOntologyMaps(state.ontology);
    $("#kg-drawer").classList.remove("hidden");
    $("#drawer-node-name").textContent = node.name;

    const badges = [
      `<span class="badge"><span class="color-dot" style="background:${escapeHtml(node.color || "#38bdf8")}"></span>${escapeHtml(typeLabelMap[node.type] || node.type || "Concept")}</span>`,
      `<span class="badge mono">${rels.length} 关联</span>`,
    ];
    (node.aliases || []).slice(0, 4).forEach((a) => badges.push(`<span class="badge">别名: ${escapeHtml(a)}</span>`));
    $("#drawer-node-badges").innerHTML = badges.join("");

    const attrs = Object.entries(node.attributes || {});
    const attrsHtml = attrs.length
      ? `<div style="display:flex;flex-wrap:wrap;gap:5px;">${attrs.map(([k, v]) => `<span class="badge">${escapeHtml(k)}: ${escapeHtml(v)}</span>`).join("")}</div>`
      : "";

    const relRows = rels.slice(0, 40).map((r) => {
      const isOut = r.source === node.name;
      const other = isOut ? r.target : r.source;
      const label = relLabelMap[r.relation] || r.displayLabel || r.relation;
      return `
        <button type="button" class="kg-rel-row" data-jump-entity="${escapeHtml(other)}">
          <span class="muted">${isOut ? "→" : "←"}</span>
          <span class="badge">${escapeHtml(label)}</span>
          <span style="font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(other)}</span>
        </button>`;
    }).join("");

    $("#drawer-body").innerHTML = `
      ${node.description ? `<div style="font-size:12.5px;line-height:1.6;color:var(--text);">${escapeHtml(node.description)}</div>` : `<div class="muted">暂无节点描述</div>`}
      ${attrsHtml}
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
        <button type="button" class="btn btn-primary btn-sm" id="drawer-exp-1">展开 1 跳</button>
        <button type="button" class="btn btn-ghost btn-sm" id="drawer-exp-2">展开 2 跳</button>
        <button type="button" class="btn btn-ghost btn-sm" id="drawer-path-from">设为路径起点</button>
        <button type="button" class="btn btn-ghost btn-sm" id="drawer-path-to">设为路径终点</button>
      </div>
      <div class="muted" style="margin-top:4px;">关联关系（点击跳转）</div>
      <div style="display:flex;flex-direction:column;gap:5px;">
        ${relRows || '<div class="muted">当前视图中无直接关系</div>'}
      </div>
    `;

    $("#drawer-exp-1")?.addEventListener("click", () => loadEntityNeighborhood(node.name, 1));
    $("#drawer-exp-2")?.addEventListener("click", () => loadEntityNeighborhood(node.name, 2));
    $("#drawer-path-from")?.addEventListener("click", () => {
      $("#path-from").value = node.name;
      openPopover("pop-path");
    });
    $("#drawer-path-to")?.addEventListener("click", () => {
      $("#path-to").value = node.name;
      openPopover("pop-path");
    });
    $("#drawer-body").querySelectorAll("[data-jump-entity]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.jumpEntity;
        if (!state.kg.focusNode(target, true)) {
          loadEntityNeighborhood(target, 1);
        }
      });
    });
  }

  function renderLegend(entities) {
    const { colorMap, typeLabelMap } = buildOntologyMaps(state.ontology);
    const counts = {};
    (entities || []).forEach((e) => { counts[e.type] = (counts[e.type] || 0) + 1; });
    const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    const el = $("#kg-legend");
    if (!entries.length) { el.innerHTML = `<span class="muted">空图谱</span>`; return; }

    el.innerHTML = entries.map(([t, cnt]) => `
      <button type="button" class="legend-pill ${state.kg?.highlightType === t ? "active" : ""}" data-legend-type="${escapeHtml(t)}">
        <span class="color-dot" style="background:${escapeHtml(colorMap[t] || "#38bdf8")}"></span>
        <span>${escapeHtml(typeLabelMap[t] || t)}</span>
        <span class="muted mono">${cnt}</span>
      </button>
    `).join("");

    el.querySelectorAll("[data-legend-type]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const active = state.kg.setTypeHighlight(btn.dataset.legendType);
        el.querySelectorAll(".legend-pill").forEach((p) => p.classList.toggle("active", p.dataset.legendType === active));
      });
    });
  }

  function openPopover(id) {
    ["pop-path", "pop-extract"].forEach((pid) => {
      $(`#${pid}`).classList.toggle("hidden", pid !== id);
    });
  }

  async function initGraphView() {
    ensureKgCanvas();
    await Promise.all([refreshGraphHealth(), loadOntologyData(), refreshGraphStats(), refreshGraphSources()]);
    await loadFullGraph();
  }

  async function refreshGraphHealth() {
    const badge = $("#neo4j-badge");
    try {
      const h = await apiFetch("/graph/health");
      badge.innerHTML = `<span class="dot ${h.neo4j_available ? "dot-ok" : "dot-warn"}"></span>${h.neo4j_available ? "Neo4j Online" : "Neo4j Offline"}`;
      badge.className = `badge ${h.neo4j_available ? "badge-ok" : "badge-warn"}`;
    } catch {
      badge.textContent = "Neo4j Unknown";
    }
  }

  async function refreshGraphStats() {
    try {
      const stats = await apiFetch("/graph/stats");
      if (stats.neo4j_available === false) {
        $("#graph-meta-pill").textContent = "离线";
        return;
      }
      $("#graph-meta-pill").textContent = `${stats.total_entities} 实体 · ${stats.total_relations} 关系`;
    } catch {
      $("#graph-meta-pill").textContent = "--";
    }
  }

  async function loadFullGraph() {
    const kg = ensureKgCanvas();
    const limit = $("#graph-limit-select").value || "65";
    const source = $("#graph-filter-source").value;
    const qs = new URLSearchParams({ limit });
    if (source) qs.set("source", source);
    try {
      const data = await apiFetch(`/graph/data?${qs.toString()}`);
      if (!data.neo4j_available) {
        kg.setData([], []);
        return;
      }
      state.isSubgraph = false;
      $("#back-full-graph-btn").classList.add("hidden");
      $("#kg-drawer").classList.add("hidden");
      const { colorMap, relLabelMap } = buildOntologyMaps(state.ontology);
      kg.setData(data.entities || [], data.relations || [], {
        colorMap: { ...colorMap, ...(data.color_map || {}) },
        relLabelMap,
      });
      renderLegend(data.entities || []);
    } catch (err) {
      toast(`加载全图失败: ${err.message}`, "err");
    }
  }

  async function loadEntityNeighborhood(entityName, depth = 1) {
    const kg = ensureKgCanvas();
    try {
      const res = await apiFetch(`/graph/entity/${encodeURIComponent(entityName)}/neighbors?depth=${depth}`);
      if (!res.entities || !res.entities.length) {
        toast(`未找到「${entityName}」的图谱节点（可能正在重建中，请稍后刷新）`, "err");
        return;
      }
      state.isSubgraph = true;
      $("#back-full-graph-btn").classList.remove("hidden");
      const { colorMap, relLabelMap } = buildOntologyMaps(state.ontology);
      kg.setData(res.entities, res.relations || [], {
        colorMap,
        relLabelMap,
        centerName: entityName,
      });
      renderLegend(res.entities);
      toast(`已展开「${entityName}」${depth} 跳邻居（${res.entities.length} 节点）`);
    } catch (err) {
      toast(`展开邻居失败: ${err.message}`, "err");
    }
  }

  async function refreshGraphSources() {
    try {
      const res = await apiFetch("/graph/documents");
      const sources = res.sources || [];
      const sel = $("#graph-filter-source");
      const prev = sel.value;
      sel.innerHTML = `<option value="">全部来源 (${sources.length})</option>` +
        sources.map((s) => `<option value="${escapeHtml(s.source)}">${escapeHtml(s.source)} (${s.entity_count})</option>`).join("");
      sel.value = prev;

      const listEl = $("#graph-sources-list");
      listEl.innerHTML = sources.length
        ? sources.map((s) => `
            <div class="indexed-item">
              <span>${escapeHtml(s.source)} <span class="badge mono">${s.entity_count}</span></span>
              <button type="button" class="btn btn-danger btn-sm" data-del-source="${escapeHtml(s.source)}">删除</button>
            </div>`).join("")
        : `<div class="muted">暂无图谱文档来源</div>`;

      listEl.querySelectorAll("[data-del-source]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const src = btn.dataset.delSource;
          if (!confirm(`确定删除来源「${src}」的关系与孤立实体？`)) return;
          try {
            const r = await apiFetch(`/graph/documents/${encodeURIComponent(src)}`, { method: "DELETE" });
            toast(`已删除 ${r.deleted_relations} 条关系，${r.deleted_entities} 个孤立实体`);
            refreshGraphSources();
            refreshGraphStats();
            loadFullGraph();
          } catch (err) { toast(err.message, "err"); }
        });
      });
    } catch { /* ignore */ }
  }

  // --- Ontology UI (Structured Audit Panel, Zero Raw JSON Dumps) -----------
  async function loadOntologyData() {
    try {
      const [ont, presetsRes] = await Promise.all([
        apiFetch("/graph/ontology"),
        apiFetch("/graph/ontology/presets"),
      ]);
      state.ontology = ont;
      $("#ontology-json-editor").value = JSON.stringify(ont, null, 2);

      if (state.kg) {
        const { colorMap, relLabelMap } = buildOntologyMaps(ont);
        state.kg.setOntologyMeta(colorMap, relLabelMap);
      }

      $("#ontology-visual-summary").innerHTML = `
        <div class="muted">实体类型 (${ont.entity_types.length})</div>
        <div class="schema-chips">
          ${ont.entity_types.map((e) => `<span class="badge"><span class="color-dot" style="background:${escapeHtml(e.color)}"></span>${escapeHtml(e.name)} · ${escapeHtml(e.label)}</span>`).join("")}
        </div>
        <div class="muted">关系与 Domain/Range 约束 (${ont.relation_types.length})</div>
        <div class="schema-chips">
          ${ont.relation_types.map((r) => {
            const dr = (r.source_types?.length || r.target_types?.length)
              ? ` (${(r.source_types || ["*"]).join("/") || "*"}→${(r.target_types || ["*"]).join("/") || "*"})`
              : "";
            return `<span class="badge">${escapeHtml(r.label)} · ${escapeHtml(r.name)}${escapeHtml(dr)}</span>`;
          }).join("")}
        </div>
      `;

      const presets = presetsRes.presets || [];
      $("#ontology-presets-grid").innerHTML = presets.map((p) => `
        <div class="preset-card ${p.name === ont.name ? "active" : ""}">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="color:var(--text-strong);">${escapeHtml(p.name)}</strong>
            <span class="badge mono">${p.entity_type_count}E / ${p.relation_type_count}R</span>
          </div>
          <div class="muted">${escapeHtml(p.description)}</div>
          <button type="button" class="btn ${p.name === ont.name ? "btn-primary" : "btn-ghost"} btn-sm" data-apply-preset="${escapeHtml(p.name)}" style="margin-top:auto;">
            ${p.name === ont.name ? "当前已激活" : "切换此本体"}
          </button>
        </div>
      `).join("");

      $$("[data-apply-preset]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            await apiFetch(`/graph/ontology/presets/${encodeURIComponent(btn.dataset.applyPreset)}`, { method: "POST" });
            toast(`已切换至 ${btn.dataset.applyPreset}`);
            await loadOntologyData();
          } catch (err) { toast(err.message, "err"); }
        });
      });
    } catch (err) { toast(`加载本体失败: ${err.message}`, "err"); }
  }

  function renderAuditReport(report) {
    const box = $("#ontology-audit-box");
    const unEnts = Object.entries(report.unmodeled_entity_types || {});
    const unRels = Object.entries(report.unmodeled_relation_types || {});
    const viols = report.constraint_violations || [];
    const scoreCls = report.compliance_score >= 85 ? "badge-ok" : report.compliance_score >= 60 ? "badge-warn" : "badge-danger";

    box.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:8px;">
        <div>
          <strong style="color:var(--text-strong);">本体合规报告 · ${escapeHtml(report.ontology_name)} v${escapeHtml(report.ontology_version)}</strong>
          <div class="muted">实体合规 ${report.compliant_entities}/${report.total_entities} · 关系合规 ${report.compliant_relations}/${report.total_relations}</div>
        </div>
        <span class="badge ${scoreCls} mono" style="font-size:13px;padding:4px 10px;">${report.compliance_score}%</span>
      </div>
      <div class="progress-track"><div class="progress-bar" style="width:${report.compliance_score}%;"></div></div>
      ${unEnts.length ? `<div style="margin-top:10px;"><span class="muted">未建模实体类型：</span>${unEnts.map(([t, c]) => `<span class="badge badge-warn">${escapeHtml(t)} (${c})</span>`).join(" ")}</div>` : ""}
      ${unRels.length ? `<div style="margin-top:6px;"><span class="muted">未建模关系类型：</span>${unRels.map(([t, c]) => `<span class="badge badge-warn">${escapeHtml(t)} (${c})</span>`).join(" ")}</div>` : ""}
      ${viols.length ? `<div style="margin-top:8px;"><div class="muted">Domain/Range 约束违规示例 (${viols.length})：</div><div style="display:flex;flex-direction:column;gap:4px;margin-top:4px;">${viols.slice(0, 6).map((v) => `<div class="mono" style="font-size:11.5px;">${escapeHtml(v.source)}(${escapeHtml(v.source_type)}) —[${escapeHtml(v.relation)}]→ ${escapeHtml(v.target)}(${escapeHtml(v.target_type)})</div>`).join("")}</div></div>` : ""}
    `;
    box.classList.remove("hidden");
  }

  // --- Entity Dedup UI (with Swap Survivor button & Model Verdict) ------
  async function scanDedupCandidates() {
    const threshold = $("#dedup-threshold").value;
    const listEl = $("#dedup-results-list");
    listEl.innerHTML = `<div class="muted">扫描中...</div>`;
    try {
      const res = await apiFetch(`/graph/dedup/candidates?min_similarity=${threshold}&max_results=50`);
      if (!res.neo4j_available) { listEl.innerHTML = `<div class="muted">Neo4j 离线</div>`; return; }
      const candidates = res.candidates || [];
      if (!candidates.length) {
        listEl.innerHTML = `<div class="muted">未发现相似度 ≥ ${threshold} 的重复实体候选。</div>`;
        return;
      }

      const renderList = () => {
        listEl.innerHTML = candidates.map((c, idx) => `
          <div class="dedup-card" data-pair-idx="${idx}">
            <div class="panel-header" style="margin-bottom:6px;">
              <div style="display:flex;gap:6px;align-items:center;">
                <span class="badge badge-accent">${escapeHtml(c.match_type)}</span>
                <span class="badge badge-ok mono">${(c.similarity_score * 100).toFixed(1)}%</span>
              </div>
              <div class="inline-form">
                <button type="button" class="btn btn-ghost btn-sm" data-confirm-idx="${idx}">AI 复核</button>
                <button type="button" class="btn btn-ghost btn-sm" data-dismiss-idx="${idx}" title="确认非同一实体并清理误关联的别名">非同一实体</button>
                <button type="button" class="btn btn-primary btn-sm" data-merge-idx="${idx}">合并入「${escapeHtml(c.entity1.name)}」</button>
              </div>
            </div>
            <div class="dedup-pair">
              <div class="dedup-entity">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                  <strong style="color:var(--text-strong);">${escapeHtml(c.entity1.name)}</strong>
                  <span class="badge badge-ok">保留 · ${c.entity1.rel_count} 边</span>
                </div>
                <div class="muted" style="margin-top:4px;">${escapeHtml(c.entity1.type)} · ${escapeHtml(c.entity1.description || "无描述")}</div>
              </div>
              <button type="button" class="icon-btn" data-swap-idx="${idx}" title="互换保留与被合并实体">⇄</button>
              <div class="dedup-entity">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                  <strong style="color:var(--text-strong);">${escapeHtml(c.entity2.name)}</strong>
                  <span class="badge">合并 · ${c.entity2.rel_count} 边</span>
                </div>
                <div class="muted" style="margin-top:4px;">${escapeHtml(c.entity2.type)} · ${escapeHtml(c.entity2.description || "无描述")}</div>
              </div>
            </div>
            <div class="dedup-verdict hidden" id="dedup-llm-${idx}"></div>
          </div>
        `).join("");

        listEl.querySelectorAll("[data-swap-idx]").forEach((btn) => {
          btn.addEventListener("click", () => {
            const i = Number(btn.dataset.swapIdx);
            const tmp = candidates[i].entity1;
            candidates[i].entity1 = candidates[i].entity2;
            candidates[i].entity2 = tmp;
            renderList();
          });
        });

        listEl.querySelectorAll("[data-confirm-idx]").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const i = Number(btn.dataset.confirmIdx);
            const pair = candidates[i];
            const out = $(`#dedup-llm-${i}`);
            btn.disabled = true;
            try {
              const v = await apiFetch("/graph/dedup/confirm", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ entity1: pair.entity1, entity2: pair.entity2 }),
              });
              out.className = `dedup-verdict ${v.are_duplicates ? "badge-ok" : "badge-warn"}`;
              out.textContent = v.skip ? v.reasoning : `${v.are_duplicates ? "判定为同一实体，建议合并" : "判定为不同实体，不建议合并"} · 置信度 ${(v.confidence * 100).toFixed(0)}% · ${v.reasoning}`;
              out.classList.remove("hidden");
            } catch (err) { toast(err.message, "err"); }
            finally { btn.disabled = false; }
          });
        });

        listEl.querySelectorAll("[data-dismiss-idx]").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const i = Number(btn.dataset.dismissIdx);
            const pair = candidates[i];
            btn.disabled = true;
            try {
              const resD = await apiFetch("/graph/dedup/dismiss", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  entity1_name: pair.entity1.name,
                  entity2_name: pair.entity2.name,
                }),
              });
              toast(resD.message || "已标记为非同一实体并清理误报别名");
              btn.closest(".dedup-card")?.remove();
            } catch (err) { toast(err.message, "err"); btn.disabled = false; }
          });
        });

        listEl.querySelectorAll("[data-merge-idx]").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const i = Number(btn.dataset.mergeIdx);
            const pair = candidates[i];
            btn.disabled = true;
            try {
              const merge = (preview) => apiFetch("/graph/dedup/merge", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  surviving_name: pair.entity1.name,
                  merged_name: pair.entity2.name,
                  merge_description: true, preview,
                }),
              });
              const plan = await merge(true);
              const conflicts = Object.entries(plan.attribute_conflicts || {})
                .map(([name, values]) => name + " · " + values.join(" / ")).join("\n");
              if (!confirm([plan.message, conflicts, "确认合并这两个实体？"].filter(Boolean).join("\n"))) {
                btn.disabled = false;
                return;
              }
              const resM = await merge(false);
              rememberMerge(resM.undo_id);
              toast(resM.message || "合并成功");
              btn.closest(".dedup-card")?.remove();
              refreshGraphStats();
            } catch (err) { toast(err.message, "err"); btn.disabled = false; }
          });
        });
      };

      renderList();
    } catch (err) { listEl.innerHTML = `<div class="inline-error">${escapeHtml(err.message)}</div>`; }
  }

  function rememberMerge(id) {
    const button = $("#dedup-undo-btn");
    button.dataset.undoId = id || "";
    button.classList.toggle("hidden", !id);
  }

  function bindGraph() {
    $("#dedup-undo-btn").addEventListener("click", async (event) => {
      const btn = event.currentTarget;
      btn.disabled = true;
      try {
        const result = await apiFetch("/graph/dedup/undo", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ undo_id: btn.dataset.undoId }),
        });
        rememberMerge(result.undo_id);
        toast("已还原合并前的实体和关系");
        await initGraphView();
        await scanDedupCandidates();
      } catch (err) { toast(err.message, "err"); }
      finally { btn.disabled = false; }
    });
    $$(".sub-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        $$(".sub-tab").forEach((t) => t.classList.remove("active"));
        $$(".sub-pane").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        $(`#gtab-${tab.dataset.gtab}`).classList.add("active");
        if (tab.dataset.gtab === "explore" && state.kg) {
          setTimeout(() => state.kg._resize(), 30);
        }
      });
    });

    $("#refresh-graph-all-btn").addEventListener("click", initGraphView);
    $("#graph-filter-source").addEventListener("change", loadFullGraph);
    $("#graph-limit-select").addEventListener("change", loadFullGraph);
    $("#back-full-graph-btn").addEventListener("click", loadFullGraph);
    $("#drawer-close-btn").addEventListener("click", () => $("#kg-drawer").classList.add("hidden"));

    $("#kg-zoom-in").addEventListener("click", () => state.kg?.zoomBy(1.22));
    $("#kg-zoom-out").addEventListener("click", () => state.kg?.zoomBy(0.82));
    $("#kg-fit").addEventListener("click", () => state.kg?.fitToView(true));
    $("#kg-reheat").addEventListener("click", () => state.kg?.reheatLayout());
    $("#kg-toggle-edge-labels").addEventListener("click", (ev) => {
      const on = state.kg?.toggleEdgeLabels();
      ev.currentTarget.classList.toggle("active", Boolean(on));
    });

    $("#open-path-pop-btn").addEventListener("click", () => {
      const isHidden = $("#pop-path").classList.contains("hidden");
      openPopover(isHidden ? "pop-path" : null);
    });
    $("#open-extract-pop-btn").addEventListener("click", () => {
      const isHidden = $("#pop-extract").classList.contains("hidden");
      openPopover(isHidden ? "pop-extract" : null);
    });
    $$("[data-close-pop]").forEach((btn) => {
      btn.addEventListener("click", () => $(`#${btn.dataset.closePop}`).classList.add("hidden"));
    });

    // Live typeahead search dropdown (relevance-sorted on backend!)
    const searchInput = $("#graph-search-input");
    const dropdown = $("#graph-search-dropdown");
    const runLiveSearch = async () => {
      const kw = searchInput.value.trim();
      if (!kw) { dropdown.classList.add("hidden"); return; }
      try {
        const res = await apiFetch(`/graph/search?keyword=${encodeURIComponent(kw)}&limit=12`);
        const ents = res.entities || [];
        if (!ents.length) {
          dropdown.innerHTML = `<div class="muted" style="padding:8px;">未找到匹配实体</div>`;
        } else {
          const { typeLabelMap, colorMap } = buildOntologyMaps(state.ontology);
          dropdown.innerHTML = ents.map((e) => `
            <button type="button" class="kg-search-item" data-pick-entity="${escapeHtml(e.name)}">
              <span style="display:flex;align-items:center;gap:7px;min-width:0;">
                <span class="color-dot" style="background:${escapeHtml(colorMap[e.type] || "#38bdf8")}"></span>
                <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(e.name)}</span>
              </span>
              <span class="badge">${escapeHtml(typeLabelMap[e.type] || e.type)}</span>
            </button>`).join("");
          dropdown.querySelectorAll("[data-pick-entity]").forEach((btn) => {
            btn.addEventListener("click", () => {
              const name = btn.dataset.pickEntity;
              dropdown.classList.add("hidden");
              searchInput.value = name;
              if (!state.kg?.focusNode(name, true)) {
                loadEntityNeighborhood(name, 1);
              }
            });
          });
        }
        dropdown.classList.remove("hidden");
      } catch { /* ignore */ }
    };

    searchInput.addEventListener("input", () => {
      clearTimeout(state.searchDebounce);
      state.searchDebounce = setTimeout(runLiveSearch, 200);
    });
    searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); runLiveSearch(); }
      if (e.key === "Escape") { dropdown.classList.add("hidden"); }
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".kg-search-wrap")) dropdown.classList.add("hidden");
    });

    $("#graph-path-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const from = $("#path-from").value.trim();
      const to = $("#path-to").value.trim();
      const maxDepth = $("#path-depth").value;
      const box = $("#graph-path-result");
      box.textContent = "查询中...";
      try {
        const res = await apiFetch(`/graph/path?from_entity=${encodeURIComponent(from)}&to_entity=${encodeURIComponent(to)}&max_depth=${maxDepth}`);
        if (!res.found || !res.path) {
          box.textContent = `未找到 ${from} 到 ${to} 的路径（≤ ${maxDepth} 跳）。`;
          return;
        }
        const { relLabelMap } = buildOntologyMaps(state.ontology);
        const nodes = res.path.nodes || [];
        const rels = res.path.relations || [];
        box.textContent = nodes.map((n, i) => {
          const r = rels[i];
          if (!r) return n.name;
          const label = relLabelMap[r.type] || r.type;
          return n.name + (r.source === n.name ? ` —[${label}]→ ` : ` ←[${label}]— `);
        }).join("");
        state.kg?.highlightPath(res.path);
      } catch (err) { box.textContent = `失败: ${err.message}`; }
    });

    $("#graph-build-text-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = $("#graph-build-text-btn");
      btn.disabled = true;
      btn.textContent = "抽取中...";
      try {
        const res = await apiFetch("/graph/build", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: $("#graph-text-input").value,
            source: $("#graph-text-source").value.trim() || "manual_note",
            chunk_size: 4000,
          }),
        });
        if (res.status === "partial_success") {
          toast(`已写入 ${res.unique_entities} 个实体，${res.errors.length} 个分块抽取失败，请复核。`, "err");
          initGraphView();
          return;
        }
        toast(`已写入 ${res.unique_entities} 个实体、${res.unique_relations} 条关系`);
        $("#graph-text-input").value = "";
        $("#pop-extract").classList.add("hidden");
        initGraphView();
      } catch (err) { toast(`构图失败: ${err.message}`, "err"); }
      finally { btn.disabled = false; btn.textContent = "抽取并写入 Neo4j"; }
    });

    $("#save-ontology-btn").addEventListener("click", async () => {
      try {
        const parsed = JSON.parse($("#ontology-json-editor").value);
        await apiFetch("/graph/ontology", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(parsed),
        });
        toast("Ontology 已保存生效");
        await loadOntologyData();
      } catch (err) { toast(`保存失败: ${err.message}`, "err"); }
    });

    $("#ontology-suggest-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = $("#ontology-suggest-btn");
      btn.disabled = true;
      btn.textContent = "设计中...";
      try {
        const suggested = await apiFetch("/graph/ontology/suggest", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sample_text: $("#ontology-sample-text").value,
            domain_hint: $("#ontology-domain-hint").value.trim(),
          }),
        });
        $("#ontology-json-editor").value = JSON.stringify(suggested, null, 2);
        toast("已生成推荐 Schema，确认后点击左侧「校验并保存」");
      } catch (err) { toast(err.message, "err"); }
      finally { btn.disabled = false; btn.textContent = "生成推荐 Schema"; }
    });

    $("#audit-ontology-btn").addEventListener("click", async () => {
      try {
        const report = await apiFetch("/graph/ontology/audit");
        renderAuditReport(report);
      } catch (err) { toast(`审计失败: ${err.message}`, "err"); }
    });

    $("#dedup-scan-btn").addEventListener("click", scanDedupCandidates);

    $("#dedup-auto-btn").addEventListener("click", async () => {
      const threshold = $("#dedup-threshold").value || "0.78";
      if (!confirm(`确定自动处理相似度 ≥ ${threshold} 的同类型候选吗？\n模型置信度达到 85% 时，系统会清理误报别名或合并实体并迁移关系。\n每次最多合并 20 对。可按倒序撤销合并，其他图谱变更会结束撤销记录。`)) {
        return;
      }
      const btn = $("#dedup-auto-btn");
      const summaryBox = $("#dedup-auto-summary");
      btn.disabled = true;
      btn.textContent = "大模型批量仲裁中...";
      try {
        const res = await apiFetch(`/graph/dedup/auto-resolve?min_similarity=${threshold}&min_confidence=0.85&max_merges=20`, {
          method: "POST",
        });
        const merges = res.merges || [];
        const cleaned = res.cleaned_aliases_count || 0;
        summaryBox.innerHTML = `
          <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
            <strong style="color:var(--text-strong);">自动去重完成：扫描 ${res.scanned_candidates} 对 · 安全合并 ${res.merged_count} 对 · 自愈清理误报别名 ${cleaned} 处 · 保留人工复核 ${Math.max(0, res.skipped_count - cleaned)} 对</strong>
            <span class="badge badge-ok">模型判定</span>
          </div>
          ${merges.length ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:10px;">${merges.slice(0, 30).map((m) => `<span class="badge" title="${escapeHtml(m.reasoning || '')}">${escapeHtml(m.kept)} ← ${escapeHtml(m.merged)} (${Math.round(m.confidence * 100)}%, +${m.rels_migrated}边)</span>`).join("")}</div>` : `<div class="muted" style="margin-top:6px;">没有执行自动合并。未通过模型确认的候选仍可人工复核。</div>`}
        `;
        summaryBox.classList.remove("hidden");
        if (res.merges?.length) rememberMerge(res.merges.at(-1).undo_id);
        toast(`一键自动合并完成：合并 ${res.merged_count} 对，清理 ${cleaned} 处误报别名`);
        refreshGraphStats();
        await scanDedupCandidates();
      } catch (err) {
        toast(`自动合并失败: ${err.message}`, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "一键智能自动合并";
      }
    });

    $("#clear-graph-btn").addEventListener("click", async () => {
      if (!confirm("确定清空当前租户的全部图谱数据？")) return;
      try {
        const r = await apiFetch("/graph", { method: "DELETE" });
        toast(`已清空 ${r.deleted_entities} 个实体`);
        initGraphView();
      } catch (err) { toast(err.message, "err"); }
    });

    $("#migrate-legacy-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = $("#migrate-legacy-btn");
      const box = $("#migrate-legacy-result");
      btn.disabled = true;
      try {
        const res = await apiFetch("/graph/migrate-legacy", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ from_group_id: $("#legacy-group-id").value }),
        });
        box.textContent = res.message || JSON.stringify(res, null, 2);
        box.classList.remove("hidden");
        toast(res.message || "迁移完成");
        refreshGraphStats();
        refreshGraphSources();
      } catch (err) { box.textContent = `失败: ${err.message}`; box.classList.remove("hidden"); }
      finally { btn.disabled = false; }
    });
  }

  // --- Corpus, URL & Jobs --------------------------------------------------
  async function refreshCorpusStats() {
    try {
      const stats = await apiFetch("/api/corpus/stats");
      state.corpusStats = stats;
      $("#nav-corpus-badge").textContent = stats.file_count;
      $("#kpi-files").textContent = stats.file_count;
      $("#kpi-chunks").textContent = stats.total_chunks;
      $("#kpi-questions").textContent = stats.total_questions;
      $("#kpi-bm25").textContent = stats.bm25_available ? "已就绪" : "未启用";

      const maintenance = $("#corpus-maintenance-info");
      maintenance.classList.toggle("hidden", !stats.ready);
      const retired = stats.unreferenced_points;
      maintenance.textContent = [
        `快照 ${(Number(stats.snapshot_bytes || 0) / 1024).toFixed(1)} KiB`,
        `活跃批次 ${stats.active_batches || 0}`,
        stats.build_ms != null && `最近构建 ${Number(stats.build_ms).toFixed(0)} ms`,
        retired && `未引用向量 ${retired.documents + retired.questions}`,
      ].filter(Boolean).join(" · ");

      $("#corpus-status-dot").className = `dot ${stats.ready ? "dot-ok" : "dot-warn"}`;
      $("#corpus-status-text").textContent = stats.ready ? "知识库就绪" : (stats.index_issue ? "索引异常" : "尚未索引");
      const issue = $("#corpus-index-issue");
      issue.classList.toggle("hidden", !stats.index_issue);
      issue.textContent = stats.index_issue ? "索引暂不可用。请联系服务端管理员。\n" + stats.index_issue : "";
      $("#corpus-mini-meta").textContent = stats.ready
        ? `${stats.file_count} 文件 · ${stats.total_chunks} 分块 · ${stats.total_questions} 问题`
        : (stats.index_issue ? "请到知识库查看异常" : "上传文档以启用检索");

      if (!stats.bm25_available) $("#opt-bm25").checked = false;
      const buildBm25 = $("#build-use-bm25");
      if (!buildBm25.dataset.edited) buildBm25.checked = stats.ready ? stats.bm25_available : true;
      $("#empty-upload-cta").classList.toggle("hidden", stats.ready || Boolean(stats.index_issue));

      const listEl = $("#indexed-files-list");
      listEl.innerHTML = stats.files.length
        ? stats.files.map((f) => `<div class="indexed-item"><span>${escapeHtml(f)}</span><span class="badge ${stats.ready ? "badge-ok" : "badge-warn"}">${stats.ready ? "已索引" : "待检查"}</span></div>`).join("")
        : `<div class="muted">暂无已索引文件</div>`;
    } catch (err) { toast(`获取状态失败: ${err.message}`, "err"); }
  }

  async function refreshJobs() {
    try {
      const res = await apiFetch("/api/jobs?limit=12");
      const jobs = res.jobs || [];
      const wrap = $("#corpus-jobs-list");
      if (!jobs.length) { wrap.innerHTML = `<div class="muted">暂无后台任务</div>`; return; }
      const hasRunning = jobs.some((j) => ["queued", "running", "retrying"].includes(j.status));
      wrap.innerHTML = jobs.map((j) => `
        <div class="indexed-item" style="flex-direction:column;align-items:stretch;gap:4px;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span><strong>${escapeHtml(j.job_type)}</strong> <span class="muted mono">${escapeHtml(j.job_id.slice(0, 8))}</span></span>
            <span class="badge ${j.status === "completed" ? "badge-ok" : j.status === "failed" ? "badge-danger" : ["partial_success", "cancelled", "retrying"].includes(j.status) ? "badge-warn" : "badge-accent"}">${escapeHtml(j.status)} ${j.progress}%</span>
          </div>
          <div class="muted">${escapeHtml(j.message || "")}</div>
          <div class="progress-track"><div class="progress-bar" style="width:${j.progress || 0}%;"></div></div>
        </div>`).join("");

      if (hasRunning && !state.jobPollTimer) {
        state.jobPollTimer = setInterval(async () => { await refreshJobs(); await refreshCorpusStats(); }, 2000);
      } else if (!hasRunning && state.jobPollTimer) {
        clearInterval(state.jobPollTimer);
        state.jobPollTimer = null;
        refreshCorpusStats();
        loadSuggestedQuestions();
      }
    } catch { /* ignore */ }
  }

  async function loadSuggestedQuestions() {
    try {
      const res = await apiFetch("/api/questions?limit=6");
      const wrap = $("#suggested-questions");
      if (!res.questions?.length) { wrap.innerHTML = ""; return; }
      wrap.innerHTML = res.questions
        .map((q) => `<button type="button" class="chip-btn" data-ask="${escapeHtml(q)}">${escapeHtml(q)}</button>`)
        .join("");
      wrap.querySelectorAll("[data-ask]").forEach((btn) => {
        btn.addEventListener("click", () => { $("#query-input").value = btn.dataset.ask; submitQuery(); });
      });
    } catch { /* ignore */ }
  }

  function renderSelectedFiles() {
    const queue = $("#selected-files-list");
    $("#build-submit-btn").disabled = state.selectedFiles.length === 0;
    queue.innerHTML = state.selectedFiles.map((f, i) => `
      <div class="file-row">
        <span>${escapeHtml(f.name)} <span class="muted">(${formatBytes(f.size)})</span></span>
        <button type="button" class="icon-btn" data-remove-file="${i}">✕</button>
      </div>`).join("");
    queue.querySelectorAll("[data-remove-file]").forEach((btn) => {
      btn.addEventListener("click", () => { state.selectedFiles.splice(Number(btn.dataset.removeFile), 1); renderSelectedFiles(); });
    });
  }

  function addFiles(fileList) {
    const allowed = [".txt", ".md", ".pdf", ".docx", ".csv"];
    for (const file of fileList) {
      const ext = "." + (file.name.split(".").pop() || "").toLowerCase();
      if (!allowed.includes(ext)) { toast(`不支持的格式: ${file.name}`, "err"); continue; }
      if (state.selectedFiles.some((f) => f.name === file.name)) continue;
      state.selectedFiles.push(file);
    }
    renderSelectedFiles();
  }

  function bindCorpus() {
    const dz = $("#dropzone");
    const input = $("#file-input");
    dz.addEventListener("click", () => input.click());
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("dragover"); addFiles(e.dataTransfer.files); });
    input.addEventListener("change", () => { addFiles(input.files); input.value = ""; });
    $$("[data-chunk]").forEach((btn) => btn.addEventListener("click", () => { $("#build-chunk-sizes").value = btn.dataset.chunk; }));

    $("#build-use-bm25").addEventListener("change", e => { e.target.dataset.edited = "yes"; });
    const graphOption = $("#build-also-graph");
    const asyncOption = $("#build-async-mode");
    graphOption.addEventListener("change", () => {
      if (graphOption.checked) asyncOption.checked = true;
      asyncOption.disabled = graphOption.checked;
    });

    $("#build-submit-btn").addEventListener("click", async () => {
      if (!state.selectedFiles.length) return;
      const btn = $("#build-submit-btn");
      const box = $("#build-result");
      const asyncMode = $("#build-async-mode").checked;
      btn.disabled = true;
      btn.textContent = asyncMode ? "提交任务中..." : "构建中...";
      box.classList.add("hidden");
      try {
        const fd = new FormData();
        state.selectedFiles.forEach((f) => fd.append("files", f));
        fd.append("chunk_sizes", $("#build-chunk-sizes").value.trim() || "1000");
        fd.append("use_bm25", $("#build-use-bm25").checked ? "true" : "false");

        if (asyncMode) {
          fd.append("also_build_graph", $("#build-also-graph").checked ? "true" : "false");
          const job = await apiFetch("/api/jobs/build", { method: "POST", body: fd });
          box.textContent = `任务已入队 (${job.job_id})，右侧实时跟踪进度。`;
          box.classList.remove("hidden");
          state.selectedFiles = [];
          renderSelectedFiles();
          await refreshJobs();
          toast("后台构建任务已启动");
        } else {
          const res = await apiFetch("/api/build", { method: "POST", body: fd });
          box.textContent = `${res.status} · chunks=${res.detail?.total_documents ?? "-"}, questions=${res.detail?.total_questions ?? "-"}`;
          box.classList.remove("hidden");
          state.selectedFiles = [];
          renderSelectedFiles();
          await refreshCorpusStats();
          loadSuggestedQuestions();
          toast("知识库更新完成");
        }
      } catch (err) {
        box.textContent = `失败: ${err.message}`;
        box.classList.remove("hidden");
        toast(err.message, "err");
      } finally {
        btn.textContent = "构建 / 增量更新索引";
        btn.disabled = state.selectedFiles.length === 0;
      }
    });

    $("#url-build-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = $("#url-submit-btn");
      const box = $("#url-result");
      btn.disabled = true;
      btn.textContent = "抓取中...";
      try {
        const res = await apiFetch("/api/build-url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url: $("#url-input").value.trim(),
            chunk_sizes: $("#build-chunk-sizes").value.trim() || "1000",
            use_bm25: $("#build-use-bm25").checked,
            also_build_graph: $("#url-also-graph").checked,
          }),
        });
        box.textContent = `${res.status} · ${res.detail?.title || ""}`;
        box.classList.remove("hidden");
        $("#url-input").value = "";
        await refreshCorpusStats();
        loadSuggestedQuestions();
        if (res.detail?.graph?.failed_chunks) {
          box.textContent += `\n网页已入库，图谱有 ${res.detail.graph.failed_chunks} 个分块抽取失败。`;
          toast("图谱抽取未完成，请检查生成模型。", "err");
        } else {
          toast("网页入库完成");
        }
      } catch (err) { box.textContent = `失败: ${err.message}`; box.classList.remove("hidden"); toast(err.message, "err"); }
      finally { btn.disabled = false; btn.textContent = "抓取并入库"; }
    });

    $("#refresh-corpus-btn").addEventListener("click", refreshCorpusStats);
    $("#refresh-jobs-btn").addEventListener("click", refreshJobs);
    $("#run-consistency-btn").addEventListener("click", async () => {
      const box = $("#corpus-consistency-box");
      try {
        const res = await apiFetch("/api/consistency");
        box.textContent = `${res.message}\n${(res.core_logic_report || []).join("\n")}`;
        box.classList.remove("hidden");
      } catch (err) { toast(err.message, "err"); }
    });
    $("#clear-corpus-btn").addEventListener("click", async () => {
      if (!confirm("确定清空当前租户所有向量索引、BM25 与上传文件？")) return;
      try {
        const res = await apiFetch("/api/corpus", { method: "DELETE" });
        toast(res.status || "已清空");
        await refreshCorpusStats();
        loadSuggestedQuestions();
      } catch (err) { toast(err.message, "err"); }
    });
  }

  // --- Cluster, Models & Tenant Members ------------------------------------
  async function refreshClusterAndMetrics() {
    try {
      const [c, m] = await Promise.all([apiFetch("/api/cluster/status"), apiFetch("/api/metrics")]);
      const md = c.models || {};
      const protocols = {
        openai_responses: "OpenAI Responses",
        openai_compatible: "Chat Completions",
        anthropic: "Claude Messages",
        azure_openai: "Azure OpenAI",
      };
      const encoders = { openai_compatible: "OpenAI 兼容", azure_openai: "Azure OpenAI", local: "本地模型" };
      const modelCards = [
        ["生成模型", md.llm, protocols[md.llm?.provider], true],
        ["向量模型", md.embedding, encoders[md.embedding?.provider], true],
        ["检索精排", md.reranker, "Rerank", false],
        ["路由与核验", md.decision, "Decision", false],
      ];
      $("#models-grid").innerHTML = modelCards.map(([role, cfg, protocol, required]) => {
        const ready = cfg?.configured;
        const status = ready ? "已配置" : (required ? "待配置" : "未启用");
        const badge = ready ? "badge-ok" : (required ? "badge-warn" : "");
        const name = cfg?.model || (ready ? "服务端默认模型" : "—");
        return `<div class="model-card">
          <div class="model-heading">
            <span class="model-role">${role}</span>
            <span class="badge ${badge}">${status}</span>
          </div>
          <div class="model-name">${escapeHtml(name)}</div>
          <div class="model-protocol">${escapeHtml(protocol || cfg?.provider || "—")}</div>
        </div>`;
      }).join("");

      const stripItems = [
        ["API 请求", m.rag_request_total?.value ?? 0],
        ["错误数", m.rag_request_errors_total?.value ?? 0],
        ["平均耗时", `${((m.rag_request_duration_seconds?.mean ?? 0) * 1000).toFixed(0)} ms`],
        ["查询缓存命中率", `${((c.cache?.query_cache?.hit_rate ?? 0) * 100).toFixed(1)}%`],
        ["任务队列", c.job_queue_backend || "local"],
        ["Qdrant", c.vector_engine?.reachable ? "在线" : "不可用"],
        ["Neo4j", c.neo4j?.reachable ? "在线" : "不可用"],
      ];
      $("#metrics-strip").innerHTML = stripItems
        .map(([l, v]) => `<div class="stat-cell"><div class="stat-label">${escapeHtml(l)}</div><div class="stat-value mono sm">${escapeHtml(v)}</div></div>`)
        .join("");

      const workers = c.workers || [];
      $("#workers-list").innerHTML = workers.map((w) => `
        <div class="indexed-item">
          <span class="mono">${escapeHtml(w.worker_id)} <span class="muted">(${escapeHtml(w.mode)})</span></span>
          <span class="badge ${w.model_profile === c.model_profile ? "badge-ok" : "badge-warn"}">
            ${escapeHtml(w.status)} · ${!w.model_profile ? "配置未知" : w.model_profile === c.model_profile ? "配置一致" : "模型配置不同"}
          </span>
        </div>`).join("") || '<div class="muted">暂无在线 Worker</div>';
    } catch (err) { toast(`刷新状态失败: ${err.message}`, "err"); }
  }

  async function refreshTenantUsers() {
    try {
      const res = await apiFetch("/api/tenant/users");
      $("#tenant-header-meta").textContent = `${res.tenant_name || res.tenant_id} · ${res.users.length} 名成员`;
      $("#tenant-users-list").innerHTML = res.users.map((u) => `
        <div class="indexed-item">
          <span>${escapeHtml(u.username)}</span>
          <span class="badge ${u.is_active ? "badge-ok" : ""}">${u.is_active ? "Active" : "Disabled"}</span>
        </div>`).join("");
    } catch (err) { toast(err.message, "err"); }
  }

  function bindSystem() {
    $("#refresh-metrics-btn").addEventListener("click", refreshClusterAndMetrics);
    $("#sys-consistency-btn").addEventListener("click", async () => {
      const out = $("#sys-consistency-output");
      try {
        const res = await apiFetch("/api/consistency");
        out.textContent = `${res.message}\n${(res.core_logic_report || []).join("\n")}`;
      } catch (err) { out.textContent = `检测失败: ${err.message}`; }
    });
    $("#add-member-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const username = $("#member-username").value.trim();
        const password = $("#member-password").value;
        await apiFetch("/api/tenant/users", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, password }),
        });
        toast(`已添加成员 ${username}`);
        $("#member-username").value = "";
        $("#member-password").value = "";
        refreshTenantUsers();
      } catch (err) { toast(`添加失败: ${err.message}`, "err"); }
    });
  }

  // --- Boot ----------------------------------------------------------------
  applyTheme(localStorage.getItem(THEME_KEY) || "dark");
  bindAuth();
  bindNavigation();
  bindChat();
  bindGraph();
  bindCorpus();
  bindSystem();
  bootstrapSession();
})();
