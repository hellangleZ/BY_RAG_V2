/* BY_RAG_V2 — Unified Hybrid RAG, Ontology & Knowledge Graph Console (Zero Dependencies) */
(() => {
  const TOKEN_KEY = "by_rag_v2_token";
  const THEME_KEY = "by_rag_v2_theme";

  const state = {
    token: localStorage.getItem(TOKEN_KEY) || "",
    user: null,
    authMode: "login",
    queryMode: "auto", // auto | fast | deep | custom
    corpusStats: null,
    selectedFiles: [],
    ontology: null,
    graphTransform: { x: 0, y: 0, scale: 1 },
    jobPollTimer: null,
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

  // Only strict #RRGGBB may reach an SVG/CSS interpolation; anything else falls back.
  const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;
  function safeColor(value, fallback = "#38bdf8") {
    return HEX_COLOR_RE.test(String(value ?? "")) ? String(value) : fallback;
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
        $("#auth-submit .btn-label").textContent = isReg ? "创建租户并登录" : "进入工作台";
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
        toast(`欢迎回来，${username}`);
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
      $("#user-tenant").textContent = `tenant:${state.user.tenant_id.slice(0, 8)}…`;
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
      try { await navigator.clipboard.writeText(state.user.tenant_id); toast("已复制完整 Tenant ID"); }
      catch { toast(state.user.tenant_id); }
    });
  }

  // --- Corpus Stats & Jobs -------------------------------------------------
  async function refreshCorpusStats() {
    try {
      const stats = await apiFetch("/api/corpus/stats");
      state.corpusStats = stats;
      $("#nav-corpus-badge").textContent = stats.file_count;
      $("#kpi-files").textContent = stats.file_count;
      $("#kpi-chunks").textContent = stats.total_chunks;
      $("#kpi-questions").textContent = stats.total_questions;
      $("#kpi-bm25").textContent = stats.bm25_available ? "已就绪" : "未启用";

      $("#corpus-status-dot").className = `dot ${stats.ready ? "dot-ok" : "dot-warn"}`;
      $("#corpus-status-text").textContent = stats.ready ? "知识库已就绪" : "尚未构建索引";
      $("#corpus-mini-meta").textContent = stats.ready
        ? `${stats.file_count} 文件 · ${stats.total_chunks} 分块 · ${stats.total_questions} 问题`
        : "上传文档或抓取网页以启用检索";

      const bm25Input = $("#opt-bm25");
      if (!stats.bm25_available) bm25Input.checked = false;

      $("#empty-upload-cta").classList.toggle("hidden", stats.ready);

      const listEl = $("#indexed-files-list");
      listEl.innerHTML = stats.files.length
        ? stats.files.map((f) => `<div class="indexed-item"><span>📄 ${escapeHtml(f)}</span><span class="badge badge-ok">Indexed</span></div>`).join("")
        : `<div class="muted">暂无已索引文件，请在左侧上传文档或抓取网页。</div>`;
    } catch (err) {
      toast(`获取知识库状态失败: ${err.message}`, "err");
    }
  }

  async function refreshJobs() {
    try {
      const res = await apiFetch("/api/jobs?limit=12");
      const jobs = res.jobs || [];
      const wrap = $("#corpus-jobs-list");
      if (!jobs.length) {
        wrap.innerHTML = `<div class="muted">暂无后台任务</div>`;
        return;
      }
      const hasRunning = jobs.some((j) => j.status === "queued" || j.status === "running");
      wrap.innerHTML = jobs
        .map((j) => {
          const badgeCls = j.status === "completed" ? "badge-ok" : j.status === "failed" ? "" : "badge-accent";
          return `
            <div class="indexed-item" style="flex-direction:column;align-items:stretch;gap:4px;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                <span><strong>${escapeHtml(j.job_type)}</strong> · <code>${escapeHtml(j.job_id.slice(0, 8))}</code></span>
                <span class="badge ${badgeCls}">${escapeHtml(j.status)} ${j.progress}%</span>
              </div>
              <div class="muted">${escapeHtml(j.message || "")}${j.worker_id ? ` · node:${escapeHtml(j.worker_id)}` : ""}</div>
              <div class="progress-track"><div class="progress-bar" style="width:${j.progress || 0}%;"></div></div>
            </div>
          `;
        })
        .join("");

      if (hasRunning && !state.jobPollTimer) {
        state.jobPollTimer = setInterval(async () => {
          await refreshJobs();
          await refreshCorpusStats();
        }, 2000);
      } else if (!hasRunning && state.jobPollTimer) {
        clearInterval(state.jobPollTimer);
        state.jobPollTimer = null;
        refreshCorpusStats();
        loadSuggestedQuestions();
      }
    } catch {
      // ignore
    }
  }

  async function loadSuggestedQuestions() {
    try {
      const res = await apiFetch("/api/questions?limit=8");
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

  // --- Chat / Streaming Q&A ------------------------------------------------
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

  function buildEvidenceHtml(data) {
    const sources = data.source_documents || [];
    const relQs = data.related_questions || [];
    const graphCtx = data.graph_context;
    const channelLabel = { question_vector: "Q2Q", document_vector: "Vector", bm25: "BM25" };

    const sourcesHtml = sources.length
      ? `
        <details class="evidence-details" open>
          <summary>检索证据 (${sources.length} 条文档片段)</summary>
          <div class="source-list">
            ${sources.map((s) => {
              const tags = (s.matched_via || []).map((m) => `<span class="badge badge-accent">${channelLabel[m] || m}</span>`).join("");
              const mp = [];
              if (s.rerank_score != null) mp.push(`Rerank ${s.rerank_score.toFixed(4)}`);
              if (s.rrf_score != null) mp.push(`RRF ${s.rrf_score.toFixed(4)}`);
              if (s.distance != null) mp.push(`L2 ${s.distance.toFixed(3)}`);
              if (s.bm25_score != null) mp.push(`BM25 ${s.bm25_score.toFixed(2)}`);
              return `
                <div class="source-card">
                  <div class="source-card-head">
                    <span class="source-id">${escapeHtml(s.source || s.id || "chunk")}</span>
                    <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">
                      ${tags}
                      ${mp.length ? `<span class="badge">${escapeHtml(mp.join(" · "))}</span>` : ""}
                    </div>
                  </div>
                  <div class="source-text">${escapeHtml(s.text)}</div>
                </div>`;
            }).join("")}
          </div>
        </details>`
      : "";

    const relQHtml = relQs.length
      ? `
        <details class="evidence-details">
          <summary>Q2Q 命中的关联问题 (${relQs.length})</summary>
          <div class="related-q-row">
            ${relQs.slice(0, 6).map((q) => {
              const qt = q.question || q.question_text || "";
              return qt ? `<button type="button" class="chip-btn" data-followup="${escapeHtml(qt)}">${escapeHtml(qt)}</button>` : "";
            }).join("")}
          </div>
        </details>`
      : "";

    const graphHtml = graphCtx && (graphCtx.entities?.length || graphCtx.relations?.length)
      ? `
        <details class="evidence-details">
          <summary>本体知识图谱上下文 (${graphCtx.entities?.length || 0} 实体 · ${graphCtx.relations?.length || 0} 关系)</summary>
          <div class="result-box">${escapeHtml(graphCtx.summary || JSON.stringify(graphCtx, null, 2))}</div>
        </details>`
      : "";

    return sourcesHtml + relQHtml + graphHtml;
  }

  function renderAssistantBubble(container, data) {
    const rd = data.routing_decision;
    const routeBadge = rd
      ? `<span class="badge" title="Nemotron Decision (${escapeHtml(rd.decision_ms || '?')}ms)">🧭 路由: ${[rd.use_bm25 && "BM25", rd.use_rerank && "Rerank", rd.use_graph && "Graph"].filter(Boolean).join("+") || "Vector"}</span>`
      : "";
    const gd = data.groundedness;
    const groundBadge = gd
      ? `<span class="badge ${gd.verdict === "grounded" ? "badge-ok" : ""}" title="Nemotron Groundedness (${escapeHtml(gd.decision_ms || '?')}ms)">${gd.verdict === "grounded" ? "✓ 忠实度已验证" : `⚠ ${escapeHtml(gd.verdict)}`} ${(Number(gd.confidence) * 100).toFixed(0)}%</span>`
      : "";

    container.innerHTML = `
      <div class="msg-bubble">
        <div class="msg-meta">
          <span class="badge badge-accent">BY_RAG_V2</span>
          ${data.latency_ms != null ? `<span class="badge">${data.latency_ms} ms</span>` : ""}
          ${data.cache_hit ? `<span class="badge badge-ok">⚡ Cache Hit</span>` : ""}
          ${data.graph_enhanced ? `<span class="badge badge-ok">✦ 本体图谱增强</span>` : ""}
          ${routeBadge}
          ${groundBadge}
          <button type="button" class="btn btn-ghost btn-sm copy-ans-btn" style="margin-left:auto;padding:2px 8px;font-size:11px;">复制答案</button>
        </div>
        <div class="answer-body">${renderMarkdown(data.answer)}</div>
        ${buildEvidenceHtml(data)}
      </div>
    `;
    container.querySelector(".copy-ans-btn")?.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(data.answer || ""); toast("已复制回答内容"); }
      catch { toast("复制失败", "err"); }
    });
    container.querySelectorAll("[data-followup]").forEach((btn) => {
      btn.addEventListener("click", () => { $("#query-input").value = btn.dataset.followup; submitQuery(); });
    });
    $("#chat-messages").scrollTop = $("#chat-messages").scrollHeight;
  }

  async function submitStreamingQuery(loadingEl, bodyObj) {
    const resp = await fetch("/api/query/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${state.token}`,
      },
      body: JSON.stringify(bodyObj),
    });
    if (!resp.ok) {
      const txt = await resp.text();
      try {
        const parsed = JSON.parse(txt);
        throw new Error(parsed.detail || txt || resp.statusText);
      } catch (parseErr) {
        if (parseErr instanceof SyntaxError) throw new Error(txt || resp.statusText);
        throw parseErr;
      }
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let metaData = { source_documents: [], related_questions: [], graph_context: null, graph_enhanced: false };
    let answerText = "";
    let initialized = false;

    const ensureStreamLayout = () => {
      if (initialized) return;
      initialized = true;
      loadingEl.innerHTML = `
        <div class="msg-bubble">
          <div class="msg-meta" id="stream-meta-bar">
            <span class="badge badge-accent">SSE 流式</span>
            ${metaData.graph_enhanced ? `<span class="badge badge-ok">✦ 本体图谱增强</span>` : ""}
          </div>
          <div class="answer-body" id="stream-answer-body"><div class="typing-dots"><span></span><span></span><span></span></div></div>
          <div id="stream-evidence">${buildEvidenceHtml(metaData)}</div>
        </div>
      `;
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
          ensureStreamLayout();
        } else if (evName === "delta") {
          ensureStreamLayout();
          answerText += payload.content || "";
          const ansEl = loadingEl.querySelector("#stream-answer-body");
          if (ansEl) ansEl.innerHTML = renderMarkdown(answerText);
          $("#chat-messages").scrollTop = $("#chat-messages").scrollHeight;
        } else if (evName === "done") {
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
  }

  function applyQueryMode(mode) {
    state.queryMode = mode;
    $$(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.qmode === mode));
    const summaryEl = $("#mode-summary-text");
    if (mode === "auto") {
      // Let Nemotron Decision truly decide BM25 / Rerank / Graph dynamically
      $("#opt-bm25").checked = false;
      $("#opt-graph").checked = false;
      $("#opt-rerank").checked = true;
      $("#opt-autoroute").checked = true;
      $("#opt-grounded").checked = true;
      $("#opt-stream").checked = true;
      $("#opt-topk").value = "5";
      summaryEl.textContent = "AI 自动调度检索通道、精排与事实核验（无需手动配置）";
    } else if (mode === "fast") {
      $("#opt-bm25").checked = false;
      $("#opt-graph").checked = false;
      $("#opt-rerank").checked = false;
      $("#opt-autoroute").checked = false;
      $("#opt-grounded").checked = false;
      $("#opt-stream").checked = false;
      $("#opt-topk").value = "3";
      summaryEl.textContent = "优先响应速度与两级缓存命中，适合快速查询";
    } else if (mode === "deep") {
      $("#opt-bm25").checked = Boolean(state.corpusStats?.bm25_available);
      $("#opt-graph").checked = true;
      $("#opt-rerank").checked = true;
      $("#opt-autoroute").checked = false;
      $("#opt-grounded").checked = true;
      $("#opt-stream").checked = true;
      $("#opt-topk").value = "8";
      summaryEl.textContent = "全通道最高精度：Q2Q + 向量 + BM25 + 精排 + 本体图谱 + 忠实度核验";
    } else {
      summaryEl.textContent = "自定义高级参数模式";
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
    const sendBtn = $("#query-send-btn");
    sendBtn.disabled = true;

    try {
      if (useStream) {
        await submitStreamingQuery(loadingEl, bodyObj);
      } else {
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
      sendBtn.disabled = false;
      input.focus();
    }
  }

  function bindChat() {
    applyQueryMode("auto");
    $$(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => applyQueryMode(btn.dataset.qmode));
    });
    $("#toggle-advanced-btn").addEventListener("click", () => {
      const panel = $("#composer-advanced");
      const opening = panel.classList.toggle("hidden") === false;
      $("#toggle-advanced-btn").textContent = opening ? "⚙ 收起高级" : "⚙ 高级";
    });
    ["#opt-bm25", "#opt-rerank", "#opt-graph", "#opt-autoroute", "#opt-grounded", "#opt-stream", "#opt-topk"].forEach((sel) => {
      $(sel)?.addEventListener("change", () => {
        state.queryMode = "custom";
        $$(".mode-btn").forEach((b) => b.classList.remove("active"));
        $("#mode-summary-text").textContent = "自定义高级参数模式";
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

  // --- Corpus Upload, Async Jobs & URL Ingestion ---------------------------
  function renderSelectedFiles() {
    const queue = $("#selected-files-list");
    $("#build-submit-btn").disabled = state.selectedFiles.length === 0;
    if (!state.selectedFiles.length) { queue.innerHTML = ""; return; }
    queue.innerHTML = state.selectedFiles
      .map((f, i) => `
        <div class="file-row">
          <span>📎 ${escapeHtml(f.name)} <span class="muted">(${formatBytes(f.size)})</span></span>
          <button type="button" class="icon-btn" data-remove-file="${i}" title="移除">✕</button>
        </div>`)
      .join("");
    queue.querySelectorAll("[data-remove-file]").forEach((btn) => {
      btn.addEventListener("click", () => { state.selectedFiles.splice(Number(btn.dataset.removeFile), 1); renderSelectedFiles(); });
    });
  }

  function addFiles(fileList) {
    const allowed = [".txt", ".md", ".pdf", ".docx", ".csv"];
    for (const file of fileList) {
      const ext = "." + (file.name.split(".").pop() || "").toLowerCase();
      if (!allowed.includes(ext)) { toast(`不支持的文件格式: ${file.name}`, "err"); continue; }
      if (state.selectedFiles.some((f) => f.name === file.name)) { toast(`已存在同名文件: ${file.name}`, "err"); continue; }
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

    $("#build-submit-btn").addEventListener("click", async () => {
      if (!state.selectedFiles.length) return;
      const btn = $("#build-submit-btn");
      const box = $("#build-result");
      const asyncMode = $("#build-async-mode").checked;
      btn.disabled = true;
      btn.textContent = asyncMode ? "正在提交异步任务..." : "正在分块、生成 Q2Q 问题并向量化...";
      box.classList.add("hidden");

      try {
        const fd = new FormData();
        state.selectedFiles.forEach((f) => fd.append("files", f));
        fd.append("chunk_sizes", $("#build-chunk-sizes").value.trim().slice(0, 64) || "1000");
        fd.append("use_bm25", $("#build-use-bm25").checked ? "true" : "false");

        if (asyncMode) {
          fd.append("also_build_graph", $("#build-also-graph").checked ? "true" : "false");
          const job = await apiFetch("/api/jobs/build", { method: "POST", body: fd });
          box.textContent = `异步任务已提交 (Job ID: ${job.job_id})\n右侧「最近后台任务」将实时刷新进度。`;
          box.classList.remove("hidden");
          state.selectedFiles = [];
          renderSelectedFiles();
          await refreshJobs();
          toast("异步构建任务已入队！");
        } else {
          const res = await apiFetch("/api/build", { method: "POST", body: fd });
          let summary = `${res.status}\n${JSON.stringify(res.detail, null, 2)}`;
          if ($("#build-also-graph").checked) {
            btn.textContent = "正在按 Ontology 同步抽取知识图谱...";
            for (const f of state.selectedFiles) {
              const gfd = new FormData();
              gfd.append("file", f);
              gfd.append("chunk_size", "4000");
              try {
                const gres = await apiFetch("/graph/build-file", { method: "POST", body: gfd });
                summary += `\n\n[图谱 ${f.name}] Ontology:${gres.ontology_name} · 实体:${gres.unique_entities} · 关系:${gres.unique_relations}`;
              } catch (gerr) {
                summary += `\n\n[图谱 ${f.name}] 失败: ${gerr.message}`;
              }
            }
          }
          box.textContent = summary;
          box.classList.remove("hidden");
          state.selectedFiles = [];
          renderSelectedFiles();
          await refreshCorpusStats();
          loadSuggestedQuestions();
          toast("知识库构建/更新成功！");
        }
      } catch (err) {
        box.textContent = `构建失败: ${err.message}`;
        box.classList.remove("hidden");
        toast(`构建失败: ${err.message}`, "err");
      } finally {
        btn.textContent = "开始构建 / 增量更新索引";
        btn.disabled = state.selectedFiles.length === 0;
      }
    });

    $("#url-build-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = $("#url-submit-btn");
      const box = $("#url-result");
      btn.disabled = true;
      btn.textContent = "抓取并入库中...";
      try {
        const res = await apiFetch("/api/build-url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url: $("#url-input").value.trim(),
            chunk_sizes: $("#build-chunk-sizes").value.trim().slice(0, 64) || "1000",
            use_bm25: $("#build-use-bm25").checked,
            also_build_graph: $("#url-also-graph").checked,
          }),
        });
        box.textContent = `${res.status}\n${JSON.stringify(res.detail, null, 2)}`;
        box.classList.remove("hidden");
        $("#url-input").value = "";
        await refreshCorpusStats();
        loadSuggestedQuestions();
        toast("网页抓取并入库成功！");
      } catch (err) {
        box.textContent = `抓取失败: ${err.message}`;
        box.classList.remove("hidden");
        toast(err.message, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "抓取并入库";
      }
    });

    $("#refresh-corpus-btn").addEventListener("click", refreshCorpusStats);
    $("#refresh-jobs-btn").addEventListener("click", refreshJobs);
    $("#run-consistency-btn").addEventListener("click", async () => {
      const box = $("#corpus-consistency-box");
      try {
        const res = await apiFetch("/api/consistency");
        box.textContent = `${res.message}\n\n${(res.core_logic_report || []).join("\n")}`;
        box.classList.remove("hidden");
      } catch (err) { toast(err.message, "err"); }
    });
    $("#clear-corpus-btn").addEventListener("click", async () => {
      if (!confirm("确定清空当前租户的所有向量索引、BM25 模型与已上传文档吗？")) return;
      try {
        const res = await apiFetch("/api/corpus", { method: "DELETE" });
        toast(res.status || "知识库已清空");
        await refreshCorpusStats();
        loadSuggestedQuestions();
      } catch (err) { toast(err.message, "err"); }
    });
  }

  // --- Knowledge Graph, Interactive Canvas, Ontology & Dedup ---------------
  async function initGraphView() {
    await Promise.all([refreshGraphHealth(), loadOntologyData(), refreshGraphStats(), refreshGraphSources()]);
    loadFullGraph();
  }

  async function refreshGraphHealth() {
    const badge = $("#neo4j-badge");
    try {
      const h = await apiFetch("/graph/health");
      badge.textContent = h.neo4j_available ? "● Neo4j 在线" : "○ Neo4j 离线（已优雅降级）";
      badge.className = `badge ${h.neo4j_available ? "badge-ok" : ""}`;
    } catch {
      badge.textContent = "○ Neo4j 状态未知";
    }
  }

  async function refreshGraphStats() {
    try {
      const stats = await apiFetch("/graph/stats");
      if (stats.neo4j_available === false) {
        $("#graph-kpi-entities").textContent = "离线";
        $("#graph-kpi-relations").textContent = "离线";
        return;
      }
      $("#graph-kpi-entities").textContent = stats.total_entities;
      $("#graph-kpi-relations").textContent = stats.total_relations;
    } catch {
      $("#graph-kpi-entities").textContent = "N/A";
      $("#graph-kpi-relations").textContent = "N/A";
    }
  }

  async function refreshGraphSources() {
    try {
      const res = await apiFetch("/graph/documents");
      const sources = res.sources || [];
      const sel = $("#graph-filter-source");
      const prev = sel.value;
      sel.innerHTML = `<option value="">全部文档来源 (${sources.length})</option>` +
        sources.map((s) => `<option value="${escapeHtml(s.source)}">${escapeHtml(s.source)} (${s.entity_count})</option>`).join("");
      sel.value = prev;

      const listEl = $("#graph-sources-list");
      listEl.innerHTML = sources.length
        ? sources.map((s) => `
            <div class="indexed-item">
              <span>📚 ${escapeHtml(s.source)} <span class="badge">${s.entity_count} 实体</span></span>
              <button type="button" class="btn btn-danger btn-sm" data-del-source="${escapeHtml(s.source)}">删除</button>
            </div>`).join("")
        : `<div class="muted">暂无图谱文档来源</div>`;

      listEl.querySelectorAll("[data-del-source]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const src = btn.dataset.delSource;
          if (!confirm(`确定删除来源「${src}」的图谱关系与孤立实体吗？`)) return;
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

  // Lightweight deterministic force-directed layout for smooth full-graph visualization
  function computeForceLayout(entities, relations, width, height) {
    const pos = {};
    const n = entities.length;
    const cx = width / 2;
    const cy = height / 2;
    const initR = Math.min(width, height) * 0.34;

    entities.forEach((e, i) => {
      const a = (2 * Math.PI * i) / Math.max(1, n);
      pos[e.name] = { x: cx + initR * Math.cos(a), y: cy + initR * Math.sin(a), vx: 0, vy: 0 };
    });

    if (n <= 1) return pos;
    const iterations = n > 80 ? 35 : 65;
    const area = width * height;
    const k = Math.sqrt(area / Math.max(1, n)) * 0.68;

    for (let it = 0; it < iterations; it++) {
      for (let i = 0; i < n; i++) {
        const p1 = pos[entities[i].name];
        for (let j = i + 1; j < n; j++) {
          const p2 = pos[entities[j].name];
          const dx = p1.x - p2.x || 0.01;
          const dy = p1.y - p2.y || 0.01;
          const dist = Math.sqrt(dx * dx + dy * dy) || 1;
          const rep = (k * k) / dist;
          const fx = (dx / dist) * rep * 0.08;
          const fy = (dy / dist) * rep * 0.08;
          p1.vx += fx; p1.vy += fy;
          p2.vx -= fx; p2.vy -= fy;
        }
      }
      for (const rel of relations) {
        const p1 = pos[rel.source];
        const p2 = pos[rel.target];
        if (!p1 || !p2) continue;
        const dx = p2.x - p1.x;
        const dy = p2.y - p1.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const att = (dist * dist) / Math.max(1, k) * 0.012;
        const fx = (dx / dist) * att;
        const fy = (dy / dist) * att;
        p1.vx += fx; p1.vy += fy;
        p2.vx -= fx; p2.vy -= fy;
      }
      for (const e of entities) {
        const p = pos[e.name];
        // Gentle gravity to center
        p.vx += (cx - p.x) * 0.015;
        p.vy += (cy - p.y) * 0.015;
        p.x = Math.max(40, Math.min(width - 40, p.x + Math.max(-25, Math.min(25, p.vx))));
        p.y = Math.max(40, Math.min(height - 40, p.y + Math.max(-25, Math.min(25, p.vy))));
        p.vx *= 0.6; p.vy *= 0.6;
      }
    }
    return pos;
  }

  function renderInteractiveGraph(title, entities, relations, colorMap = {}, centerName = null) {
    const stage = $("#graph-svg-stage");
    $("#graph-canvas-title").textContent = title;

    if (!entities.length) {
      stage.innerHTML = `<div class="muted center-placeholder">暂无可展示的图谱节点（请先上传文档构图、文本构图或导入旧图谱）</div>`;
      return;
    }

    const width = 820;
    const height = 460;
    const positions = computeForceLayout(entities, relations, width, height);
    state.graphTransform = { x: 0, y: 0, scale: 1 };

    const edgesSvg = relations.map((r) => {
      const p1 = positions[r.source];
      const p2 = positions[r.target];
      if (!p1 || !p2) return "";
      const mx = (p1.x + p2.x) / 2;
      const my = (p1.y + p2.y) / 2;
      const ex1 = escapeHtml(p1.x.toFixed(1));
      const ey1 = escapeHtml(p1.y.toFixed(1));
      const ex2 = escapeHtml(p2.x.toFixed(1));
      const ey2 = escapeHtml(p2.y.toFixed(1));
      return `
        <g>
          <line x1="${ex1}" y1="${ey1}" x2="${ex2}" y2="${ey2}" stroke="rgba(148,163,184,0.42)" stroke-width="1.4" />
          <text x="${escapeHtml(mx.toFixed(1))}" y="${escapeHtml((my - 3).toFixed(1))}" fill="#94a3b8" font-size="9.5" text-anchor="middle">${escapeHtml(r.relation)}</text>
        </g>`;
    }).join("");

    const nodesSvg = entities.map((e) => {
      const p = positions[e.name];
      const isCenter = centerName && e.name === centerName;
      const deg = e.degree || 1;
      const r = isCenter ? 22 : Math.max(12, Math.min(22, 10 + Math.sqrt(deg) * 3.5));
      const color = safeColor(colorMap[e.type]);
      const cx = escapeHtml(p.x.toFixed(1));
      const cy = escapeHtml(p.y.toFixed(1));
      return `
        <g class="graph-node" data-entity="${escapeHtml(e.name)}" style="cursor:pointer;">
          <circle cx="${cx}" cy="${cy}" r="${escapeHtml(r.toFixed(1))}" fill="${color}" fill-opacity="${isCenter ? 0.96 : 0.82}" stroke="#fff" stroke-width="${isCenter ? 2.5 : 1.1}" />
          <text x="${cx}" y="${escapeHtml((p.y + r + 13).toFixed(1))}" fill="var(--text-strong)" font-size="11" font-weight="${isCenter ? 700 : 500}" text-anchor="middle">${escapeHtml(e.name)}</text>
        </g>`;
    }).join("");

    stage.innerHTML = `<svg id="graph-svg" viewBox="0 0 ${escapeHtml(width)} ${escapeHtml(height)}" xmlns="http://www.w3.org/2000/svg"><g id="graph-viewport">${edgesSvg}${nodesSvg}</g></svg>`;

    const svg = $("#graph-svg");
    const viewport = $("#graph-viewport");
    const applyTransform = () => {
      const { x, y, scale } = state.graphTransform;
      viewport.setAttribute("transform", `translate(${x},${y}) scale(${scale})`);
    };

    // Mouse wheel zoom & pointer-captured drag pan (no leaked window listeners)
    svg.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.12 : 0.89;
      state.graphTransform.scale = Math.max(0.35, Math.min(3.5, state.graphTransform.scale * factor));
      applyTransform();
    }, { passive: false });

    let dragging = false, startX = 0, startY = 0;
    svg.addEventListener("pointerdown", (ev) => {
      if (ev.target.closest(".graph-node")) return;
      dragging = true;
      startX = ev.clientX - state.graphTransform.x;
      startY = ev.clientY - state.graphTransform.y;
      try { svg.setPointerCapture(ev.pointerId); } catch { /* ignore */ }
    });
    svg.addEventListener("pointermove", (ev) => {
      if (!dragging) return;
      state.graphTransform.x = ev.clientX - startX;
      state.graphTransform.y = ev.clientY - startY;
      applyTransform();
    });
    svg.addEventListener("pointerup", () => { dragging = false; });
    svg.addEventListener("pointercancel", () => { dragging = false; });

    const byName = Object.fromEntries(entities.map((e) => [e.name, e]));
    stage.querySelectorAll(".graph-node").forEach((node) => {
      node.addEventListener("click", () => {
        const name = node.dataset.entity;
        const info = byName[name] || { name };
        const rels = relations.filter((r) => r.source === name || r.target === name);
        const inspector = $("#graph-inspector");
        inspector.classList.remove("hidden");
        const aliasLine = info.aliases?.length ? `<span class="badge">别名: ${escapeHtml(info.aliases.join(", "))}</span>` : "";
        const attrPairs = Object.entries(info.attributes || {});
        const attrLine = attrPairs.length ? `<div class="muted" style="margin-top:4px;">属性：${escapeHtml(attrPairs.map(([k, v]) => `${k}=${v}`).join(" · "))}</div>` : "";
        inspector.innerHTML = `
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
            <div>
              <strong>${escapeHtml(name)}</strong>
              <span class="badge badge-accent">${escapeHtml(info.type || "Concept")}</span>
              ${aliasLine}
            </div>
            <button type="button" class="btn btn-primary btn-sm" id="expand-node-btn">展开邻居</button>
          </div>
          ${info.description ? `<div style="margin-top:4px;">${escapeHtml(info.description)}</div>` : ""}
          ${attrLine}
          <div style="margin-top:6px;display:flex;flex-direction:column;gap:3px;">
            ${rels.slice(0, 15).map((r) => `<div><code>${escapeHtml(r.source)}</code> —[${escapeHtml(r.relation)}]→ <code>${escapeHtml(r.target)}</code></div>`).join("")}
          </div>
        `;
        $("#expand-node-btn")?.addEventListener("click", () => loadEntityNeighborhood(name));
      });
    });
  }

  async function loadFullGraph() {
    const source = $("#graph-filter-source").value;
    const entityType = $("#graph-filter-type").value;
    const qs = new URLSearchParams({ limit: "120" });
    if (source) qs.set("source", source);
    if (entityType) qs.set("entity_type", entityType);
    try {
      const data = await apiFetch(`/graph/data?${qs.toString()}`);
      if (!data.neo4j_available) {
        $("#graph-svg-stage").innerHTML = `<div class="muted center-placeholder">Neo4j 当前未运行，已启用优雅降级（不影响向量/BM25 混合问答）</div>`;
        return;
      }
      renderInteractiveGraph(
        `全图视图 (${data.node_count} 节点 · ${data.edge_count} 关系)`,
        data.entities || [],
        data.relations || [],
        data.color_map || {},
      );
    } catch (err) {
      toast(`加载全图失败: ${err.message}`, "err");
    }
  }

  async function loadEntityNeighborhood(entityName) {
    const depth = parseInt($("#graph-depth-select").value, 10) || 1;
    try {
      const res = await apiFetch(`/graph/entity/${encodeURIComponent(entityName)}/neighbors?depth=${depth}`);
      const colorMap = {};
      (state.ontology?.entity_types || []).forEach((e) => { colorMap[e.name] = safeColor(e.color); colorMap[e.label] = safeColor(e.color); });
      renderInteractiveGraph(`实体邻居 · ${entityName} (${depth}跳)`, res.entities || [], res.relations || [], colorMap, entityName);
    } catch (err) { toast(`加载邻居失败: ${err.message}`, "err"); }
  }

  // --- Ontology UI ---------------------------------------------------------
  async function loadOntologyData() {
    try {
      const [ont, presetsRes] = await Promise.all([
        apiFetch("/graph/ontology"),
        apiFetch("/graph/ontology/presets"),
      ]);
      state.ontology = ont;
      $("#ontology-json-editor").value = JSON.stringify(ont, null, 2);

      // Update type filter dropdown & KPI badge
      const typeSel = $("#graph-filter-type");
      const prevType = typeSel.value;
      typeSel.innerHTML = `<option value="">全部实体类型</option>` +
        (ont.entity_types || []).map((e) => `<option value="${escapeHtml(e.name)}">${escapeHtml(e.name)} (${escapeHtml(e.label)})</option>`).join("");
      typeSel.value = prevType;

      $("#graph-kpi-types").innerHTML = `<span class="badge badge-accent">${escapeHtml(ont.name)} v${escapeHtml(ont.version)}</span>` +
        (ont.entity_types || []).slice(0, 6).map((e) => `<span class="badge"><span class="color-dot" style="background:${safeColor(e.color)}"></span>${escapeHtml(e.label)}</span>`).join("");

      $("#ontology-visual-summary").innerHTML = `
        <div class="muted">实体类型 (${ont.entity_types.length})</div>
        <div class="schema-chips">
          ${ont.entity_types.map((e) => `<span class="badge"><span class="color-dot" style="background:${safeColor(e.color)}"></span>${escapeHtml(e.name)} · ${escapeHtml(e.label)}</span>`).join("")}
        </div>
        <div class="muted">关系类型 & Domain/Range (${ont.relation_types.length})</div>
        <div class="schema-chips">
          ${ont.relation_types.map((r) => {
            const dr = (r.source_types?.length || r.target_types?.length)
              ? ` (${(r.source_types || ["*"]).join("/") || "*"}→${(r.target_types || ["*"]).join("/") || "*"})`
              : "";
            return `<span class="badge">${escapeHtml(r.name)}${escapeHtml(dr)}</span>`;
          }).join("")}
        </div>
      `;

      const presets = presetsRes.presets || [];
      $("#ontology-presets-grid").innerHTML = presets.map((p) => `
        <div class="preset-card ${p.name === ont.name ? "active" : ""}">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong>${escapeHtml(p.name)}</strong>
            <span class="badge">${p.entity_type_count}实体 / ${p.relation_type_count}关系</span>
          </div>
          <div class="muted">${escapeHtml(p.description)}</div>
          <button type="button" class="btn btn-ghost btn-sm" data-apply-preset="${escapeHtml(p.name)}" style="margin-top:auto;">
            ${p.name === ont.name ? "当前已激活" : "切换为此本体"}
          </button>
        </div>
      `).join("");

      $$("[data-apply-preset]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            await apiFetch(`/graph/ontology/presets/${encodeURIComponent(btn.dataset.applyPreset)}`, { method: "POST" });
            toast(`已切换至 ${btn.dataset.applyPreset} 本体预设`);
            await loadOntologyData();
          } catch (err) { toast(err.message, "err"); }
        });
      });
    } catch (err) {
      toast(`加载本体配置失败: ${err.message}`, "err");
    }
  }

  // --- Entity Dedup UI -----------------------------------------------------
  async function scanDedupCandidates() {
    const threshold = $("#dedup-threshold").value;
    const listEl = $("#dedup-results-list");
    listEl.innerHTML = `<div class="muted">正在使用字符倒排索引扫描当前租户重复实体...</div>`;
    try {
      const res = await apiFetch(`/graph/dedup/candidates?min_similarity=${threshold}&max_results=50`);
      if (!res.neo4j_available) {
        listEl.innerHTML = `<div class="muted">Neo4j 离线，无法执行实体去重扫描。</div>`;
        return;
      }
      const candidates = res.candidates || [];
      if (!candidates.length) {
        listEl.innerHTML = `<div class="muted">未发现相似度 ≥ ${threshold} 的重复实体候选，图谱非常干净！</div>`;
        return;
      }
      listEl.innerHTML = candidates.map((c, idx) => `
        <div class="dedup-card" data-pair-idx="${idx}">
          <div class="dedup-head">
            <div>
              <span class="badge badge-accent">${escapeHtml(c.match_type)}</span>
              <span class="badge badge-ok">相似度 ${(c.similarity_score * 100).toFixed(1)}%</span>
            </div>
            <div class="dedup-actions">
              <button type="button" class="btn btn-ghost btn-sm" data-confirm-idx="${idx}">LLM 智能复核</button>
              <button type="button" class="btn btn-primary btn-sm" data-merge-idx="${idx}">保留「${escapeHtml(c.entity1.name)}」并合并</button>
            </div>
          </div>
          <div class="dedup-pair">
            <div class="dedup-entity">
              <strong>${escapeHtml(c.entity1.name)}</strong> <span class="badge">${escapeHtml(c.entity1.type)}</span> <span class="badge">${c.entity1.rel_count} 关系</span>
              <div class="muted" style="margin-top:4px;">${escapeHtml(c.entity1.description || "无描述")}</div>
            </div>
            <div class="dedup-entity">
              <strong>${escapeHtml(c.entity2.name)}</strong> <span class="badge">${escapeHtml(c.entity2.type)}</span> <span class="badge">${c.entity2.rel_count} 关系</span>
              <div class="muted" style="margin-top:4px;">${escapeHtml(c.entity2.description || "无描述")}</div>
            </div>
          </div>
          <div class="result-box hidden" id="dedup-llm-${idx}"></div>
        </div>
      `).join("");

      listEl.querySelectorAll("[data-confirm-idx]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const i = Number(btn.dataset.confirmIdx);
          const pair = candidates[i];
          const out = $(`#dedup-llm-${i}`);
          btn.disabled = true;
          try {
            const verdict = await apiFetch("/graph/dedup/confirm", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ entity1: pair.entity1, entity2: pair.entity2 }),
            });
            out.textContent = `${verdict.are_duplicates ? "✅ 判定为同一实体" : "❌ 建议不合并"} (置信度 ${(verdict.confidence * 100).toFixed(0)}%)\n推荐名称: ${verdict.suggested_name}\n理由: ${verdict.reasoning}`;
            out.classList.remove("hidden");
          } catch (err) { toast(err.message, "err"); }
          finally { btn.disabled = false; }
        });
      });

      listEl.querySelectorAll("[data-merge-idx]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const i = Number(btn.dataset.mergeIdx);
          const pair = candidates[i];
          btn.disabled = true;
          try {
            const resMerge = await apiFetch("/graph/dedup/merge", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                surviving_name: pair.entity1.name,
                merged_name: pair.entity2.name,
                merge_description: true,
              }),
            });
            toast(resMerge.message || "合并成功");
            btn.closest(".dedup-card")?.remove();
            refreshGraphStats();
          } catch (err) {
            toast(err.message, "err");
            btn.disabled = false;
          }
        });
      });
    } catch (err) {
      listEl.innerHTML = `<div class="inline-error">${escapeHtml(err.message)}</div>`;
    }
  }

  function bindGraph() {
    $$(".sub-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        $$(".sub-tab").forEach((t) => t.classList.remove("active"));
        $$(".sub-pane").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        $(`#gtab-${tab.dataset.gtab}`).classList.add("active");
      });
    });

    $("#refresh-graph-all-btn").addEventListener("click", initGraphView);
    $("#load-full-graph-btn").addEventListener("click", loadFullGraph);
    $("#reset-zoom-btn").addEventListener("click", () => {
      state.graphTransform = { x: 0, y: 0, scale: 1 };
      const vp = $("#graph-viewport");
      if (vp) vp.setAttribute("transform", "translate(0,0) scale(1)");
    });

    $("#graph-search-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const kw = $("#graph-search-input").value.trim();
      const box = $("#graph-search-results");
      box.innerHTML = `<div class="muted">搜索中...</div>`;
      try {
        const res = await apiFetch(`/graph/search?keyword=${encodeURIComponent(kw)}&limit=20`);
        if (!res.entities?.length) { box.innerHTML = `<div class="muted">未找到匹配实体</div>`; return; }
        box.innerHTML = res.entities.map((ent) => `
          <button type="button" class="entity-item" data-open-entity="${escapeHtml(ent.name)}">
            <span>${escapeHtml(ent.name)}</span>
            <span class="badge">${escapeHtml(ent.type || "Concept")}</span>
          </button>`).join("");
        box.querySelectorAll("[data-open-entity]").forEach((btn) => {
          btn.addEventListener("click", () => loadEntityNeighborhood(btn.dataset.openEntity));
        });
      } catch (err) { box.innerHTML = `<div class="inline-error" style="margin:0;">${escapeHtml(err.message)}</div>`; }
    });

    $("#graph-path-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const from = $("#path-from").value.trim();
      const to = $("#path-to").value.trim();
      const maxDepth = $("#path-depth").value;
      const box = $("#graph-path-result");
      try {
        const res = await apiFetch(`/graph/path?from_entity=${encodeURIComponent(from)}&to_entity=${encodeURIComponent(to)}&max_depth=${maxDepth}`);
        box.classList.remove("hidden");
        if (!res.found || !res.path) { box.textContent = `未找到 ${from} 到 ${to} 的路径（最大 ${maxDepth} 跳）。`; return; }
        const nodes = res.path.nodes || [];
        const rels = res.path.relations || [];
        box.textContent = `找到路径：\n${nodes.map((n, i) => (rels[i] ? `${n.name} --[${rels[i].type}]--> ` : n.name)).join("")}`;
      } catch (err) { box.classList.remove("hidden"); box.textContent = `路径查询失败: ${err.message}`; }
    });

    $("#graph-build-text-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = $("#graph-build-text-btn");
      btn.disabled = true;
      btn.textContent = "按 Ontology 抽取中...";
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
        toast(`写入成功 [${res.ontology_name}]: ${res.unique_entities} 实体, ${res.unique_relations} 关系`);
        $("#graph-text-input").value = "";
        initGraphView();
      } catch (err) { toast(`构图失败: ${err.message}`, "err"); }
      finally { btn.disabled = false; btn.textContent = "抽取并写入图谱"; }
    });

    $("#save-ontology-btn").addEventListener("click", async () => {
      try {
        const parsed = JSON.parse($("#ontology-json-editor").value);
        await apiFetch("/graph/ontology", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(parsed),
        });
        toast("Ontology 已校验并保存生效！");
        await loadOntologyData();
      } catch (err) { toast(`保存失败: ${err.message}`, "err"); }
    });

    $("#ontology-suggest-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = $("#ontology-suggest-btn");
      btn.disabled = true;
      btn.textContent = "AI 正在分析领域并设计 Ontology...";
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
        toast("已生成推荐 Ontology，预览确认后点击「校验并保存本体」即可应用！");
      } catch (err) { toast(err.message, "err"); }
      finally { btn.disabled = false; btn.textContent = "AI 生成推荐 Ontology"; }
    });

    $("#audit-ontology-btn").addEventListener("click", async () => {
      const box = $("#ontology-audit-box");
      try {
        const res = await apiFetch("/graph/ontology/audit");
        box.textContent = JSON.stringify(res, null, 2);
        box.classList.remove("hidden");
        toast(`本体合规度评分：${res.compliance_score}%`);
      } catch (err) {
        box.textContent = `审计失败: ${err.message}`;
        box.classList.remove("hidden");
      }
    });

    $("#dedup-scan-btn").addEventListener("click", scanDedupCandidates);

    $("#clear-graph-btn").addEventListener("click", async () => {
      if (!confirm("确定清空当前租户的全部 Neo4j 知识图谱实体和关系吗？")) return;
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
        box.textContent = JSON.stringify(res, null, 2);
        box.classList.remove("hidden");
        toast(res.message || "迁移完成");
        refreshGraphStats();
        refreshGraphSources();
      } catch (err) {
        box.textContent = `迁移失败: ${err.message}`;
        box.classList.remove("hidden");
      } finally { btn.disabled = false; }
    });
  }

  // --- Cluster Topology, Metrics & Tenant Team -----------------------------
  async function refreshClusterAndMetrics() {
    try {
      const [c, m] = await Promise.all([apiFetch("/api/cluster/status"), apiFetch("/api/metrics")]);
      const models = c.models || {};
      const clusterCards = [
        ["LLM 生成模型", `${models.llm?.provider || "-"} · ${(models.llm?.model || "未配置").split("/").pop()}`],
        ["Embedding 模型", `${models.embedding?.provider || "-"} · ${(models.embedding?.model || "-").split("/").pop()}`],
        ["Cross-Encoder 精排", models.reranker?.configured ? (models.reranker.model || "已启用").split("/").pop() : "未配置"],
        ["Decision 决策模型", models.decision?.configured ? "Nemotron-3.5-8B" : "未配置"],
        ["缓存架构 / 命中率", `${c.cache?.backend || "l1"} · ${((c.cache?.query_cache?.hit_rate ?? 0) * 100).toFixed(1)}%`],
        ["任务队列 / Neo4j", `${c.job_queue_backend || "local"} · ${c.neo4j?.reachable ? "在线" : "离线"}`],
      ];
      $("#cluster-grid").innerHTML = clusterCards
        .map(([l, v]) => `<div class="kpi-card"><div class="kpi-label">${escapeHtml(l)}</div><div class="kpi-value" style="font-size:17px;">${escapeHtml(v)}</div></div>`)
        .join("");

      const workers = c.workers || [];
      $("#workers-list").innerHTML = workers.length
        ? workers.map((w) => `<div class="indexed-item"><span>⚙ ${escapeHtml(w.worker_id)} <span class="muted">(${escapeHtml(w.mode)})</span></span><span class="badge badge-ok">${escapeHtml(w.status)}</span></div>`).join("")
        : `<div class="muted">暂无在线 Worker</div>`;

      const metricCards = [
        ["API 请求总数", m.rag_request_total?.value ?? 0],
        ["请求错误数", m.rag_request_errors_total?.value ?? 0],
        ["平均请求耗时", `${((m.rag_request_duration_seconds?.mean ?? 0) * 1000).toFixed(1)} ms`],
        ["平均检索耗时", `${((m.rag_retrieval_duration_seconds?.mean ?? 0) * 1000).toFixed(1)} ms`],
        ["LLM Token 消耗", m.rag_llm_tokens_total?.value ?? 0],
        ["活跃租户数", m.rag_active_tenants?.value ?? 0],
      ];
      $("#metrics-grid").innerHTML = metricCards
        .map(([l, v]) => `<div class="kpi-card"><div class="kpi-label">${escapeHtml(l)}</div><div class="kpi-value">${escapeHtml(v)}</div></div>`)
        .join("");
    } catch (err) {
      toast(`获取集群与指标失败: ${err.message}`, "err");
    }
  }

  async function refreshTenantUsers() {
    try {
      const res = await apiFetch("/api/tenant/users");
      $("#tenant-header-meta").textContent = `租户: ${res.tenant_name || res.tenant_id} (${res.users.length} 名成员)`;
      $("#tenant-users-list").innerHTML = res.users
        .map((u) => `<div class="indexed-item"><span>👤 ${escapeHtml(u.username)}</span><span class="badge ${u.is_active ? "badge-ok" : ""}">${u.is_active ? "Active" : "Disabled"}</span></div>`)
        .join("");
    } catch (err) { toast(err.message, "err"); }
  }

  function bindSystem() {
    $("#refresh-metrics-btn").addEventListener("click", refreshClusterAndMetrics);
    $("#sys-consistency-btn").addEventListener("click", async () => {
      const out = $("#sys-consistency-output");
      try {
        const res = await apiFetch("/api/consistency");
        out.textContent = `${res.message}\n\n${(res.core_logic_report || []).join("\n")}`;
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
  bindCorpus();
  bindGraph();
  bindSystem();
  bootstrapSession();
})();
