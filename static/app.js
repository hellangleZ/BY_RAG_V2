/* BY_RAG_V2 — Web Console Client (Zero Dependencies) */
(() => {
  const TOKEN_KEY = "by_rag_v2_token";
  const THEME_KEY = "by_rag_v2_theme";

  const state = {
    token: localStorage.getItem(TOKEN_KEY) || "",
    user: null,
    authMode: "login",
    corpusStats: null,
    selectedFiles: [],
    chatHistory: [],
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
    // Code blocks
    let html = escaped.replace(/```([\s\S]*?)```/g, (_, code) => `<pre><code>${code.trim()}</code></pre>`);
    // Inline code
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Bold
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    // Headings & lists line by line
    const lines = html.split("\n");
    const out = [];
    let inList = false;
    for (const raw of lines) {
      const line = raw.trim();
      if (/^[-*•]\s+/.test(line)) {
        if (!inList) {
          out.push("<ul>");
          inList = true;
        }
        out.push(`<li>${line.replace(/^[-*•]\s+/, "")}</li>`);
      } else if (/^\d+\.\s+/.test(line)) {
        if (!inList) {
          out.push("<ul>");
          inList = true;
        }
        out.push(`<li>${line.replace(/^\d+\.\s+/, "")}</li>`);
      } else {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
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
    if (state.token) {
      headers.set("Authorization", `Bearer ${state.token}`);
    }
    const resp = await fetch(path, { ...options, headers });
    if (resp.status === 401 && state.token && !path.includes("/api/auth/")) {
      logout("登录凭证已过期，请重新登录");
      throw new Error("Unauthorized");
    }
    const contentType = resp.headers.get("content-type") || "";
    const data = contentType.includes("application/json") ? await resp.json() : await resp.text();
    if (!resp.ok) {
      const detail = typeof data === "object" && data?.detail ? data.detail : String(data || resp.statusText);
      throw new Error(detail);
    }
    return data;
  }

  // --- Theme ---------------------------------------------------------------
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
    showAuthScreen();
    if (msg) toast(msg, "err");
  }

  function updatePasswordHints() {
    const pw = $("#auth-password").value;
    const checks = {
      len: pw.length >= 8,
      upper: /[A-Z]/.test(pw),
      lower: /[a-z]/.test(pw),
      digit: /\d/.test(pw),
    };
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
            body: JSON.stringify({
              username,
              password,
              tenant_name: tenantName || undefined,
            }),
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
    if (!state.token) {
      showAuthScreen();
      return;
    }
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
    if (viewName === "corpus") refreshCorpusStats();
    if (viewName === "graph") refreshGraphStats();
    if (viewName === "system") {
      refreshMetrics();
      refreshTenantUsers();
    }
  }

  function bindNavigation() {
    $$(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    $$("[data-goto-view]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.gotoView));
    });
    $("#logout-btn").addEventListener("click", () => logout("已退出登录"));
    $("#theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
    });
    $("#copy-tenant-btn").addEventListener("click", async () => {
      if (!state.user) return;
      try {
        await navigator.clipboard.writeText(state.user.tenant_id);
        toast("已复制完整 Tenant ID");
      } catch {
        toast(state.user.tenant_id);
      }
    });
  }

  // --- Corpus Stats & Suggested Questions ----------------------------------
  async function refreshCorpusStats() {
    try {
      const stats = await apiFetch("/api/corpus/stats");
      state.corpusStats = stats;

      $("#nav-corpus-badge").textContent = stats.file_count;
      $("#kpi-files").textContent = stats.file_count;
      $("#kpi-chunks").textContent = stats.total_chunks;
      $("#kpi-questions").textContent = stats.total_questions;
      $("#kpi-bm25").textContent = stats.bm25_available ? "已就绪" : "未启用";

      const dot = $("#corpus-status-dot");
      dot.className = `dot ${stats.ready ? "dot-ok" : "dot-warn"}`;
      $("#corpus-status-text").textContent = stats.ready ? "知识库已就绪" : "尚未构建索引";
      $("#corpus-mini-meta").textContent = stats.ready
        ? `${stats.file_count} 文件 · ${stats.total_chunks} 分块 · ${stats.total_questions} 问题`
        : "上传文档以启用混合检索";

      // Auto-sync BM25 checkbox availability
      const bm25Input = $("#opt-bm25");
      if (stats.bm25_available && !bm25Input.dataset.touched) {
        bm25Input.checked = true;
      } else if (!stats.bm25_available) {
        bm25Input.checked = false;
      }

      $("#empty-upload-cta").classList.toggle("hidden", stats.ready);

      // Indexed file list
      const listEl = $("#indexed-files-list");
      if (!stats.files.length) {
        listEl.innerHTML = `<div class="muted">暂无已索引文件，请在左侧上传文档。</div>`;
      } else {
        listEl.innerHTML = stats.files
          .map((f) => `<div class="indexed-item"><span>📄 ${escapeHtml(f)}</span><span class="badge badge-ok">Indexed</span></div>`)
          .join("");
      }
    } catch (err) {
      toast(`获取知识库状态失败: ${err.message}`, "err");
    }
  }

  async function loadSuggestedQuestions() {
    try {
      const res = await apiFetch("/api/questions?limit=8");
      const wrap = $("#suggested-questions");
      if (!res.questions || !res.questions.length) {
        wrap.innerHTML = "";
        return;
      }
      wrap.innerHTML = res.questions
        .map((q) => `<button type="button" class="chip-btn" data-ask="${escapeHtml(q)}">${escapeHtml(q)}</button>`)
        .join("");
      wrap.querySelectorAll("[data-ask]").forEach((btn) => {
        btn.addEventListener("click", () => {
          $("#query-input").value = btn.dataset.ask;
          submitQuery();
        });
      });
    } catch {
      // Ignore if corpus not built yet
    }
  }

  // --- Chat / Query Workbench ----------------------------------------------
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

  function renderAssistantBubble(container, data) {
    const sources = data.source_documents || [];
    const relQs = data.related_questions || [];
    const graphCtx = data.graph_context;

    const channelLabel = {
      question_vector: "Q2Q",
      document_vector: "Vector",
      bm25: "BM25",
    };

    const sourcesHtml = sources.length
      ? `
        <details class="evidence-details" open>
          <summary>检索证据 (${sources.length} 条文档片段)</summary>
          <div class="source-list">
            ${sources
              .map((s) => {
                const tags = (s.matched_via || [])
                  .map((m) => `<span class="badge badge-accent">${channelLabel[m] || m}</span>`)
                  .join("");
                const metricsParts = [];
                if (s.rrf_score != null) metricsParts.push(`RRF ${s.rrf_score.toFixed(4)}`);
                if (s.distance != null) metricsParts.push(`L2 ${s.distance.toFixed(3)}`);
                if (s.bm25_score != null) metricsParts.push(`BM25 ${s.bm25_score.toFixed(2)}`);
                return `
                  <div class="source-card">
                    <div class="source-card-head">
                      <span class="source-id">${escapeHtml(s.source || s.id || "chunk")}</span>
                      <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">
                        ${tags}
                        ${metricsParts.length ? `<span class="badge">${escapeHtml(metricsParts.join(" · "))}</span>` : ""}
                      </div>
                    </div>
                    <div class="source-text">${escapeHtml(s.text)}</div>
                  </div>
                `;
              })
              .join("")}
          </div>
        </details>
      `
      : "";

    const relQHtml = relQs.length
      ? `
        <details class="evidence-details">
          <summary>Q2Q 命中的关联问题 (${relQs.length})</summary>
          <div class="related-q-row">
            ${relQs
              .slice(0, 6)
              .map((q) => {
                const qText = q.question || q.question_text || "";
                return qText ? `<button type="button" class="chip-btn" data-followup="${escapeHtml(qText)}">${escapeHtml(qText)}</button>` : "";
              })
              .join("")}
          </div>
        </details>
      `
      : "";

    const graphHtml =
      graphCtx && (graphCtx.entities?.length || graphCtx.relations?.length)
        ? `
          <details class="evidence-details">
            <summary>知识图谱上下文 (${graphCtx.entities?.length || 0} 实体 · ${graphCtx.relations?.length || 0} 关系)</summary>
            <div class="result-box">${escapeHtml(graphCtx.summary || JSON.stringify(graphCtx, null, 2))}</div>
          </details>
        `
        : "";

    container.innerHTML = `
      <div class="msg-bubble">
        <div class="msg-meta">
          <span class="badge badge-accent">BY_RAG_V2</span>
          ${data.latency_ms != null ? `<span class="badge">${data.latency_ms} ms</span>` : ""}
          ${data.graph_enhanced ? `<span class="badge badge-ok">✦ 图谱已增强</span>` : ""}
          <button type="button" class="btn btn-ghost btn-sm copy-ans-btn" style="margin-left:auto;padding:2px 8px;font-size:11px;">复制答案</button>
        </div>
        <div class="answer-body">${renderMarkdown(data.answer)}</div>
        ${sourcesHtml}
        ${relQHtml}
        ${graphHtml}
      </div>
    `;

    container.querySelector(".copy-ans-btn")?.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(data.answer || "");
        toast("已复制回答内容");
      } catch {
        toast("复制失败", "err");
      }
    });

    container.querySelectorAll("[data-followup]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#query-input").value = btn.dataset.followup;
        submitQuery();
      });
    });

    $("#chat-messages").scrollTop = $("#chat-messages").scrollHeight;
  }

  async function submitQuery() {
    const input = $("#query-input");
    const question = input.value.trim();
    if (!question) return;

    const useBm25 = $("#opt-bm25").checked;
    const useGraph = $("#opt-graph").checked;
    const topK = parseInt($("#opt-topk").value, 10) || 5;

    input.value = "";
    appendUserMessage(question);
    const loadingEl = appendLoadingMessage();
    const sendBtn = $("#query-send-btn");
    sendBtn.disabled = true;

    try {
      const data = await apiFetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          use_bm25: useBm25,
          use_graph: useGraph,
          top_k: topK,
        }),
      });
      renderAssistantBubble(loadingEl, data);
    } catch (err) {
      loadingEl.innerHTML = `<div class="msg-bubble"><div class="inline-error" style="margin:0;">查询失败：${escapeHtml(err.message)}</div></div>`;
    } finally {
      sendBtn.disabled = false;
      input.focus();
    }
  }

  function bindChat() {
    $("#opt-bm25").addEventListener("change", (e) => {
      e.target.dataset.touched = "1";
    });
    $("#query-form").addEventListener("submit", (e) => {
      e.preventDefault();
      submitQuery();
    });
    $("#query-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitQuery();
      }
    });
    $("#clear-chat-btn").addEventListener("click", () => {
      const empty = $("#chat-empty-state");
      $("#chat-messages").innerHTML = "";
      empty.classList.remove("hidden");
      $("#chat-messages").appendChild(empty);
    });
  }

  // --- Knowledge Base Upload & Management ----------------------------------
  function renderSelectedFiles() {
    const queue = $("#selected-files-list");
    $("#build-submit-btn").disabled = state.selectedFiles.length === 0;
    if (!state.selectedFiles.length) {
      queue.innerHTML = "";
      return;
    }
    queue.innerHTML = state.selectedFiles
      .map(
        (f, i) => `
          <div class="file-row">
            <span>📎 ${escapeHtml(f.name)} <span class="muted">(${formatBytes(f.size)})</span></span>
            <button type="button" class="icon-btn" data-remove-file="${i}" title="移除">✕</button>
          </div>
        `
      )
      .join("");
    queue.querySelectorAll("[data-remove-file]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedFiles.splice(Number(btn.dataset.removeFile), 1);
        renderSelectedFiles();
      });
    });
  }

  function addFiles(fileList) {
    const allowed = [".txt", ".md", ".pdf", ".csv"];
    for (const file of fileList) {
      const ext = "." + (file.name.split(".").pop() || "").toLowerCase();
      if (!allowed.includes(ext)) {
        toast(`不支持的文件格式: ${file.name}`, "err");
        continue;
      }
      if (state.selectedFiles.some((f) => f.name === file.name)) {
        toast(`已存在同名待上传文件: ${file.name}`, "err");
        continue;
      }
      state.selectedFiles.push(file);
    }
    renderSelectedFiles();
  }

  function bindCorpus() {
    const dz = $("#dropzone");
    const input = $("#file-input");

    dz.addEventListener("click", () => input.click());
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      addFiles(e.dataTransfer.files);
    });
    input.addEventListener("change", () => {
      addFiles(input.files);
      input.value = "";
    });

    $$("[data-chunk]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#build-chunk-sizes").value = btn.dataset.chunk;
      });
    });

    $("#build-submit-btn").addEventListener("click", async () => {
      if (!state.selectedFiles.length) return;
      const btn = $("#build-submit-btn");
      const box = $("#build-result");
      btn.disabled = true;
      btn.textContent = "正在分块、生成 Q2Q 问题并向量化...";
      box.classList.add("hidden");

      try {
        const fd = new FormData();
        state.selectedFiles.forEach((f) => fd.append("files", f));
        fd.append("chunk_sizes", $("#build-chunk-sizes").value.trim() || "1000");
        fd.append("use_bm25", $("#build-use-bm25").checked ? "true" : "false");

        const res = await apiFetch("/api/build", { method: "POST", body: fd });
        let summaryText = `${res.status}\n${JSON.stringify(res.detail, null, 2)}`;

        if ($("#build-also-graph").checked) {
          btn.textContent = "正在同步抽取知识图谱...";
          for (const f of state.selectedFiles) {
            const gfd = new FormData();
            gfd.append("file", f);
            gfd.append("chunk_size", "4000");
            try {
              const gres = await apiFetch("/graph/build-file", { method: "POST", body: gfd });
              summaryText += `\n\n[图谱 ${f.name}] 实体: ${gres.unique_entities}, 关系: ${gres.unique_relations}, 耗时: ${gres.duration_seconds.toFixed(1)}s`;
            } catch (gerr) {
              summaryText += `\n\n[图谱 ${f.name}] 失败: ${gerr.message}`;
            }
          }
        }

        box.textContent = summaryText;
        box.classList.remove("hidden");
        state.selectedFiles = [];
        renderSelectedFiles();
        await refreshCorpusStats();
        loadSuggestedQuestions();
        toast("知识库构建/更新成功！");
      } catch (err) {
        box.textContent = `构建失败: ${err.message}`;
        box.classList.remove("hidden");
        toast(`构建失败: ${err.message}`, "err");
      } finally {
        btn.textContent = "开始构建 / 增量更新索引";
        btn.disabled = state.selectedFiles.length === 0;
      }
    });

    $("#refresh-corpus-btn").addEventListener("click", refreshCorpusStats);

    $("#run-consistency-btn").addEventListener("click", async () => {
      const box = $("#corpus-consistency-box");
      try {
        const res = await apiFetch("/api/consistency");
        box.textContent = `${res.message}\n\n${(res.core_logic_report || []).join("\n")}`;
        box.classList.remove("hidden");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("#clear-corpus-btn").addEventListener("click", async () => {
      if (!confirm("确定清空当前租户的所有向量索引、BM25 模型与已上传文档吗？此操作不可撤销。")) {
        return;
      }
      try {
        const res = await apiFetch("/api/corpus", { method: "DELETE" });
        toast(res.status || "知识库已清空");
        await refreshCorpusStats();
        loadSuggestedQuestions();
      } catch (err) {
        toast(err.message, "err");
      }
    });
  }

  // --- Knowledge Graph Explorer & SVG Canvas -------------------------------
  async function refreshGraphStats() {
    try {
      const stats = await apiFetch("/graph/stats");
      $("#graph-kpi-entities").textContent = stats.total_entities;
      $("#graph-kpi-relations").textContent = stats.total_relations;
      const typesEl = $("#graph-kpi-types");
      const entries = Object.entries(stats.entity_types || {});
      typesEl.innerHTML = entries.length
        ? entries.slice(0, 8).map(([t, c]) => `<span class="badge">${escapeHtml(t)} · ${c}</span>`).join("")
        : `<span class="muted">暂无数据</span>`;
    } catch {
      $("#graph-kpi-entities").textContent = "N/A";
      $("#graph-kpi-relations").textContent = "N/A";
      $("#graph-kpi-types").innerHTML = `<span class="muted">Neo4j 未连接或无图谱数据</span>`;
    }
  }

  function renderSvgGraph(centerName, entities, relations) {
    const stage = $("#graph-svg-stage");
    $("#graph-canvas-title").textContent = `实体邻居图谱 · ${centerName}`;

    if (!entities.length) {
      stage.innerHTML = `<div class="muted center-placeholder">未找到该实体的邻居关系</div>`;
      return;
    }

    const width = 760;
    const height = 420;
    const cx = width / 2;
    const cy = height / 2;

    const palette = {
      人物: "#38bdf8",
      地点: "#34d399",
      组织: "#818cf8",
      事件: "#fbbf24",
      概念: "#f472b6",
      作品: "#fb923c",
    };

    const positions = {};
    const others = entities.filter((e) => e.name !== centerName);
    positions[centerName] = { x: cx, y: cy };
    const radius = Math.min(width, height) * 0.36;
    others.forEach((e, i) => {
      const angle = (2 * Math.PI * i) / Math.max(1, others.length) - Math.PI / 2;
      positions[e.name] = {
        x: cx + radius * Math.cos(angle),
        y: cy + radius * Math.sin(angle),
      };
    });

    const edgesSvg = relations
      .map((r) => {
        const p1 = positions[r.source];
        const p2 = positions[r.target];
        if (!p1 || !p2) return "";
        const mx = (p1.x + p2.x) / 2;
        const my = (p1.y + p2.y) / 2;
        return `
          <g>
            <line x1="${p1.x}" y1="${p1.y}" x2="${p2.x}" y2="${p2.y}" stroke="rgba(148,163,184,0.45)" stroke-width="1.6" />
            <text x="${mx}" y="${my - 4}" fill="#94a3b8" font-size="10.5" text-anchor="middle">${escapeHtml(r.relation)}</text>
          </g>
        `;
      })
      .join("");

    const nodesSvg = entities
      .map((e) => {
        const p = positions[e.name] || { x: cx, y: cy };
        const isCenter = e.name === centerName;
        const color = palette[e.type] || "#38bdf8";
        const r = isCenter ? 24 : 18;
        return `
          <g class="graph-node" data-entity="${escapeHtml(e.name)}" style="cursor:pointer;">
            <circle cx="${p.x}" cy="${p.y}" r="${r}" fill="${color}" fill-opacity="${isCenter ? 0.95 : 0.78}" stroke="#fff" stroke-width="${isCenter ? 2.5 : 1.2}" />
            <text x="${p.x}" y="${p.y + r + 14}" fill="var(--text-strong)" font-size="11.5" font-weight="${isCenter ? 700 : 500}" text-anchor="middle">${escapeHtml(e.name)}</text>
          </g>
        `;
      })
      .join("");

    stage.innerHTML = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">${edgesSvg}${nodesSvg}</svg>`;

    stage.querySelectorAll(".graph-node").forEach((node) => {
      node.addEventListener("click", () => loadEntityNeighborhood(node.dataset.entity));
    });

    const inspector = $("#graph-inspector");
    inspector.classList.remove("hidden");
    inspector.innerHTML = `
      <strong>${escapeHtml(centerName)}</strong> 的关联关系 (${relations.length})：
      <div style="margin-top:6px;display:flex;flex-direction:column;gap:4px;">
        ${relations
          .slice(0, 20)
          .map((r) => `<div><code>${escapeHtml(r.source)}</code> —[${escapeHtml(r.relation)}]→ <code>${escapeHtml(r.target)}</code></div>`)
          .join("") || '<span class="muted">无直接关系</span>'}
      </div>
    `;
  }

  async function loadEntityNeighborhood(entityName) {
    const depth = parseInt($("#graph-depth-select").value, 10) || 1;
    try {
      const res = await apiFetch(`/graph/entity/${encodeURIComponent(entityName)}/neighbors?depth=${depth}`);
      renderSvgGraph(entityName, res.entities || [], res.relations || []);
    } catch (err) {
      toast(`加载邻居失败: ${err.message}`, "err");
    }
  }

  function bindGraph() {
    $("#refresh-graph-stats-btn").addEventListener("click", refreshGraphStats);

    $("#graph-search-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const kw = $("#graph-search-input").value.trim();
      if (!kw) return;
      const box = $("#graph-search-results");
      box.innerHTML = `<div class="muted">搜索中...</div>`;
      try {
        const res = await apiFetch(`/graph/search?keyword=${encodeURIComponent(kw)}&limit=20`);
        if (!res.entities?.length) {
          box.innerHTML = `<div class="muted">未找到匹配实体</div>`;
          return;
        }
        box.innerHTML = res.entities
          .map(
            (ent) => `
              <button type="button" class="entity-item" data-open-entity="${escapeHtml(ent.name)}">
                <span>${escapeHtml(ent.name)}</span>
                <span class="badge">${escapeHtml(ent.type || "未知")}</span>
              </button>
            `
          )
          .join("");
        box.querySelectorAll("[data-open-entity]").forEach((btn) => {
          btn.addEventListener("click", () => loadEntityNeighborhood(btn.dataset.openEntity));
        });
      } catch (err) {
        box.innerHTML = `<div class="inline-error" style="margin:0;">${escapeHtml(err.message)}</div>`;
      }
    });

    $("#graph-path-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const from = $("#path-from").value.trim();
      const to = $("#path-to").value.trim();
      const maxDepth = $("#path-depth").value;
      const box = $("#graph-path-result");
      try {
        const res = await apiFetch(
          `/graph/path?from_entity=${encodeURIComponent(from)}&to_entity=${encodeURIComponent(to)}&max_depth=${maxDepth}`
        );
        box.classList.remove("hidden");
        if (!res.found || !res.path) {
          box.textContent = `未找到 ${from} 到 ${to} 的路径（最大 ${maxDepth} 跳）。`;
          return;
        }
        const nodes = res.path.nodes || [];
        const rels = res.path.relations || [];
        const chain = nodes.map((n, i) => (rels[i] ? `${n.name} --[${rels[i].type}]--> ` : n.name)).join("");
        box.textContent = `找到路径：\n${chain}`;
      } catch (err) {
        box.classList.remove("hidden");
        box.textContent = `路径查询失败: ${err.message}`;
      }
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
        toast(`图谱写入成功：${res.unique_entities} 实体，${res.unique_relations} 关系`);
        $("#graph-text-input").value = "";
        refreshGraphStats();
      } catch (err) {
        toast(`构图失败: ${err.message}`, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "抽取并写入图谱";
      }
    });
  }

  // --- System Metrics & Tenant Members -------------------------------------
  async function refreshMetrics() {
    try {
      const m = await apiFetch("/api/metrics");
      const cards = [
        ["API 请求总数", m.rag_request_total?.value ?? 0],
        ["请求错误数", m.rag_request_errors_total?.value ?? 0],
        ["平均请求耗时", `${((m.rag_request_duration_seconds?.mean ?? 0) * 1000).toFixed(1)} ms`],
        ["平均检索耗时", `${((m.rag_retrieval_duration_seconds?.mean ?? 0) * 1000).toFixed(1)} ms`],
        ["LLM 调用次数", m.rag_llm_calls_total?.value ?? 0],
        ["LLM Token 消耗", m.rag_llm_tokens_total?.value ?? 0],
        ["Embedding 批次", m.rag_embedding_calls_total?.value ?? 0],
        ["活跃租户数", m.rag_active_tenants?.value ?? 0],
      ];
      $("#metrics-grid").innerHTML = cards
        .map(
          ([label, val]) => `
            <div class="kpi-card">
              <div class="kpi-label">${escapeHtml(label)}</div>
              <div class="kpi-value">${escapeHtml(val)}</div>
            </div>
          `
        )
        .join("");
    } catch (err) {
      toast(`获取指标失败: ${err.message}`, "err");
    }
  }

  async function refreshTenantUsers() {
    try {
      const res = await apiFetch("/api/tenant/users");
      $("#tenant-header-meta").textContent = `租户: ${res.tenant_name || res.tenant_id} (${res.users.length} 名成员)`;
      $("#tenant-users-list").innerHTML = res.users
        .map(
          (u) => `
            <div class="indexed-item">
              <span>👤 ${escapeHtml(u.username)}</span>
              <span class="badge ${u.is_active ? "badge-ok" : ""}">${u.is_active ? "Active" : "Disabled"}</span>
            </div>
          `
        )
        .join("");
    } catch (err) {
      toast(`加载租户成员失败: ${err.message}`, "err");
    }
  }

  function bindSystem() {
    $("#refresh-metrics-btn").addEventListener("click", refreshMetrics);

    $("#sys-consistency-btn").addEventListener("click", async () => {
      const out = $("#sys-consistency-output");
      try {
        const res = await apiFetch("/api/consistency");
        out.textContent = `${res.message}\n\n${(res.core_logic_report || []).join("\n")}`;
      } catch (err) {
        out.textContent = `检测失败: ${err.message}`;
      }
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
      } catch (err) {
        toast(`添加失败: ${err.message}`, "err");
      }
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
