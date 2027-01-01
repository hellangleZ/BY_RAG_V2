/* BY_RAG_V2 — High-DPI 60fps Canvas Force-Directed Knowledge Graph Engine
 * Inspired by Obsidian Graph & Neo4j Bloom:
 *  - Infinite pan/zoom canvas (no wall-clamping clutter)
 *  - Velocity-Verlet force layout with explicit collision avoidance
 *  - Ambient glow nodes, curved directed edges, smart label de-cluttering
 *  - Hover & Selection Spotlight mode (dims unrelated graph, shows Ontology labels)
 *  - Interactive node dragging, double-click neighbor expansion, shortest-path highlight
 */
(() => {
  function safeColor(value, fallback = "#38bdf8") {
    return typeof value === "string" && /^#[0-9a-fA-F]{6}$/.test(value.trim()) ? value.trim() : fallback;
  }

  class KnowledgeGraphCanvas {
    constructor(container, callbacks = {}) {
      this.container = container;
      this.onSelect = callbacks.onSelect || (() => {});
      this.onDoubleClick = callbacks.onDoubleClick || (() => {});
      this.onClearSelect = callbacks.onClearSelect || (() => {});

      this.canvas = document.createElement("canvas");
      this.canvas.className = "kg-canvas";
      this.container.innerHTML = "";
      this.container.appendChild(this.canvas);
      this.ctx = this.canvas.getContext("2d");

      this.width = 900;
      this.height = 560;
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);

      // Camera: screen = world * scale + (tx, ty)
      this.cam = { tx: 450, ty: 280, scale: 1 };

      // Graph state
      this.nodes = [];
      this.nodeMap = new Map();
      this.edges = [];
      this.adj = new Map(); // name -> Set<neighborName>
      this.colorMap = {};
      this.relLabelMap = {};
      this.centerName = null;

      // Interaction & display state
      this.hoverNode = null;
      this.selectedNode = null;
      this.dragNode = null;
      this.isPanning = false;
      this.pointerDownPos = { x: 0, y: 0 };
      this.panStart = { x: 0, y: 0 };
      this.lastClickTime = 0;
      this.lastClickNode = null;
      this.showAllEdgeLabels = false;
      this.showAllNodeLabels = false;
      this.highlightType = null;
      this.pathNodes = new Set();
      this.pathEdges = new Set();

      // Physics state
      this.alpha = 0;
      this.paused = false;
      this.rafId = null;

      this._resizeObserver = new ResizeObserver(() => this._resize());
      this._resizeObserver.observe(this.container);
      this._resize();
      this._bindEvents();
      this._startLoop();
    }

    _resize() {
      const rect = this.container.getBoundingClientRect();
      this.width = Math.max(320, Math.floor(rect.width));
      this.height = Math.max(360, Math.floor(rect.height));
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.width = Math.floor(this.width * this.dpr);
      this.canvas.height = Math.floor(this.height * this.dpr);
      this.canvas.style.width = `${this.width}px`;
      this.canvas.style.height = `${this.height}px`;
      this._needsDraw = true;
    }

    screenToWorld(sx, sy) {
      return {
        x: (sx - this.cam.tx) / this.cam.scale,
        y: (sy - this.cam.ty) / this.cam.scale,
      };
    }

    worldToScreen(wx, wy) {
      return {
        x: wx * this.cam.scale + this.cam.tx,
        y: wy * this.cam.scale + this.cam.ty,
      };
    }

    setOntologyMeta(colorMap = {}, relLabelMap = {}) {
      this.colorMap = colorMap || {};
      this.relLabelMap = relLabelMap || {};
      for (const n of this.nodes) {
        n.color = safeColor(this.colorMap[n.type]);
      }
      this._needsDraw = true;
    }

    setData(entities, relations, options = {}) {
      this.colorMap = options.colorMap || this.colorMap || {};
      this.relLabelMap = options.relLabelMap || this.relLabelMap || {};
      this.centerName = options.centerName || null;
      this.selectedNode = null;
      this.hoverNode = null;
      this.pathNodes.clear();
      this.pathEdges.clear();

      // Count degree from visible relations
      const degMap = new Map();
      for (const r of relations || []) {
        degMap.set(r.source, (degMap.get(r.source) || 0) + 1);
        degMap.set(r.target, (degMap.get(r.target) || 0) + 1);
      }

      const list = entities || [];
      const count = list.length;
      // Golden-angle spiral placement gives immediate uniform density without clumps
      const goldenAngle = Math.PI * (3 - Math.sqrt(5));
      const spread = Math.max(150, Math.sqrt(Math.max(1, count)) * 52);

      this.nodes = [];
      this.nodeMap = new Map();
      this.adj = new Map();

      list.forEach((raw, idx) => {
        const deg = Math.max(raw.degree || 0, degMap.get(raw.name) || 0);
        const isCenter = this.centerName && raw.name === this.centerName;
        const radius = isCenter ? 16 : Math.max(6.5, Math.min(15.5, 5.8 + Math.sqrt(deg) * 2.15));
        const r = isCenter ? 0 : spread * Math.sqrt((idx + 0.5) / Math.max(1, count));
        const theta = idx * goldenAngle;

        const node = {
          ...raw,
          degree: deg,
          radius,
          color: safeColor(this.colorMap[raw.type]),
          x: r * Math.cos(theta),
          y: r * Math.sin(theta),
          vx: 0,
          vy: 0,
          fx: isCenter ? 0 : null,
          fy: isCenter ? 0 : null,
        };
        this.nodes.push(node);
        this.nodeMap.set(node.name, node);
        this.adj.set(node.name, new Set());
      });

      // Deduplicate & assign gentle curve offsets for parallel/bidirectional edges
      const pairCounts = new Map();
      this.edges = [];
      for (const raw of relations || []) {
        const src = this.nodeMap.get(raw.source);
        const tgt = this.nodeMap.get(raw.target);
        if (!src || !tgt || src === tgt) continue;
        this.adj.get(src.name).add(tgt.name);
        this.adj.get(tgt.name).add(src.name);

        const pairKey = src.name < tgt.name ? `${src.name}||${tgt.name}` : `${tgt.name}||${src.name}`;
        const idx = pairCounts.get(pairKey) || 0;
        pairCounts.set(pairKey, idx + 1);
        const curveSign = idx === 0 ? 0 : (idx % 2 === 1 ? 1 : -1) * Math.ceil(idx / 2);

        this.edges.push({
          ...raw,
          src,
          tgt,
          displayLabel: this.relLabelMap[raw.relation] || raw.relation,
          curveOffset: curveSign * 26,
        });
      }

      // Warm-run physics synchronously for 90 ticks so initial frame is already clean & spread out
      this.alpha = 1.0;
      for (let i = 0; i < 95; i++) {
        this._stepPhysics();
      }
      // Keep gently settling live for ~2s
      this.alpha = 0.28;
      if (this.centerName && this.nodeMap.has(this.centerName)) {
        this.selectedNode = this.nodeMap.get(this.centerName);
        this.fitToView(true, 320);
        this.onSelect(this.selectedNode, this._getNodeRelations(this.selectedNode.name));
      } else {
        this.fitToView(true, 0);
      }
      this._needsDraw = true;
    }

    _getNodeRelations(name) {
      return this.edges
        .filter((e) => e.source === name || e.target === name)
        .map((e) => ({
          source: e.source,
          target: e.target,
          relation: e.relation,
          displayLabel: e.displayLabel,
          description: e.description || "",
          confidence: e.confidence,
        }));
    }

    setTypeHighlight(typeName) {
      this.highlightType = this.highlightType === typeName ? null : typeName;
      this._needsDraw = true;
      return this.highlightType;
    }

    highlightPath(pathData) {
      this.pathNodes.clear();
      this.pathEdges.clear();
      if (!pathData || !pathData.nodes?.length) {
        this._needsDraw = true;
        return;
      }
      const names = pathData.nodes.map((n) => n.name);
      names.forEach((n) => this.pathNodes.add(n));
      for (const rel of pathData.relations || []) {
        this.pathEdges.add(JSON.stringify([rel.source, rel.target, rel.type || rel.relation]));
      }
      const first = this.nodeMap.get(names[0]);
      if (first) this.focusNode(first.name, false);
      this._needsDraw = true;
    }

    focusNode(name, selectIt = true) {
      const node = this.nodeMap.get(name);
      if (!node) return false;
      this.cam.scale = Math.max(this.cam.scale, 1.15);
      this.cam.tx = this.width / 2 - node.x * this.cam.scale;
      this.cam.ty = this.height / 2 - node.y * this.cam.scale;
      if (selectIt) {
        this.selectedNode = node;
        this.onSelect(node, this._getNodeRelations(node.name));
      }
      this._needsDraw = true;
      return true;
    }

    zoomBy(factor) {
      const cx = this.width / 2;
      const cy = this.height / 2;
      const nextScale = Math.max(0.18, Math.min(4.2, this.cam.scale * factor));
      const ratio = nextScale / this.cam.scale;
      this.cam.tx = cx - (cx - this.cam.tx) * ratio;
      this.cam.ty = cy - (cy - this.cam.ty) * ratio;
      this.cam.scale = nextScale;
      this._needsDraw = true;
    }

    fitToView(instant = true, rightInset = 0) {
      if (!this.nodes.length) {
        this.cam = { tx: (this.width - rightInset) / 2, ty: this.height / 2, scale: 1 };
        this._needsDraw = true;
        return;
      }
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const n of this.nodes) {
        if (n.x - n.radius < minX) minX = n.x - n.radius;
        if (n.x + n.radius > maxX) maxX = n.x + n.radius;
        if (n.y - n.radius < minY) minY = n.y - n.radius;
        if (n.y + n.radius > maxY) maxY = n.y + n.radius;
      }
      const pad = 76;
      const availW = Math.max(260, this.width - rightInset);
      const spanX = Math.max(140, maxX - minX);
      const spanY = Math.max(140, maxY - minY);
      const scale = Math.max(0.22, Math.min(1.35, Math.min((availW - pad * 2) / spanX, (this.height - pad * 2) / spanY)));
      const midX = (minX + maxX) / 2;
      const midY = (minY + maxY) / 2;
      this.cam.scale = scale;
      this.cam.tx = availW / 2 - midX * scale;
      this.cam.ty = this.height / 2 - midY * scale;
      this._needsDraw = true;
    }

    reheatLayout() {
      this.paused = false;
      this.alpha = 0.85;
      for (const n of this.nodes) {
        if (n.name !== this.centerName) {
          n.fx = null;
          n.fy = null;
        }
      }
      this._needsDraw = true;
    }

    toggleEdgeLabels() {
      this.showAllEdgeLabels = !this.showAllEdgeLabels;
      this._needsDraw = true;
      return this.showAllEdgeLabels;
    }

    toggleNodeLabels() {
      this.showAllNodeLabels = !this.showAllNodeLabels;
      this._needsDraw = true;
      return this.showAllNodeLabels;
    }

    _stepPhysics() {
      const nodes = this.nodes;
      const n = nodes.length;
      if (n <= 1) { this.alpha = 0; return; }

      const repulsion = 5200;
      const idealLen = n > 90 ? 132 : 148;
      const springK = 0.018;
      const gravity = 0.011;

      // 1. Repulsion + explicit collision avoidance (prevents overlapping circles!)
      for (let i = 0; i < n; i++) {
        const a = nodes[i];
        for (let j = i + 1; j < n; j++) {
          const b = nodes[j];
          let dx = a.x - b.x;
          let dy = a.y - b.y;
          let distSq = dx * dx + dy * dy;
          if (distSq < 1) {
            dx = (Math.random() - 0.5) * 2;
            dy = (Math.random() - 0.5) * 2;
            distSq = dx * dx + dy * dy;
          }
          const dist = Math.sqrt(distSq);

          // Inverse-square charge repulsion
          const force = (repulsion / distSq) * this.alpha;
          let fx = (dx / dist) * force;
          let fy = (dy / dist) * force;

          // Hard collision separation buffer so labels & circles stay crisp
          const minSep = a.radius + b.radius + 32;
          if (dist < minSep) {
            const push = ((minSep - dist) / minSep) * 3.8 * this.alpha;
            fx += (dx / dist) * push;
            fy += (dy / dist) * push;
          }

          a.vx += fx; a.vy += fy;
          b.vx -= fx; b.vy -= fy;
        }
      }

      // 2. Spring attraction along edges
      for (const e of this.edges) {
        const a = e.src;
        const b = e.tgt;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const diff = dist - idealLen;
        const f = diff * springK * this.alpha;
        const fx = (dx / dist) * f;
        const fy = (dy / dist) * f;
        a.vx += fx; a.vy += fy;
        b.vx -= fx; b.vy -= fy;
      }

      // 3. Gentle center gravity + velocity integration
      const damping = 0.78;
      for (const node of nodes) {
        if (node.fx != null && node.fy != null) {
          node.x = node.fx;
          node.y = node.fy;
          node.vx = 0;
          node.vy = 0;
          continue;
        }
        node.vx += -node.x * gravity * this.alpha;
        node.vy += -node.y * gravity * this.alpha;
        node.vx *= damping;
        node.vy *= damping;
        const speed = Math.sqrt(node.vx * node.vx + node.vy * node.vy);
        if (speed > 26) {
          node.vx = (node.vx / speed) * 26;
          node.vy = (node.vy / speed) * 26;
        }
        node.x += node.vx;
        node.y += node.vy;
      }

      this.alpha *= 0.968;
      if (this.alpha < 0.008) this.alpha = 0;
    }

    _hitTestNode(sx, sy) {
      const w = this.screenToWorld(sx, sy);
      // Reverse order so top-rendered nodes hit first
      for (let i = this.nodes.length - 1; i >= 0; i--) {
        const n = this.nodes[i];
        const dx = w.x - n.x;
        const dy = w.y - n.y;
        const hitR = n.radius + 5 / Math.max(0.5, this.cam.scale);
        if (dx * dx + dy * dy <= hitR * hitR) return n;
      }
      return null;
    }

    _bindEvents() {
      const el = this.canvas;

      el.addEventListener("wheel", (ev) => {
        ev.preventDefault();
        const rect = el.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;
        const factor = ev.deltaY < 0 ? 1.13 : 0.88;
        const nextScale = Math.max(0.18, Math.min(4.2, this.cam.scale * factor));
        const ratio = nextScale / this.cam.scale;
        this.cam.tx = sx - (sx - this.cam.tx) * ratio;
        this.cam.ty = sy - (sy - this.cam.ty) * ratio;
        this.cam.scale = nextScale;
        this._needsDraw = true;
      }, { passive: false });

      el.addEventListener("pointerdown", (ev) => {
        const rect = el.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;
        this.pointerDownPos = { x: sx, y: sy };
        const hit = this._hitTestNode(sx, sy);

        if (hit) {
          this.dragNode = hit;
          hit.fx = hit.x;
          hit.fy = hit.y;
          this.alpha = Math.max(this.alpha, 0.25);
          el.style.cursor = "grabbing";
        } else {
          this.isPanning = true;
          this.panStart = { x: sx - this.cam.tx, y: sy - this.cam.ty };
          el.style.cursor = "grabbing";
        }
        try { el.setPointerCapture(ev.pointerId); } catch { /* ignore */ }
      });

      el.addEventListener("pointermove", (ev) => {
        const rect = el.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;

        if (this.dragNode) {
          const w = this.screenToWorld(sx, sy);
          this.dragNode.fx = w.x;
          this.dragNode.fy = w.y;
          this.dragNode.x = w.x;
          this.dragNode.y = w.y;
          this.alpha = Math.max(this.alpha, 0.16);
          this._needsDraw = true;
          return;
        }
        if (this.isPanning) {
          this.cam.tx = sx - this.panStart.x;
          this.cam.ty = sy - this.panStart.y;
          this._needsDraw = true;
          return;
        }

        const hit = this._hitTestNode(sx, sy);
        if (hit !== this.hoverNode) {
          this.hoverNode = hit;
          el.style.cursor = hit ? "pointer" : "grab";
          this._needsDraw = true;
        }
      });

      const endPointer = (ev) => {
        const rect = el.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;
        const moved = Math.hypot(sx - this.pointerDownPos.x, sy - this.pointerDownPos.y);

        if (this.dragNode) {
          const clicked = this.dragNode;
          // Release pin unless it's the center node
          if (clicked.name !== this.centerName) {
            clicked.fx = null;
            clicked.fy = null;
          }
          this.dragNode = null;
          if (moved < 5) {
            const now = Date.now();
            if (this.lastClickNode === clicked && now - this.lastClickTime < 340) {
              this.onDoubleClick(clicked);
              this.lastClickNode = null;
            } else {
              this.selectedNode = clicked;
              this.onSelect(clicked, this._getNodeRelations(clicked.name));
              this.lastClickNode = clicked;
              this.lastClickTime = now;
            }
          }
        } else if (this.isPanning) {
          this.isPanning = false;
          if (moved < 5 && this.selectedNode) {
            this.selectedNode = null;
            this.pathNodes.clear();
            this.pathEdges.clear();
            this.onClearSelect();
          }
        }
        el.style.cursor = this.hoverNode ? "pointer" : "grab";
        this._needsDraw = true;
      };

      el.addEventListener("pointerup", endPointer);
      el.addEventListener("pointercancel", endPointer);
      el.addEventListener("pointerleave", () => {
        if (!this.dragNode && !this.isPanning && this.hoverNode) {
          this.hoverNode = null;
          this._needsDraw = true;
        }
      });
    }

    _drawDotGrid(ctx) {
      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      ctx.fillStyle = isLight ? "#f8fafc" : "#070b13";
      ctx.fillRect(0, 0, this.width, this.height);

      // Subtle center radial ambient vignette
      const grad = ctx.createRadialGradient(
        this.width * 0.5, this.height * 0.45, 40,
        this.width * 0.5, this.height * 0.5, Math.max(this.width, this.height) * 0.72
      );
      if (isLight) {
        grad.addColorStop(0, "rgba(2, 132, 199, 0.045)");
        grad.addColorStop(1, "rgba(15, 23, 42, 0.02)");
      } else {
        grad.addColorStop(0, "rgba(56, 189, 248, 0.06)");
        grad.addColorStop(0.55, "rgba(99, 102, 241, 0.025)");
        grad.addColorStop(1, "rgba(0, 0, 0, 0.25)");
      }
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, this.width, this.height);

      // Dot grid aligned to world coordinates
      const step = Math.max(24, 34 * this.cam.scale);
      const offsetX = ((this.cam.tx % step) + step) % step;
      const offsetY = ((this.cam.ty % step) + step) % step;
      ctx.fillStyle = isLight ? "rgba(15, 23, 42, 0.09)" : "rgba(148, 163, 184, 0.12)";
      for (let x = offsetX; x < this.width; x += step) {
        for (let y = offsetY; y < this.height; y += step) {
          ctx.fillRect(x, y, 1.3, 1.3);
        }
      }
    }

    _draw() {
      const ctx = this.ctx;
      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      ctx.save();
      ctx.scale(this.dpr, this.dpr);

      this._drawDotGrid(ctx);

      if (!this.nodes.length) {
        ctx.fillStyle = isLight ? "#64748b" : "#94a3b8";
        ctx.font = "500 14px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("暂无可展示的图谱节点 — 请上传文档构图、文本构图或导入旧图谱", this.width / 2, this.height / 2);
        ctx.restore();
        return;
      }

      const focus = this.hoverNode || this.selectedNode;
      const focusNeighbors = focus ? (this.adj.get(focus.name) || new Set()) : null;
      const hasPath = this.pathNodes.size > 0;
      const hasTypeFilter = Boolean(this.highlightType);

      const isNodeLit = (node) => {
        if (hasPath) return this.pathNodes.has(node.name);
        if (focus) return node === focus || focusNeighbors.has(node.name);
        if (hasTypeFilter) return node.type === this.highlightType;
        return true;
      };

      const isEdgeLit = (edge) => {
        if (hasPath) return this.pathEdges.has(JSON.stringify([edge.source, edge.target, edge.relation]));
        if (focus) return edge.src === focus || edge.tgt === focus;
        if (hasTypeFilter) return edge.src.type === this.highlightType || edge.tgt.type === this.highlightType;
        return true;
      };

      ctx.save();
      ctx.translate(this.cam.tx, this.cam.ty);
      ctx.scale(this.cam.scale, this.cam.scale);

      // --- 1. Draw Edges (curved Bezier + crisp directional arrows) ---
      const edgeLabelsToDraw = [];
      for (const e of this.edges) {
        const lit = isEdgeLit(e);
        const onPath = hasPath && lit;
        const a = e.src;
        const b = e.tgt;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const nx = -dy / dist;
        const ny = dx / dist;
        const curve = e.curveOffset || (Math.min(18, dist * 0.08));
        const cx = (a.x + b.x) / 2 + nx * curve;
        const cy = (a.y + b.y) / 2 + ny * curve;

        // End slightly before target node circle
        const endAngle = Math.atan2(b.y - cy, b.x - cx);
        const endX = b.x - Math.cos(endAngle) * (b.radius + 3.5);
        const endY = b.y - Math.sin(endAngle) * (b.radius + 3.5);

        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.quadraticCurveTo(cx, cy, endX, endY);

        if (onPath) {
          ctx.strokeStyle = "#fbbf24";
          ctx.lineWidth = 2.6 / Math.sqrt(this.cam.scale);
          ctx.globalAlpha = 0.96;
        } else if (focus && lit) {
          ctx.strokeStyle = focus.color || "#38bdf8";
          ctx.lineWidth = 1.7 / Math.sqrt(this.cam.scale);
          ctx.globalAlpha = 0.78;
        } else if (lit) {
          ctx.strokeStyle = isLight ? "rgba(71, 85, 105, 0.34)" : "rgba(148, 163, 184, 0.24)";
          ctx.lineWidth = 1.0 / Math.sqrt(this.cam.scale);
          ctx.globalAlpha = 1;
        } else {
          ctx.strokeStyle = isLight ? "rgba(148, 163, 184, 0.14)" : "rgba(148, 163, 184, 0.07)";
          ctx.lineWidth = 0.7;
          ctx.globalAlpha = 1;
        }
        ctx.stroke();

        // Crisp mini arrowhead on lit edges
        if (lit && (focus || onPath || this.cam.scale > 0.75)) {
          const arrowLen = onPath ? 7.5 : 5.5;
          ctx.beginPath();
          ctx.moveTo(endX, endY);
          ctx.lineTo(endX - arrowLen * Math.cos(endAngle - 0.42), endY - arrowLen * Math.sin(endAngle - 0.42));
          ctx.lineTo(endX - arrowLen * Math.cos(endAngle + 0.42), endY - arrowLen * Math.sin(endAngle + 0.42));
          ctx.closePath();
          ctx.fillStyle = onPath ? "#fbbf24" : (focus ? (focus.color || "#38bdf8") : (isLight ? "rgba(71,85,105,0.45)" : "rgba(148,163,184,0.42)"));
          ctx.fill();
        }
        ctx.globalAlpha = 1;

        // Collect edge label ONLY when focused, on path, or explicitly toggled on
        if (onPath || (focus && lit) || (this.showAllEdgeLabels && lit && this.cam.scale > 0.65)) {
          const midX = 0.25 * a.x + 0.5 * cx + 0.25 * b.x;
          const midY = 0.25 * a.y + 0.5 * cy + 0.25 * b.y;
          edgeLabelsToDraw.push({ text: e.displayLabel, x: midX, y: midY, onPath });
        }
      }

      // --- 2. Draw Edge Labels (crisp pill badges, never cluttered) ---
      if (edgeLabelsToDraw.length) {
        const fontSize = Math.max(8.5, Math.min(11, 10 / Math.sqrt(this.cam.scale)));
        ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        for (const lbl of edgeLabelsToDraw.slice(0, 40)) {
          const tw = ctx.measureText(lbl.text).width;
          const px = 5, py = 2.5;
          ctx.fillStyle = lbl.onPath
            ? "rgba(251, 191, 36, 0.22)"
            : (isLight ? "rgba(255,255,255,0.9)" : "rgba(11, 17, 30, 0.86)");
          this._roundRect(ctx, lbl.x - tw / 2 - px, lbl.y - fontSize / 2 - py, tw + px * 2, fontSize + py * 2, 4);
          ctx.fill();
          ctx.fillStyle = lbl.onPath ? "#fde68a" : (isLight ? "#334155" : "#cbd5e1");
          ctx.fillText(lbl.text, lbl.x, lbl.y);
        }
      }

      // --- 3. Draw Nodes (ambient glow + glossy sphere + spotlight ring) ---
      const labelsToDraw = [];
      // Determine degree threshold for default resting labels (keeps 60+ node graphs super airy!)
      const sortedDegs = this.nodes.map((n) => n.degree).sort((a, b) => b - a);
      const topLabelCutoff = sortedDegs[Math.min(22, sortedDegs.length - 1)] || 0;

      for (const node of this.nodes) {
        const lit = isNodeLit(node);
        const isPrimary = node === this.selectedNode || node === this.hoverNode || (hasPath && this.pathNodes.has(node.name));
        ctx.globalAlpha = lit ? 1 : 0.13;

        // Ambient glow halo for lit / high-degree / primary nodes
        if (lit && (isPrimary || node.degree >= 4)) {
          const glowR = node.radius * (isPrimary ? 2.5 : 1.85);
          const g = ctx.createRadialGradient(node.x, node.y, node.radius * 0.4, node.x, node.y, glowR);
          g.addColorStop(0, this._hexToRgba(node.color, isPrimary ? 0.42 : 0.22));
          g.addColorStop(1, this._hexToRgba(node.color, 0));
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(node.x, node.y, glowR, 0, Math.PI * 2);
          ctx.fill();
        }

        // Core sphere with subtle specular highlight
        const sg = ctx.createRadialGradient(
          node.x - node.radius * 0.3, node.y - node.radius * 0.3, node.radius * 0.1,
          node.x, node.y, node.radius
        );
        sg.addColorStop(0, "#ffffff");
        sg.addColorStop(0.28, node.color);
        sg.addColorStop(1, this._darkenHex(node.color, 0.22));

        ctx.beginPath();
        ctx.arc(node.x, node.y, node.radius, 0, Math.PI * 2);
        ctx.fillStyle = sg;
        ctx.fill();

        // Crisp subtle border (bright white/gold ring only on active node)
        ctx.lineWidth = isPrimary ? 2.2 / Math.sqrt(this.cam.scale) : 0.9 / Math.sqrt(this.cam.scale);
        ctx.strokeStyle = (hasPath && this.pathNodes.has(node.name))
          ? "#fbbf24"
          : (isPrimary ? "#ffffff" : "rgba(255,255,255,0.28)");
        ctx.stroke();

        ctx.globalAlpha = 1;

        const shouldLabel =
          isPrimary ||
          (focus && lit) ||
          (hasTypeFilter && lit) ||
          this.showAllNodeLabels ||
          this.cam.scale >= 1.15 ||
          (lit && node.degree >= topLabelCutoff);

        if (shouldLabel) {
          labelsToDraw.push({ node, isPrimary, lit });
        }
      }

      // --- 4. Draw Node Labels on top with subtle readable backdrop ---
      const baseFont = Math.max(9.5, Math.min(12.5, 11 / Math.sqrt(this.cam.scale)));
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const { node, isPrimary, lit } of labelsToDraw) {
        ctx.font = `${isPrimary ? 700 : 500} ${baseFont}px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif`;
        const text = node.name.length > 14 && !isPrimary ? node.name.slice(0, 13) + "…" : node.name;
        const tw = ctx.measureText(text).width;
        const ly = node.y + node.radius + 4;

        ctx.globalAlpha = lit ? 1 : 0.18;
        ctx.fillStyle = isLight ? "rgba(255, 255, 255, 0.82)" : "rgba(7, 11, 19, 0.78)";
        this._roundRect(ctx, node.x - tw / 2 - 4, ly - 1.5, tw + 8, baseFont + 4, 4);
        ctx.fill();

        ctx.fillStyle = isPrimary ? (isLight ? "#0f172a" : "#ffffff") : (isLight ? "#1e293b" : "#e2e8f0");
        ctx.fillText(text, node.x, ly);
      }
      ctx.globalAlpha = 1;

      ctx.restore();
      ctx.restore();
    }

    _roundRect(ctx, x, y, w, h, r) {
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.lineTo(x + w - r, y);
      ctx.quadraticCurveTo(x + w, y, x + w, y + r);
      ctx.lineTo(x + w, y + h - r);
      ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
      ctx.lineTo(x + r, y + h);
      ctx.quadraticCurveTo(x, y + h, x, y + h - r);
      ctx.lineTo(x, y + r);
      ctx.quadraticCurveTo(x, y, x + r, y);
      ctx.closePath();
    }

    _hexToRgba(hex, alpha) {
      const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex || "#38bdf8");
      if (!m) return `rgba(56,189,248,${alpha})`;
      return `rgba(${parseInt(m[1], 16)},${parseInt(m[2], 16)},${parseInt(m[3], 16)},${alpha})`;
    }

    _darkenHex(hex, amount) {
      const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex || "#38bdf8");
      if (!m) return "#0284c7";
      const f = 1 - amount;
      const r = Math.max(0, Math.round(parseInt(m[1], 16) * f));
      const g = Math.max(0, Math.round(parseInt(m[2], 16) * f));
      const b = Math.max(0, Math.round(parseInt(m[3], 16) * f));
      return `rgb(${r},${g},${b})`;
    }

    _startLoop() {
      const tick = () => {
        if (!this.paused && this.alpha > 0) {
          this._stepPhysics();
          this._needsDraw = true;
        }
        if (this._needsDraw) {
          this._draw();
          this._needsDraw = false;
        }
        this.rafId = requestAnimationFrame(tick);
      };
      this.rafId = requestAnimationFrame(tick);
    }

    destroy() {
      if (this.rafId) cancelAnimationFrame(this.rafId);
      this._resizeObserver?.disconnect();
    }
  }

  window.KnowledgeGraphCanvas = KnowledgeGraphCanvas;
})();
