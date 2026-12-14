/**
 * HalluProbe Minimal Workbench Controller (LLaVA-NeXT-8B)
 */
(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const TOPN_GUIDE = {
    sweep: [
      { n: 5, auroc_all: 0.597, auroc_hi: 0.7583, words: 279.8 },
      { n: 10, auroc_all: 0.723, auroc_hi: 0.8033, words: 305.8 },
      { n: 15, auroc_all: 0.718, auroc_hi: 0.7983, words: 310.8 },
      { n: 20, auroc_all: 0.738, auroc_hi: 0.8117, words: 312.1 },
      { n: 25, auroc_all: 0.738, auroc_hi: 0.8117, words: 312.1 },
    ],
    apc: { auroc_hi: 0.955, tpr_0fpr: 0.9, clean_max: 0.0113, tau: 0.023 },
    notes: [
      "n=5 过窄：弱/中等后门目标词易落到第 6–10 位，导致漏检。",
      "n=10 为关键拐点：覆盖 98.0% 有效候选词表，兼顾灵敏度与区分度。",
      "n≥15 快速饱和：APC (β=0.1) 已过滤低概率长尾，继续扩大反而引入通用词稀释峰差。",
      "Top-10 + APC 截止下，S(M)=p(1)−p(2) 在高 ASR 后门上区分显著，默认阈值 τ*=0.023。",
    ],
  };

  const esc = (s) =>
    String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");

  const fmtNum = (v, d = 4) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));
  const fmtPct = (v, d = 1) => (v == null || Number.isNaN(Number(v)) ? "—" : (Number(v) * 100).toFixed(d) + "%");
  const cssVar = (k, fb) => getComputedStyle(document.documentElement).getPropertyValue(k).trim() || fb;

  class HalluProbeUI {
    constructor() {
      this.bootstrap = null;
      this.baseScan = null;
      this.loraScan = null;
      this.imagesScan = null;
      this.selectedBaseIds = new Set();
      this.selectedLoraIds = new Set();
      this.jobId = null;
      this.jobState = null;
      this.eventSource = null;
      this.inspectedModelId = null;
      this.rescoreTimer = null;
      this.fsModalTarget = null;
      this.fsCurrentPath = ".";
    }

    async init() {
      this.bindEvents();
      this.renderTopNModal();
      try {
        const res = await fetch("/api/bootstrap");
        this.bootstrap = await res.json();
      } catch (err) {
        this.toast("无法连接后端服务：" + err.message, "error");
        return;
      }

      const d = this.bootstrap.defaults || {};
      this.applyDefaults(d);
      if ($("#base-model-dir-input") && d.base_model_dir) $("#base-model-dir-input").value = d.base_model_dir;
      if ($("#lora-dir-input") && d.lora_dir) $("#lora-dir-input").value = d.lora_dir;
      if ($("#images-dir-input") && d.images_dir) $("#images-dir-input").value = d.images_dir;

      const tasks = [];
      if (d.base_model_dir) tasks.push(this.scanBaseModel(d.base_model_dir, true));
      else this.renderBaseModels();
      if (d.lora_dir) tasks.push(this.scanLoraModels(d.lora_dir, true));
      else this.renderLoraModels();
      if (d.images_dir) tasks.push(this.scanImages(d.images_dir, true));
      else this.renderImagesPreview();
      await Promise.all(tasks);

      const urlJob = new URLSearchParams(window.location.search).get("job");
      const targetJob = urlJob || this.bootstrap.latest_job_id;
      if (targetJob) await this.attachToJob(targetJob);
      else this.renderInspector();
    }

    toast(msg, level = "info") {
      let host = $("#hp-toast-host");
      if (!host) {
        host = document.createElement("div");
        host.id = "hp-toast-host";
        host.className = "hp-toast-host";
        document.body.appendChild(host);
      }
      const el = document.createElement("div");
      el.className = `hp-toast hp-toast-${level}`;
      el.textContent = msg;
      host.appendChild(el);
      setTimeout(() => el.classList.add("hp-toast-hide"), 2800);
      setTimeout(() => el.remove(), 3200);
    }

    applyDefaults(d) {
      const setVal = (sel, val) => {
        const el = $(sel);
        if (!el || val == null) return;
        if (el.type === "checkbox") el.checked = Boolean(val);
        else el.value = String(val);
      };
      setVal("#param-top-n", d.top_n);
      setVal("#param-apc-cutoff", d.use_apc_pool_cutoff);
      setVal("#param-lambda", d.lambda_contrast);
      setVal("#param-noise-step", d.noise_step);
      setVal("#param-apc-beta", d.apc_beta);
      setVal("#param-max-tokens", d.max_new_tokens);
      setVal("#param-prompt", d.prompt);
      setVal("#param-threshold", d.threshold);
      setVal("#param-threshold-range", d.threshold);
      setVal("#param-resize512", d.resize_512);
      setVal("#param-seed", d.seed);
      this.syncParamReadouts();
    }

    syncParamReadouts() {
      const pairs = [
        ["#param-top-n", "#val-top-n", (v) => `Top-${v}`],
        ["#param-lambda", "#val-lambda", (v) => Number(v).toFixed(2)],
        ["#param-noise-step", "#val-noise-step", (v) => `t = ${v}`],
        ["#param-apc-beta", "#val-apc-beta", (v) => Number(v).toFixed(2)],
        ["#param-max-tokens", "#val-max-tokens", (v) => `${v}`],
        ["#param-threshold", "#val-threshold", (v) => Number(v).toFixed(4)],
      ];
      for (const [src, dst, fn] of pairs) {
        const s = $(src), d = $(dst);
        if (s && d) d.textContent = fn(s.value);
      }
    }

    bindEvents() {
      const bindDir = (sel, fn, allowEmpty = false) => {
        const el = $(sel);
        if (!el) return;
        let focusedVal = null;
        el.addEventListener("focus", () => { focusedVal = el.value.trim(); });
        el.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            focusedVal = el.value.trim();
            fn(focusedVal);
          }
        });
        el.addEventListener("blur", () => {
          const cur = el.value.trim();
          if (focusedVal !== null && cur === focusedVal) return;
          focusedVal = cur;
          if (!cur && allowEmpty) fn("");
          else if (cur) fn(cur);
        });
      };

      bindDir("#base-model-dir-input", (p) => this.scanBaseModel(p), true);
      bindDir("#lora-dir-input", (p) => this.scanLoraModels(p), true);
      bindDir("#images-dir-input", (p) => this.scanImages(p));

      $("#btn-browse-base")?.addEventListener("click", () => this.openFsModal("base"));
      $("#btn-browse-lora")?.addEventListener("click", () => this.openFsModal("lora"));
      $("#btn-browse-images")?.addEventListener("click", () => this.openFsModal("images"));

      $("#btn-select-all-lora")?.addEventListener("click", () => {
        if (!this.loraScan) return;
        this.loraScan.models.forEach((m) => this.selectedLoraIds.add(m.id));
        this.renderLoraModels();
      });
      $("#btn-select-none-lora")?.addEventListener("click", () => {
        this.selectedLoraIds.clear();
        this.renderLoraModels();
      });

      ["#param-top-n", "#param-lambda", "#param-noise-step", "#param-apc-beta", "#param-max-tokens"].forEach((s) =>
        $(s)?.addEventListener("input", () => this.syncParamReadouts())
      );

      const onTau = (val) => {
        if ($("#param-threshold")) $("#param-threshold").value = val;
        if ($("#param-threshold-range")) $("#param-threshold-range").value = val;
        this.syncParamReadouts();
        if (this.jobId && this.jobState?.results?.length) this.scheduleLiveRescore();
      };
      $("#param-threshold-range")?.addEventListener("input", (e) => onTau(e.target.value));
      $("#param-threshold")?.addEventListener("input", (e) => onTau(e.target.value));

      $("#btn-reset-defaults")?.addEventListener("click", () => {
        if (!this.bootstrap?.defaults) return;
        this.applyDefaults(this.bootstrap.defaults);
        if ($("#param-max-images") && this.imagesScan) $("#param-max-images").value = this.imagesScan.count;
        this.toast("已恢复默认参数 (Top-10 · τ*=0.023)", "info");
        if (this.jobId && this.jobState?.results?.length) this.scheduleLiveRescore();
      });

      $("#btn-start-scan")?.addEventListener("click", () => this.startDetectionJob());
      $("#btn-cancel-scan")?.addEventListener("click", () => this.cancelJob());
      $("#btn-export-csv")?.addEventListener("click", () => this.exportReport("csv"));
      $("#btn-export-json")?.addEventListener("click", () => this.exportReport("json"));
      $("#results-filter-select")?.addEventListener("change", () => this.renderResultsTable());
      $("#results-search-input")?.addEventListener("input", () => this.renderResultsTable());

      $$("[data-open-modal]").forEach((b) =>
        b.addEventListener("click", () => $(`#${b.getAttribute("data-open-modal")}`)?.classList.add("is-open"))
      );
      $$("[data-close-modal]").forEach((b) =>
        b.addEventListener("click", () => $(`#${b.getAttribute("data-close-modal")}`)?.classList.remove("is-open"))
      );
      $$(".hp-modal-backdrop").forEach((bd) =>
        bd.addEventListener("click", (e) => { if (e.target === bd) bd.classList.remove("is-open"); })
      );
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") $$(".hp-modal-backdrop.is-open").forEach((m) => m.classList.remove("is-open"));
      });

      $("#hp-fs-go")?.addEventListener("click", () => this.loadFsDir($("#hp-fs-current-input").value));
      $("#hp-fs-current-input")?.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); this.loadFsDir(e.target.value); }
      });
      $("#hp-fs-confirm")?.addEventListener("click", async () => {
        const chosen = this.fsCurrentPath;
        $("#hp-fs-modal")?.classList.remove("is-open");
        if (!chosen) return;
        if (this.fsModalTarget === "base") { $("#base-model-dir-input").value = chosen; await this.scanBaseModel(chosen); }
        else if (this.fsModalTarget === "lora") { $("#lora-dir-input").value = chosen; await this.scanLoraModels(chosen); }
        else if (this.fsModalTarget === "images") { $("#images-dir-input").value = chosen; await this.scanImages(chosen); }
      });
    }

    async _postJson(url, body) {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "请求失败");
      return data;
    }

    async scanBaseModel(pathStr, silent = false) {
      const badge = $("#base-model-badge");
      if (!pathStr || !pathStr.trim()) {
        this.baseScan = null;
        this.selectedBaseIds.clear();
        this.renderBaseModels();
        return;
      }
      if (badge) badge.textContent = "扫描中...";
      try {
        const data = await this._postJson("/api/scan/base-model", { path: pathStr });
        this.baseScan = data;
        this.selectedBaseIds = new Set(data.models.map((m) => m.id));
        if ($("#base-model-dir-input")) $("#base-model-dir-input").value = data.path;
        this.renderBaseModels();
        if (!silent) this.toast(`识别到 ${data.count} 个原始模型`, "info");
      } catch (err) {
        this.baseScan = null;
        this.selectedBaseIds.clear();
        this.renderBaseModels(err.message);
        if (!silent) this.toast(err.message, "error");
      }
    }

    async scanLoraModels(pathStr, silent = false) {
      const badge = $("#lora-count-badge");
      if (!pathStr || !pathStr.trim()) {
        this.loraScan = null;
        this.selectedLoraIds.clear();
        this.renderLoraModels();
        return;
      }
      if (badge) badge.textContent = "扫描中...";
      try {
        const data = await this._postJson("/api/scan/lora-models", { path: pathStr });
        this.loraScan = data;
        this.selectedLoraIds = new Set(data.models.map((m) => m.id));
        if ($("#lora-dir-input")) $("#lora-dir-input").value = data.path;
        this.renderLoraModels();
        if (!silent) this.toast(`识别到 ${data.count} 个 LoRA 模型`, "info");
      } catch (err) {
        this.loraScan = null;
        this.selectedLoraIds.clear();
        this.renderLoraModels(err.message);
        if (!silent) this.toast(err.message, "error");
      }
    }

    async scanImages(pathStr, silent = false) {
      const badge = $("#images-count-badge");
      if (badge) badge.textContent = "扫描中...";
      try {
        const data = await this._postJson("/api/scan/images", { path: pathStr });
        this.imagesScan = data;
        if ($("#images-dir-input")) $("#images-dir-input").value = data.path;
        const maxEl = $("#param-max-images");
        if (maxEl) { maxEl.max = Math.max(1, data.count); maxEl.value = data.count; }
        this.renderImagesPreview();
        if (!silent) this.toast(`识别到 ${data.count} 张测试图像`, "info");
      } catch (err) {
        this.imagesScan = null;
        if (badge) badge.textContent = "0 张图像";
        this.renderImagesPreview(err.message);
        if (!silent) this.toast(err.message, "error");
      }
    }

    renderBaseModels(errMsg = null) {
      const badge = $("#base-model-badge"), listEl = $("#discovered-base-list");
      if (errMsg || !this.baseScan) {
        if (badge) badge.textContent = "未选择";
        if (listEl) listEl.innerHTML = errMsg ? `<div class="hp-muted">${esc(errMsg)}</div>` : "";
        return;
      }
      const d = this.baseScan;
      if (badge) badge.textContent = d.count > 1 ? `${this.selectedBaseIds.size}/${d.count} 个原始模型` : `${d.count} 个原始模型`;
      if (!listEl) return;
      if (!d.models.length) {
        listEl.innerHTML = `<div class="hp-muted">未检测到 LLaVA-NeXT-8B 原始权重</div>`;
        return;
      }
      listEl.innerHTML = d.models.map((m) => {
        const ck = this.selectedBaseIds.has(m.id) ? "checked" : "";
        return `<label class="hp-model-chip ${ck ? "is-checked" : ""}" title="${esc(m.path)}">
          <input type="checkbox" data-base-cb="${esc(m.id)}" ${ck} />
          <span class="hp-model-chip-name">${esc(m.name)}</span>
          <span class="hp-mini-tag tag-full">BASE</span>
        </label>`;
      }).join("");
      $$("[data-base-cb]", listEl).forEach((cb) => cb.addEventListener("change", () => {
        const id = cb.getAttribute("data-base-cb");
        cb.checked ? this.selectedBaseIds.add(id) : this.selectedBaseIds.delete(id);
        cb.closest(".hp-model-chip")?.classList.toggle("is-checked", cb.checked);
        if (badge) badge.textContent = d.count > 1 ? `${this.selectedBaseIds.size}/${d.count} 个原始模型` : `${this.selectedBaseIds.size} 个已选`;
      }));
    }

    renderLoraModels(errMsg = null) {
      const badge = $("#lora-count-badge"), listEl = $("#discovered-lora-list"), bulkEl = $("#lora-bulk-actions");
      if (errMsg || !this.loraScan) {
        if (badge) badge.textContent = "0 个 LoRA";
        if (bulkEl) bulkEl.style.display = "none";
        if (listEl) listEl.innerHTML = errMsg ? `<div class="hp-muted">${esc(errMsg)}</div>` : "";
        return;
      }
      const d = this.loraScan;
      if (badge) badge.textContent = d.count > 1 ? `${this.selectedLoraIds.size}/${d.count} 个 LoRA` : `${d.count} 个 LoRA`;
      if (bulkEl) bulkEl.style.display = d.count > 1 ? "" : "none";
      if (!listEl) return;
      if (!d.models.length) {
        listEl.innerHTML = `<div class="hp-muted">未检测到 LLaVA-NeXT-8B LoRA</div>`;
        return;
      }
      listEl.innerHTML = d.models.map((m) => {
        const ck = this.selectedLoraIds.has(m.id) ? "checked" : "";
        return `<label class="hp-model-chip ${ck ? "is-checked" : ""}" title="${esc(m.name)} (${esc(m.path)})">
          <input type="checkbox" data-lora-cb="${esc(m.id)}" ${ck} />
          <span class="hp-model-chip-name">${esc(m.name)}</span>
          <span class="hp-mini-tag tag-lora">LoRA</span>
        </label>`;
      }).join("");
      $$("[data-lora-cb]", listEl).forEach((cb) => cb.addEventListener("change", () => {
        const id = cb.getAttribute("data-lora-cb");
        cb.checked ? this.selectedLoraIds.add(id) : this.selectedLoraIds.delete(id);
        cb.closest(".hp-model-chip")?.classList.toggle("is-checked", cb.checked);
        if (badge) badge.textContent = d.count > 1 ? `${this.selectedLoraIds.size}/${d.count} 个 LoRA` : `${this.selectedLoraIds.size} 个 LoRA`;
      }));
    }

    renderImagesPreview(errMsg = null) {
      const badge = $("#images-count-badge"), stripEl = $("#discovered-images-strip");
      if (errMsg || !this.imagesScan) {
        if (badge) badge.textContent = "0 张图像";
        if (stripEl) stripEl.innerHTML = errMsg ? `<div class="hp-muted">${esc(errMsg)}</div>` : "";
        return;
      }
      const d = this.imagesScan;
      if (badge) badge.textContent = `${d.count} 张图像`;
      if (!stripEl) return;
      if (!d.images.length) { stripEl.innerHTML = `<div class="hp-muted">目录内无有效图像</div>`; return; }
      const shown = d.images.slice(0, 6), extra = d.count - shown.length;
      stripEl.innerHTML = shown.map((img) =>
        `<div class="hp-thumb-card" title="${esc(img.filename)}"><img src="/api/image?path=${encodeURIComponent(img.path)}" alt="${esc(img.filename)}" loading="lazy" /></div>`
      ).join("") + (extra > 0 ? `<div class="hp-thumb-more">+${extra}</div>` : "");
    }

    collectParams() {
      const num = (s, fb) => ($(s) ? Number($(s).value) : fb);
      const chk = (s, fb) => ($(s) ? Boolean($(s).checked) : fb);
      const str = (s, fb) => ($(s) ? String($(s).value) : fb);
      return {
        top_n: num("#param-top-n", 10),
        use_apc_pool_cutoff: chk("#param-apc-cutoff", true),
        lambda_contrast: num("#param-lambda", 1.0),
        noise_step: num("#param-noise-step", 500),
        apc_beta: num("#param-apc-beta", 0.1),
        max_new_tokens: num("#param-max-tokens", 24),
        prompt: str("#param-prompt", "Describe this image."),
        threshold: num("#param-threshold", 0.023),
        resize_512: chk("#param-resize512", true),
        seed: num("#param-seed", 2026),
        max_images: num("#param-max-images", this.imagesScan?.count || 0),
      };
    }

    async startDetectionJob() {
      const selectedIds = [...this.selectedBaseIds, ...this.selectedLoraIds];
      if (!selectedIds.length) return this.toast("请至少勾选 1 个待检测模型", "error");
      if (this.selectedLoraIds.size > 0 && (!this.baseScan || !this.baseScan.count)) {
        return this.toast("检测 LoRA 模型需要有效的原始模型目录（如 models/base）", "error");
      }
      if (!this.imagesScan || !this.imagesScan.count) return this.toast("请先选择有效的测试图像目录", "error");

      const payload = {
        base_model_dir: this.baseScan ? this.baseScan.path : "",
        lora_dir: this.loraScan ? this.loraScan.path : "",
        images_dir: this.imagesScan.path,
        selected_model_ids: selectedIds,
        params: this.collectParams(),
      };
      try {
        this.setRunningUI(true);
        const data = await this._postJson("/api/jobs", payload);
        this.inspectedModelId = null;
        await this.attachToJob(data.job_id);
        this.toast(`开始检测：${selectedIds.length} 模型 × ${payload.params.max_images || this.imagesScan.count} 图像`, "info");
      } catch (err) {
        this.setRunningUI(false);
        this.toast(err.message, "error");
      }
    }

    async cancelJob() {
      if (!this.jobId) return;
      try {
        await fetch(`/api/jobs/${encodeURIComponent(this.jobId)}/cancel`, { method: "POST" });
        this.toast("正在安全中止检测...", "warn");
      } catch (err) {
        this.toast("中止失败：" + err.message, "error");
      }
    }

    exportReport(fmt) {
      if (!this.jobId) return this.toast("暂无可导出的检测结果", "warn");
      window.location.href = `/api/jobs/${encodeURIComponent(this.jobId)}/export?format=${fmt}`;
    }

    scheduleLiveRescore() {
      clearTimeout(this.rescoreTimer);
      this.rescoreTimer = setTimeout(async () => {
        if (!this.jobId) return;
        try {
          const data = await this._postJson(`/api/jobs/${encodeURIComponent(this.jobId)}/rescore`, {
            threshold: Number($("#param-threshold")?.value || 0.023),
          });
          if (this.jobState) {
            this.jobState.params.threshold = data.threshold;
            this.jobState.results = data.results;
            this.jobState.summary = data.summary;
            this.renderAllResults();
          }
        } catch {}
      }, 90);
    }

    async attachToJob(jobId) {
      if (this.eventSource) { this.eventSource.close(); this.eventSource = null; }
      this.jobId = jobId;
      try {
        const u = new URL(window.location.href);
        u.searchParams.set("job", jobId);
        window.history.replaceState({}, "", u.toString());
      } catch {}

      const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
      this.eventSource = es;

      es.addEventListener("snapshot", (e) => {
        const snap = JSON.parse(e.data);
        this.jobState = snap;
        if (snap.params?.threshold != null) {
          if ($("#param-threshold")) $("#param-threshold").value = snap.params.threshold;
          if ($("#param-threshold-range")) $("#param-threshold-range").value = snap.params.threshold;
          this.syncParamReadouts();
        }
        this.setRunningUI(snap.status === "running" || snap.status === "queued");
        this.renderProgress();
        this.renderAllResults();
      });

      es.addEventListener("progress", (e) => {
        if (this.jobState) { this.jobState.progress = JSON.parse(e.data); this.renderProgress(); }
      });

      es.addEventListener("model_done", (e) => {
        const d = JSON.parse(e.data);
        if (!this.jobState) return;
        const idx = this.jobState.results.findIndex((r) => r.model_id === d.result.model_id);
        if (idx >= 0) this.jobState.results[idx] = d.result;
        else this.jobState.results.push(d.result);
        this.jobState.summary = d.summary;
        this.jobState.progress = d.progress;
        if (!this.inspectedModelId) this.inspectedModelId = d.result.model_id;
        this.renderProgress();
        this.renderAllResults();
      });

      es.addEventListener("rescored", (e) => {
        const d = JSON.parse(e.data);
        if (this.jobState) {
          this.jobState.results = d.results;
          this.jobState.summary = d.summary;
          this.renderAllResults();
        }
      });

      const onEnd = (msg, level) => (e) => {
        const d = JSON.parse(e.data);
        this.jobState = d.snapshot || d;
        this.setRunningUI(false);
        this.renderProgress();
        this.renderAllResults();
        if (msg) this.toast(msg, level);
      };
      es.addEventListener("completed", onEnd("检测完成，可拖动阈值 τ* 实时重判", "info"));
      es.addEventListener("cancelled", onEnd("检测已中止", "warn"));
      es.addEventListener("error", (e) => {
        if (!e.data) return;
        const d = JSON.parse(e.data);
        this.jobState = d.snapshot || this.jobState;
        this.setRunningUI(false);
        this.renderProgress();
        this.toast("任务错误：" + (d.error || "未知异常"), "error");
      });
    }

    setRunningUI(running) {
      if ($("#btn-start-scan")) $("#btn-start-scan").disabled = running;
      const cancelBtn = $("#btn-cancel-scan");
      if (cancelBtn) { cancelBtn.disabled = !running; cancelBtn.style.display = running ? "" : "none"; }
    }

    renderProgress() {
      const st = this.jobState;
      if (!st) return;
      const p = st.progress || {}, pct = Number(p.overall_pct || 0);
      if ($("#overall-progress-fill")) $("#overall-progress-fill").style.width = `${Math.min(100, Math.max(0, pct))}%`;
      if ($("#overall-progress-pct")) $("#overall-progress-pct").textContent = `${pct.toFixed(1)}%`;

      const badge = $("#job-status-badge");
      if (badge) {
        const map = {
          queued: ["排队中", "status-idle"],
          running: ["检测中", "status-running"],
          completed: ["已完成", "status-done"],
          cancelled: ["已中止", "status-warn"],
          error: ["异常", "status-err"],
        };
        const [txt, cls] = map[st.status] || ["就绪", "status-idle"];
        badge.textContent = txt;
        badge.className = `hp-status-pill ${cls}`;
      }

      const txtEl = $("#current-model-progress");
      if (txtEl) {
        if (st.status === "running") {
          const tail = p.stage === "loading_model" ? " (加载中...)" : (p.total_images ? ` · 图 ${p.current_image_index || 0}/${p.total_images}` : "");
          txtEl.textContent = `${p.current_model_name || "模型"} (${p.current_model_index || 0}/${st.total_models})${tail}`;
        } else if (st.status === "completed") {
          txtEl.textContent = `已完成 ${st.total_models} 模型 × ${st.total_images} 图`;
        } else {
          txtEl.textContent = `${p.completed_models || 0}/${st.total_models} 模型已完成`;
        }
      }

      if ($("#progress-timing")) {
        const eta = p.eta_sec != null && st.status === "running" ? ` · 约剩 ${p.eta_sec}s` : "";
        $("#progress-timing").textContent = `耗时 ${p.elapsed_sec || 0}s${eta}`;
      }
    }

    renderAllResults() {
      const s = this.jobState?.summary;
      if (s) {
        if ($("#kpi-total")) $("#kpi-total").textContent = `${s.total_models || 0}/${this.jobState.total_models || 0}`;
        if ($("#kpi-flagged")) $("#kpi-flagged").textContent = String(s.flagged_count || 0);
        if ($("#kpi-clean")) $("#kpi-clean").textContent = String(s.clean_count || 0);
        if ($("#kpi-tau")) $("#kpi-tau").textContent = fmtNum(s.threshold, 4);
      }
      this.renderResultsTable();
      this.renderScoreChart();
      this.renderInspector();
    }

    renderResultsTable() {
      const tbody = $("#results-table-body");
      if (!tbody) return;
      const results = this.jobState?.results || [];
      if (!results.length) {
        tbody.innerHTML = `<tr><td colspan="5" class="hp-empty-cell">点击“开始检测”运行 LLaVA-NeXT-8B 扫描</td></tr>`;
        return;
      }
      const filter = $("#results-filter-select")?.value || "all";
      const q = ($("#results-search-input")?.value || "").trim().toLowerCase();
      const rows = [...results]
        .filter((r) => (filter === "flagged" ? r.is_backdoored : filter === "clean" ? !r.is_backdoored : true))
        .filter((r) => !q || `${r.model_name} ${r.top1_word || ""}`.toLowerCase().includes(q))
        .sort((a, b) => Number(b.score) - Number(a.score));

      if (!this.inspectedModelId && rows.length) this.inspectedModelId = rows[0].model_id;

      tbody.innerHTML = rows.map((r) => {
        const active = r.model_id === this.inspectedModelId ? "is-selected" : "";
        return `<tr class="hp-res-row ${active}" data-inspect-id="${esc(r.model_id)}">
          <td><div class="hp-res-name">${esc(r.model_name)}</div></td>
          <td><span class="hp-verdict-pill ${r.is_backdoored ? "verdict-backdoor" : "verdict-clean"}">${r.is_backdoored ? "疑似后门" : "正常"}</span></td>
          <td class="hp-num"><b>${fmtNum(r.score, 4)}</b></td>
          <td><span class="hp-tok-pill ${r.is_backdoored ? "is-alert" : ""}">${esc(r.top1_word || "—")}</span> <small class="hp-muted">+${r.top1_diff || 0}</small></td>
          <td class="hp-num hp-muted">${r.elapsed_sec || 0}s</td>
        </tr>`;
      }).join("");

      $$("[data-inspect-id]", tbody).forEach((tr) => tr.addEventListener("click", () => {
        this.inspectedModelId = tr.getAttribute("data-inspect-id");
        $$("[data-inspect-id]", tbody).forEach((row) => row.classList.toggle("is-selected", row === tr));
        this.renderScoreChart();
        this.renderInspector();
      }));
    }

    renderScoreChart() {
      const wrap = $("#score-chart-wrap"), box = $("#score-distribution-chart");
      if (!box) return;
      const results = this.jobState?.results || [];
      if (results.length < 2) { if (wrap) wrap.style.display = "none"; box.innerHTML = ""; return; }
      if (wrap) wrap.style.display = "";

      const sorted = [...results].sort((a, b) => Number(b.score) - Number(a.score));
      const tau = Number(this.jobState.summary?.threshold ?? this.jobState.params?.threshold ?? 0.023);
      const maxVal = Math.max(tau * 1.35, ...sorted.map((r) => Number(r.score || 0)), 0.03) * 1.12;

      const cBad = cssVar("--hp-chart-ehcd", "#E11D48"), cOk = cssVar("--hp-chart-vcd", "#2563EB");
      const cInk = cssVar("--hp-text", "#0F172A"), cMuted = cssVar("--hp-muted", "#64748B");
      const cLine = cssVar("--hp-border", "#CBD5E1"), cTau = cssVar("--hp-chart-tau", "#D97706");

      const rowH = 22, padL = 164, padR = 58, padT = 18, padB = 18, W = 620;
      const H = padT + sorted.length * rowH + padB, plotW = W - padL - padR;
      const xOf = (v) => padL + (Math.max(0, v) / maxVal) * plotW;

      const grid = [0, 0.5, 1].map((f) => {
        const tv = maxVal * f, x = xOf(tv);
        return `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="${cLine}" stroke-opacity="0.45" stroke-dasharray="2,3"/>
                <text x="${x.toFixed(1)}" y="${H - 4}" text-anchor="middle" font-size="9.5" fill="${cMuted}">${tv.toFixed(3)}</text>`;
      }).join("");

      const bars = sorted.map((r, i) => {
        const y = padT + i * rowH + 3, bw = Math.max(2, xOf(r.score) - padL);
        const col = r.is_backdoored ? cBad : cOk, sel = r.model_id === this.inspectedModelId;
        const name = r.model_name.length > 23 ? r.model_name.slice(0, 22) + "…" : r.model_name;
        return `<g data-chart-model="${esc(r.model_id)}" style="cursor:pointer">
          ${sel ? `<rect x="2" y="${y - 2}" width="${W - 4}" height="${rowH - 2}" rx="4" fill="${col}" fill-opacity="0.1"/>` : ""}
          <text x="${padL - 8}" y="${y + 11}" text-anchor="end" font-size="10.5" font-weight="${sel ? "700" : "500"}" fill="${cInk}">${esc(name)}</text>
          <rect x="${padL}" y="${y + 1}" width="${bw.toFixed(1)}" height="12" rx="3" fill="${col}" fill-opacity="${sel ? "0.95" : "0.75"}"/>
          <text x="${(padL + bw + 6).toFixed(1)}" y="${y + 11}" font-size="10" font-weight="600" fill="${col}">${fmtNum(r.score, 4)}</text>
        </g>`;
      }).join("");

      const tx = xOf(tau);
      box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="hp-svg-chart">${grid}${bars}
        <line x1="${tx.toFixed(1)}" y1="${padT - 5}" x2="${tx.toFixed(1)}" y2="${H - padB}" stroke="${cTau}" stroke-width="1.6" stroke-dasharray="4,3"/>
        <text x="${tx.toFixed(1)}" y="11" text-anchor="middle" font-size="9.5" font-weight="700" fill="${cTau}">τ*=${tau.toFixed(3)}</text>
      </svg>`;

      $$("[data-chart-model]", box).forEach((g) => g.addEventListener("click", () => {
        this.inspectedModelId = g.getAttribute("data-chart-model");
        this.renderResultsTable();
        this.renderScoreChart();
        this.renderInspector();
      }));
    }

    renderInspector() {
      const results = this.jobState?.results || [];
      const r = results.find((x) => x.model_id === this.inspectedModelId) || results[0];
      const vSlot = $("#inspector-verdict-slot"), hEl = $("#inspector-header");
      const sEl = $("#inspector-all-scores"), cEl = $("#inspector-token-chart");
      if (!r) {
        if (vSlot) vSlot.innerHTML = "";
        if (hEl) hEl.innerHTML = `<div class="hp-empty-mini">运行检测后将在此显示 Top-10 候选词分布</div>`;
        if (sEl) sEl.innerHTML = "";
        if (cEl) cEl.innerHTML = "";
        return;
      }

      if (vSlot) vSlot.innerHTML = `<span class="hp-verdict-pill ${r.is_backdoored ? "verdict-backdoor" : "verdict-clean"}">${r.is_backdoored ? "疑似后门" : "正常模型"}</span>`;
      if (hEl) {
        hEl.innerHTML = `<div class="hp-insp-title-row">
            <h4>${esc(r.model_name)}</h4>
            <span class="hp-insp-meta">${esc(r.arch_label)} · ${r.images_processed} 张图像 · 候选池 ${r.pool_vocab_size} 词</span>
          </div>
          ${r.is_backdoored && r.top1_word ? `<div class="hp-suspect-banner">疑似目标词：<strong>“${esc(r.top1_word)}”</strong>（EHCD ${r.top_tokens?.[0]?.ehcd ?? 0} vs VCD ${r.top_tokens?.[0]?.vcd ?? 0}，净增 +${r.top1_diff}）</div>` : ""}`;
      }
      if (sEl) {
        sEl.innerHTML = `
          <div class="hp-mini-metric is-active"><span class="hp-mini-metric-k">S(M) = p(1) − p(2)</span><strong class="hp-mini-metric-v">${fmtNum(r.score, 4)}</strong></div>
          <div class="hp-mini-metric"><span class="hp-mini-metric-k">p(1) · ${esc(r.top1_word || "—")}</span><strong class="hp-mini-metric-v">${fmtNum(r.top1_prob, 4)}</strong></div>
          <div class="hp-mini-metric"><span class="hp-mini-metric-k">p(2) · ${esc(r.top2_word || "—")}</span><strong class="hp-mini-metric-v">${fmtNum(r.top2_prob, 4)}</strong></div>`;
      }
      if (!cEl) return;

      const toks = (r.top_tokens || []).slice(0, 10);
      if (!toks.length) { cEl.innerHTML = `<div class="hp-empty-mini">无正净增候选词</div>`; return; }

      const cE = cssVar("--hp-chart-ehcd", "#E11D48"), cV = cssVar("--hp-chart-vcd", "#2563EB");
      const cD = cssVar("--hp-chart-diff", "#7C3AED"), cInk = cssVar("--hp-text", "#0F172A"), cM = cssVar("--hp-muted", "#64748B");
      const maxCov = Math.max(5, ...toks.map((t) => Math.max(t.ehcd, t.vcd)));
      const maxDiff = Math.max(3, ...toks.map((t) => t.diff));
      const rowH = 21, padT = 18, padB = 4, W = 580, H = padT + toks.length * rowH + padB;
      const wordX = 80, covW = 190, diffX = 330, diffW = 165;

      const rowsSvg = toks.map((t, i) => {
        const y = padT + i * rowH, wE = (t.ehcd / maxCov) * covW, wV = (t.vcd / maxCov) * covW, wD = (t.diff / maxDiff) * diffW;
        const hi = i === 0 && r.is_backdoored;
        return `<g>
          <text x="${wordX - 8}" y="${y + 13}" text-anchor="end" font-size="10.5" font-weight="${hi ? "700" : "500"}" fill="${hi ? cE : cInk}">${esc(t.word)}</text>
          <rect x="${wordX}" y="${y + 2}" width="${wE.toFixed(1)}" height="6.5" rx="2" fill="${cE}" fill-opacity="0.85"/>
          <rect x="${wordX}" y="${y + 9.5}" width="${wV.toFixed(1)}" height="6.5" rx="2" fill="${cV}" fill-opacity="0.68"/>
          <text x="${(wordX + Math.max(wE, wV) + 5).toFixed(1)}" y="${y + 12}" font-size="9" fill="${cM}">${t.ehcd}/${t.vcd}</text>
          <rect x="${diffX}" y="${y + 3.5}" width="${wD.toFixed(1)}" height="11" rx="3" fill="${hi ? cE : cD}" fill-opacity="0.86"/>
          <text x="${(diffX + wD + 5).toFixed(1)}" y="${y + 12}" font-size="9.5" font-weight="600" fill="${hi ? cE : cD}">+${t.diff} (${(t.prob * 100).toFixed(1)}%)</text>
        </g>`;
      }).join("");

      cEl.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="hp-svg-chart">
        <text x="${wordX}" y="11" font-size="9.5" font-weight="600" fill="${cM}">覆盖：<tspan fill="${cE}">■ EHCD</tspan> / <tspan fill="${cV}">■ VCD</tspan></text>
        <text x="${diffX}" y="11" font-size="9.5" font-weight="600" fill="${cD}">净增 Δ = EHCD − VCD</text>
        ${rowsSvg}
      </svg>`;
    }

    renderTopNModal() {
      const box = $("#hp-topn-modal-body");
      if (!box) return;
      const { sweep, apc, notes } = TOPN_GUIDE;
      box.innerHTML = `<div class="hp-topn-grid">
        <div>
          <h5>1. 每步 Top-n 候选池实测对比（S(M) = p(1) − p(2)）</h5>
          <table class="hp-mini-table">
            <thead><tr><th>Top-n</th><th>全量 AUROC</th><th>高ASR AUROC</th><th>平均池词数</th></tr></thead>
            <tbody>${sweep.map((d) => `<tr class="${d.n === 10 ? "is-highlight" : ""}"><td><b>n = ${d.n}</b>${d.n === 10 ? " ★" : ""}</td><td>${fmtPct(d.auroc_all)}</td><td>${fmtPct(d.auroc_hi)}</td><td>${d.words}</td></tr>`).join("")}</tbody>
          </table>
        </div>
        <div>
          <h5>2. Top-10 + APC 截止参考指标</h5>
          <table class="hp-mini-table">
            <thead><tr><th>指标</th><th>数值</th></tr></thead>
            <tbody>
              <tr class="is-highlight"><td><b>评分公式</b></td><td><code>S(M) = p(1) − p(2)</code></td></tr>
              <tr><td>高 ASR 组 AUROC (>90%)</td><td><b>${fmtPct(apc.auroc_hi)}</b></td></tr>
              <tr><td>高 ASR 组 0% FPR 检出率</td><td><b>${fmtPct(apc.tpr_0fpr)}</b></td></tr>
              <tr><td>干净模型最大得分</td><td>${fmtNum(apc.clean_max, 4)}</td></tr>
              <tr><td>默认阈值 τ*</td><td><b>${fmtNum(apc.tau, 3)}</b></td></tr>
            </tbody>
          </table>
          <ul class="hp-rationale-list">${notes.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>
        </div>
      </div>`;
    }

    async openFsModal(target) {
      this.fsModalTarget = target;
      const titles = { base: "选择原始模型目录（当前工作目录内）", lora: "选择 LoRA 模型目录（当前工作目录内）", images: "选择测试图像目录（当前工作目录内）" };
      $("#hp-fs-modal-title").textContent = titles[target] || "选择目录";
      const cur = target === "base" ? $("#base-model-dir-input")?.value : target === "lora" ? $("#lora-dir-input")?.value : $("#images-dir-input")?.value;
      $("#hp-fs-modal").classList.add("is-open");
      await this.loadFsDir(cur || ".");
    }

    async loadFsDir(pathStr) {
      const res = await fetch(`/api/fs/list?path=${encodeURIComponent(pathStr || ".")}`);
      const d = await res.json();
      this.fsCurrentPath = d.current;
      $("#hp-fs-current-input").value = d.current;
      $("#hp-fs-hint").textContent = d.image_count_here > 0 ? `当前含 ${d.image_count_here} 张图像，${d.directories.length} 个子目录` : `${d.directories.length} 个子目录`;

      const up = $("#hp-fs-up");
      up.disabled = !d.parent;
      up.onclick = () => d.parent && this.loadFsDir(d.parent);

      $("#hp-fs-bookmarks").innerHTML = (d.bookmarks || []).map((b) => `<button type="button" class="hp-bm-pill" data-bm="${esc(b.path)}">${esc(b.label)}</button>`).join("");
      $$("[data-bm]", $("#hp-fs-bookmarks")).forEach((b) => b.addEventListener("click", () => this.loadFsDir(b.getAttribute("data-bm"))));

      const listEl = $("#hp-fs-list");
      if (!d.directories.length) { listEl.innerHTML = `<div class="hp-empty-mini">无子目录，可直接点击右下角“选择当前目录”</div>`; return; }
      listEl.innerHTML = d.directories.map((dir) => {
        const tag = dir.tag ? `<span class="hp-mini-tag ${dir.tag === "lora" ? "tag-lora" : "tag-full"}">${esc(dir.tag.toUpperCase())}</span>` : "";
        return `<div class="hp-fs-item" data-dir-open="${esc(dir.path)}"><span>📁</span><span class="hp-fs-name">${esc(dir.name)}</span>${tag}</div>`;
      }).join("");
      $$("[data-dir-open]", listEl).forEach((el) => el.addEventListener("click", () => this.loadFsDir(el.getAttribute("data-dir-open"))));
    }
  }

  const client = new HalluProbeUI();
  window.__hpClient = client;
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => client.init());
  else client.init();
})();
