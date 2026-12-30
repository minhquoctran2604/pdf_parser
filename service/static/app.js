(function () {
  "use strict";

  const cfg = window.CONVERTER_CONFIG || {};
  const API_BASE = String(cfg.apiBaseUrl || "").trim().replace(/\/+$/, "");
  const API_LABEL = API_BASE || window.location.origin;

  const $ = (id) => document.getElementById(id);
  let lastMarkdown = "";
  let lastFilename = "ket-qua.md";

  function setStatus(text, kind) {
    const el = $("status");
    el.textContent = text || "";
    el.className = "status" + (kind ? " " + kind : "");
  }

  function setServer(ok, detail) {
    const el = $("server");
    el.className = "server " + (ok ? "ok" : "err");
    el.textContent = ok
      ? "Máy chủ: đã kết nối (" + API_LABEL + ")"
      : "Máy chủ: chưa kết nối (" + API_LABEL + ")" + (detail ? " — " + detail : "");
  }

  async function fetchWithTimeout(url, options, ms) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), ms);
    try {
      return await fetch(url, Object.assign({}, options, { signal: ctrl.signal }));
    } finally {
      clearTimeout(timer);
    }
  }

  async function checkHealth() {
    try {
      const res = await fetchWithTimeout(API_BASE + "/health", { method: "GET" }, 6000);
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      setServer(data.status === "ok", "");
    } catch (err) {
      const reason = err && err.name === "AbortError"
        ? "hết thời gian chờ"
        : "kiểm tra apiBaseUrl trong config.js và CORS trên backend";
      setServer(false, reason);
    }
  }

  function errorMessage(data, fallback) {
    if (data && data.error && data.error.message) {
      return data.error.code ? "[" + data.error.code + "] " + data.error.message : data.error.message;
    }
    if (data && typeof data.detail === "string") return data.detail;
    return fallback;
  }

  function downloadMarkdown() {
    if (!lastMarkdown) return;
    const blob = new Blob([lastMarkdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = lastFilename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function convert() {
    const input = $("file");
    const file = input.files && input.files[0];
    if (!file) {
      setStatus("Hãy chọn một file PDF trước.", "err");
      return;
    }
    if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
      setStatus("File đã chọn không phải PDF.", "err");
      return;
    }

    const button = $("run");
    button.disabled = true;
    $("resultCard").classList.add("hidden");
    setStatus("Đang tải lên và chuyển đổi " + file.name + "...", "busy");

    const form = new FormData();
    form.append("file", file, file.name);
    const headers = {};
    const key = $("apiKey").value.trim();
    if (key) headers["X-API-Key"] = key;

    try {
      const res = await fetchWithTimeout(API_BASE + "/convert", {
        method: "POST",
        headers: headers,
        body: form
      }, 15 * 60 * 1000);

      let data = null;
      try { data = await res.json(); } catch (e) { data = null; }

      if (!res.ok) {
        setStatus("Chuyển đổi thất bại: " + errorMessage(data, "HTTP " + res.status), "err");
        return;
      }
      if (!data || typeof data.markdown !== "string") {
        setStatus("Phản hồi từ máy chủ không hợp lệ (thiếu markdown).", "err");
        return;
      }

      lastMarkdown = data.markdown;
      lastFilename = (file.name.replace(/\.pdf$/i, "") || "ket-qua") + ".md";
      $("out").textContent = data.markdown;
      const meta = data.metadata || {};
      const parts = [];
      if (meta.page_count != null) parts.push(meta.page_count + " trang");
      if (meta.engine) parts.push("engine: " + meta.engine);
      if (meta.processing_time_seconds != null) parts.push(meta.processing_time_seconds + " giây");
      if (Array.isArray(data.images)) parts.push(data.images.length + " ảnh");
      $("meta").textContent = parts.join(" · ");
      $("resultCard").classList.remove("hidden");
      setStatus("Chuyển đổi xong: " + file.name, "ok");
      setServer(true, "");
    } catch (err) {
      const aborted = err && err.name === "AbortError";
      const text = aborted
        ? "Máy chủ phản hồi quá lâu. Hãy thử lại sau."
        : "Không kết nối được máy chủ API tại " + API_LABEL + ". Kiểm tra backend đang chạy, đúng URL trong config.js và cấu hình CORS.";
      setStatus(text, "err");
      setServer(false, "không gọi được API");
    } finally {
      button.disabled = false;
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    $("run").addEventListener("click", convert);
    $("download").addEventListener("click", downloadMarkdown);
    checkHealth();
  });
})();
