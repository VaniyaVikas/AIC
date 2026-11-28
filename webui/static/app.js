// Progressive enhancement only: every page works without JavaScript.
(function () {
  "use strict";
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  // mobile navigation
  var toggle = $("[data-nav-toggle]");
  if (toggle) toggle.addEventListener("click", function () {
    var open = document.body.classList.toggle("nav-open");
    toggle.setAttribute("aria-expanded", open ? "true" : "false");
  });

  // flash messages: dismiss + auto-hide non-errors
  $$(".flash").forEach(function (el) {
    var close = $(".flash-x", el);
    if (close) close.addEventListener("click", function () { el.remove(); });
    if (!el.classList.contains("error")) setTimeout(function () { el.classList.add("hide"); }, 6000);
  });

  // confirm destructive actions
  document.addEventListener("submit", function (e) {
    var msg = e.target.getAttribute && e.target.getAttribute("data-confirm");
    if (msg && !window.confirm(msg)) e.preventDefault();
  });

  // suggestion chips fill the nearest input
  $$("[data-fill]").forEach(function (chip) {
    chip.addEventListener("click", function () {
      var input = $(chip.getAttribute("data-target") || "input[name=content]");
      if (input) { input.value = chip.getAttribute("data-fill"); input.focus(); }
      var mode = chip.getAttribute("data-mode");
      if (mode) { var r = $("input[name=mode][value=" + mode + "]"); if (r) r.checked = true; }
    });
  });

  // file picker label + drag highlight
  $$(".dropzone").forEach(function (dz) {
    var input = $("input[type=file]", dz), label = $(".dz-name", dz);
    if (!input) return;
    input.addEventListener("change", function () { if (label) label.textContent = input.files.length ? input.files[0].name : "No file chosen"; });
    ["dragenter", "dragover"].forEach(function (ev) { dz.addEventListener(ev, function (e) { e.preventDefault(); dz.classList.add("drag"); }); });
    ["dragleave", "drop"].forEach(function (ev) { dz.addEventListener(ev, function () { dz.classList.remove("drag"); }); });
  });

  // keep chat scrolled to the newest message
  var chat = $(".chat-scroll");
  if (chat) chat.scrollTop = chat.scrollHeight;

  // live refresh of running workflows: swap #live without a full page reload
  var live = $("#live");
  if (live && document.body.hasAttribute("data-live")) {
    var timer = setInterval(function () {
      fetch(window.location.href, { credentials: "same-origin", headers: { "X-Requested-With": "fetch" } })
        .then(function (r) { return r.ok ? r.text() : null; })
        .then(function (html) {
          if (!html) return;
          var doc = new DOMParser().parseFromString(html, "text/html");
          var fresh = $("#live", doc);
          if (fresh) live.innerHTML = fresh.innerHTML;
          if (!doc.body.hasAttribute("data-live")) { clearInterval(timer); document.body.removeAttribute("data-live"); }
        })
        .catch(function () {});
    }, 2500);
  }
})();
