/* Slides: arrows / Space / PageUp / PageDown / Home / End, F = fullscreen, L = Lao ↔ English.
   Works offline (double-click index.html) and from the app's local server. */
(function () {
  "use strict";

  // The 16 course topics: name, where they are in the app, ★ = used in the real pipeline, slide that explains them
  var TOPICS = {
    1:  { en: "Black-and-white images", lo: "ຮູບພາບຂາວດຳ", page: ["Lab › Basics", "ຫ້ອງທົດລອງ › ພື້ນຖານ"], star: false, slide: 6 },
    2:  { en: "Grayscale images", lo: "ຮູບພາບສີເທົາ", page: ["Lab › Basics · ORB/SIFT, template input", "ຫ້ອງທົດລອງ › ພື້ນຖານ · ຂໍ້ມູນເຂົ້າ ORB/SIFT"], star: true, slide: 6 },
    3:  { en: "Image histograms", lo: "ຮິສໂຕແກຣມຂອງຮູບພາບ", page: ["Lab › Basics · Reference face", "ຫ້ອງທົດລອງ › ພື້ນຖານ · ຂໍ້ມູນໃບໜ້າທັງໝົດ"], star: true, slide: 6 },
    4:  { en: "Thresholding", lo: "ການກຳນົດຄ່າເກນ", page: ["Lab › Enhancement", "ຫ້ອງທົດລອງ › ການປັບປຸງ"], star: false, slide: 7 },
    5:  { en: "Histogram equalization", lo: "ການປັບສົມດຸນຮິສໂຕແກຣມ", page: ["Lab › Enhancement · CLAHE in search", "ຫ້ອງທົດລອງ › ການປັບປຸງ · CLAHE ໃນການຄົ້ນຫາ"], star: true, slide: 7 },
    6:  { en: "Image filtering", lo: "ການກັ່ນຕອງຮູບພາບ", page: ["Lab › Enhancement · Gaussian denoise", "ຫ້ອງທົດລອງ › ການປັບປຸງ · Gaussian ໃນການຄົ້ນຫາ"], star: true, slide: 7 },
    7:  { en: "Morphological operations", lo: "ການດຳເນີນການທາງຮູບຮ່າງ", page: ["Lab › Morphology & Edges", "ຫ້ອງທົດລອງ › ຮູບຮ່າງ ແລະ ຂອບ"], star: false, slide: 7 },
    8:  { en: "Edge detection", lo: "ການກວດຫາຂອບ", page: ["Lab › Morphology & Edges", "ຫ້ອງທົດລອງ › ຮູບຮ່າງ ແລະ ຂອບ"], star: false, slide: 7 },
    9:  { en: "Template matching", lo: "ການຈັບຄູ່ແມ່ແບບ", page: ["Lab › Features · Reference face", "ຫ້ອງທົດລອງ › ຈຸດເດັ່ນ · ຂໍ້ມູນໃບໜ້າທັງໝົດ"], star: true, slide: 8 },
    10: { en: "ORB and SIFT matching", lo: "ການຈັບຄູ່ ORB ແລະ SIFT", page: ["Lab › Features & Matching", "ຫ້ອງທົດລອງ › ຈຸດເດັ່ນ ແລະ ການຈັບຄູ່"], star: false, slide: 8 },
    11: { en: "Color models", lo: "ແບບຈຳລອງສີ", page: ["Lab › Basics · CLAHE on Y (YCrCb)", "ຫ້ອງທົດລອງ › ພື້ນຖານ · CLAHE ໃນຊ່ອງ Y"], star: true, slide: 6 },
    12: { en: "Corner interest points", lo: "ຈຸດມຸມທີ່ໜ້າສົນໃຈ", page: ["Lab › Features & Matching", "ຫ້ອງທົດລອງ › ຈຸດເດັ່ນ ແລະ ການຈັບຄູ່"], star: false, slide: 8 },
    13: { en: "Invariant feature detection", lo: "ການກວດຫາຈຸດເດັ່ນທີ່ບໍ່ປ່ຽນແປງ", page: ["Lab › Features (rotate / scale)", "ຫ້ອງທົດລອງ › ຈຸດເດັ່ນ (ໝຸນ / ຂະໜາດ)"], star: false, slide: 8 },
    14: { en: "Feature matching", lo: "ການຈັບຄູ່ຈຸດເດັ່ນ", page: ["Lab › Features (BFMatcher)", "ຫ້ອງທົດລອງ › ຈຸດເດັ່ນ (BFMatcher)"], star: false, slide: 8 },
    15: { en: "Video processing", lo: "ການປະມວນຜົນວິດີໂອ", page: ["Person Search · Lab › Video", "ຄົ້ນຫາບຸກຄົນ · ຫ້ອງທົດລອງ › ວິດີໂອ"], star: true, slide: 9 },
    16: { en: "Object detection & recognition", lo: "ການກວດຫາ ແລະ ຈຳແນກວັດຖຸ", page: ["Reference Face · Person Search", "ຂໍ້ມູນໃບໜ້າທັງໝົດ · ຄົ້ນຫາບຸກຄົນ"], star: true, slide: 9 }
  };
  var WORD = { en: "Topic", lo: "ບົດທີ" };

  var root = document.documentElement;
  var slides = Array.prototype.slice.call(document.querySelectorAll(".slide"));
  var stage = document.querySelector(".stage");
  var current = 0;

  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function both(en, lo) { return '<span class="en">' + en + '</span><span class="lo">' + lo + "</span>"; }
  function list(attr) { return (attr || "").split(",").map(function (s) { return parseInt(s, 10); }).filter(function (n) { return n > 0; }); }

  // ---------------------------------------------------------------- topic badges (top-right of every slide)
  Array.prototype.forEach.call(document.querySelectorAll(".badges"), function (box) {
    var nums = list(box.getAttribute("data-topics"));
    var stars = list(box.getAttribute("data-star"));
    if (box.hasAttribute("data-range")) {
      box.appendChild(el("span", "badge star", both("Topics 1–16 · all lessons", "ບົດທີ 1–16 · ທຸກບົດຮຽນ")));
      return;
    }
    nums.forEach(function (n) {
      var s = stars.indexOf(n) >= 0;
      box.appendChild(el("span", "badge" + (s ? " star" : ""),
        (s ? "★ " : "") + both(WORD.en + " " + n + " · " + TOPICS[n].en, WORD.lo + " " + n + " · " + TOPICS[n].lo)));
    });
    var extra = list(box.getAttribute("data-extra"));
    if (extra.length) {  // supporting lessons, shown compactly
      box.appendChild(el("span", "badge star", "★ + " + both("Topics " + extra.join(", "), "ບົດທີ " + extra.join(", "))));
    }
  });

  // all 16 badges (slide 12)
  Array.prototype.forEach.call(document.querySelectorAll(".allbadges"), function (box) {
    for (var n = 1; n <= 16; n++) {
      var t = TOPICS[n];
      box.appendChild(el("span", "badge" + (t.star ? " star" : ""),
        (t.star ? "★ " : "") + both(n + " · " + t.en, n + " · " + t.lo)));
    }
  });

  // ---------------------------------------------------------------- coverage map (slide 5)
  Array.prototype.forEach.call(document.querySelectorAll(".map"), function (map) {
    for (var n = 1; n <= 16; n++) {
      var t = TOPICS[n];
      var a = el("a", t.star ? "star" : "");
      a.href = "#" + t.slide;
      a.setAttribute("data-goto", t.slide);
      a.innerHTML = '<span class="tag">' + n + "</span>" +
        "<b>" + both(t.en, t.lo) + (t.star ? " ★" : "") + "</b>" +
        "<small>" + both(t.page[0], t.page[1]) + "</small>" +
        "<em>" + both("→ slide " + t.slide, "→ ສະໄລ້ " + t.slide) + "</em>";
      map.appendChild(a);
    }
  });

  // ---------------------------------------------------------------- slide numbers
  slides.forEach(function (s, k) {
    var num = s.querySelector(".num");
    if (num) num.textContent = (k + 1) + " / " + slides.length;
  });

  // ---------------------------------------------------------------- language (default Lao, like the app)
  function storedLang() {
    try { return window.localStorage.getItem("fs-slides-lang"); } catch (e) { return null; }
  }
  function setLang(lang) {
    root.setAttribute("data-lang", lang);
    root.setAttribute("lang", lang);
    try { window.localStorage.setItem("fs-slides-lang", lang); } catch (e) { /* private mode */ }
  }
  var params = new URLSearchParams(window.location.search);
  setLang(params.get("lang") || storedLang() || "lo");
  function toggleLang() { setLang(root.getAttribute("data-lang") === "lo" ? "en" : "lo"); }

  // ---------------------------------------------------------------- navigation
  function show(n) {
    current = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach(function (s, k) { s.classList.toggle("active", k === current); });
    var hash = "#" + (current + 1);
    if (window.location.hash !== hash) {
      try { window.history.replaceState(null, "", hash); } catch (e) { window.location.hash = hash; }
    }
  }
  function fromHash() {
    var n = parseInt((window.location.hash || "#1").slice(1), 10);
    show(isNaN(n) ? 0 : n - 1);
  }
  function fullscreen() {
    if (!document.fullscreenElement) { (document.documentElement.requestFullscreen || function () {}).call(document.documentElement); }
    else if (document.exitFullscreen) { document.exitFullscreen(); }
  }

  document.addEventListener("keydown", function (e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    var k = e.key;
    if (k === "ArrowRight" || k === "ArrowDown" || k === "PageDown" || k === " " || k === "Enter") { e.preventDefault(); show(current + 1); }
    else if (k === "ArrowLeft" || k === "ArrowUp" || k === "PageUp" || k === "Backspace") { e.preventDefault(); show(current - 1); }
    else if (k === "Home") { show(0); }
    else if (k === "End") { show(slides.length - 1); }
    else if (k === "f" || k === "F") { fullscreen(); }
    else if (k === "l" || k === "L") { toggleLang(); }
  });
  document.addEventListener("click", function (e) {
    var a = e.target.closest ? e.target.closest("[data-goto]") : null;
    if (a) { e.preventDefault(); show(parseInt(a.getAttribute("data-goto"), 10) - 1); }
  });
  window.addEventListener("hashchange", fromHash);

  var ctl = document.querySelector(".controls");
  var hideTimer = null;
  document.addEventListener("mousemove", function () {  // show the buttons while the mouse moves
    if (!ctl) return;
    ctl.classList.add("show");
    clearTimeout(hideTimer);
    hideTimer = setTimeout(function () { ctl.classList.remove("show"); }, 2500);
  });
  if (ctl) {
    ctl.querySelector("[data-act=prev]").addEventListener("click", function () { show(current - 1); });
    ctl.querySelector("[data-act=next]").addEventListener("click", function () { show(current + 1); });
    ctl.querySelector("[data-act=lang]").addEventListener("click", toggleLang);
    ctl.querySelector("[data-act=full]").addEventListener("click", fullscreen);
  }

  // ---------------------------------------------------------------- scale the 1600×900 stage to the window
  function fit() {
    var s = Math.min(window.innerWidth / 1600, window.innerHeight / 900);
    stage.style.transform = "translate(-50%, -50%) scale(" + s + ")";
  }
  window.addEventListener("resize", fit);
  fit();
  fromHash();
})();
