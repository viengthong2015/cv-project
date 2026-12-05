/* Map component for Streamlit (plain JS, no build step).
   mode "pick": click to choose one location -> {lat, lng, ts} is sent back to Python.
   mode "show": coloured markers (optionally numbered, with popups and an always-visible text tag under the
                marker, e.g. the Unit ID), an optional path; clicking a marker that has an id sends {id, ts} back.
   provider "google" (needs an API key) or "osm" (OpenStreetMap via the bundled Leaflet). */
(function () {
  "use strict";

  function send(type, data) {
    var msg = { isStreamlitMessage: true, type: type };
    for (var k in (data || {})) { msg[k] = data[k]; }
    window.parent.postMessage(msg, "*");
  }
  function setHeight(h) { send("streamlit:setFrameHeight", { height: h }); }
  function sendValue(v) { v.ts = Date.now(); send("streamlit:setComponentValue", { value: v, dataType: "json" }); }
  function sendPick(lat, lng) { sendValue({ lat: Math.round(lat * 1e6) / 1e6, lng: Math.round(lng * 1e6) / 1e6 }); }

  var S = { built: false, engine: null, map: null, pin: null, items: [], path: null, args: null,
            fitted: "", markerSig: "", selected: null };
  var PIN_COLOR = "#3B4FA8";

  function markerSig(list) {          // everything except the selection
    return JSON.stringify((list || []).map(function (m) {
      return [m.lat, m.lng, m.color, m.num, m.tip, m.popup, m.label, m.id, m.radius, m.tag];
    }));
  }
  function esc(text) {
    return String(text).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function tagHtml(m) {                // one line per "\n" in the tag (e.g. Unit ID, then date-time)
    return '<div class="tag" style="border-color:' + m.color + '">' + esc(m.tag).split("\n").join("<br>") + "</div>";
  }
  function pinHtml(m, sel) {
    return '<div class="pin' + (sel ? " sel" : "") + '" style="background:' + m.color + '">' + m.num + "</div>";
  }

  // ---------------------------------------------------------------- Leaflet / OpenStreetMap
  var osm = {
    build: function (a) {
      S.engine = "osm";
      S.map = L.map("map", { zoomControl: true }).setView(a.center, a.zoom);
      L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19, attribution: "&copy; OpenStreetMap contributors"
      }).addTo(S.map);
      if (a.mode === "pick") {
        S.map.on("click", function (e) { osm.setPin(e.latlng.lat, e.latlng.lng); sendPick(e.latlng.lat, e.latlng.lng); });
      }
      new ResizeObserver(function () { S.map.invalidateSize(); }).observe(document.getElementById("map"));
    },
    setPin: function (lat, lng) {
      if (!S.pin) {
        S.pin = L.circleMarker([lat, lng], { radius: 10, color: "#fff", weight: 3, fillColor: PIN_COLOR, fillOpacity: 1 }).addTo(S.map);
      } else { S.pin.setLatLng([lat, lng]); }
    },
    clearPin: function () { if (S.pin) { S.map.removeLayer(S.pin); S.pin = null; } },
    setMarkers: function (list) {
      S.items.forEach(function (it) { S.map.removeLayer(it.layer); if (it.tag) { S.map.removeLayer(it.tag); } });
      S.items = list.map(function (m) {
        var layer;
        if (m.num != null) {
          layer = L.marker([m.lat, m.lng], { icon: L.divIcon({ className: "", html: pinHtml(m, false),
                                                                iconSize: [28, 28], iconAnchor: [14, 14] }),
                                             zIndexOffset: 1000 });
        } else {
          layer = L.circleMarker([m.lat, m.lng], { radius: m.radius || 10, color: "#fff", weight: 2,
                                                   fillColor: m.color, fillOpacity: 1 });
        }
        if (m.tip || m.label) { layer.bindTooltip(m.tip || m.label, { direction: "top" }); }
        if (m.popup || m.label) { layer.bindPopup(m.popup || m.label, { maxWidth: 320, minWidth: 220, autoPanPadding: [24, 24] }); }
        if (m.id != null) { layer.on("click", function () { sendValue({ id: m.id }); }); }
        layer.addTo(S.map);
        var tag = null;
        if (m.tag) {                       // text under the marker (not clickable, so the marker stays clickable)
          tag = L.marker([m.lat, m.lng], { icon: L.divIcon({ className: "tag-anchor", html: tagHtml(m), iconSize: [0, 0] }),
                                           interactive: false, keyboard: false, zIndexOffset: 500 }).addTo(S.map);
        }
        return { m: m, layer: layer, tag: tag };
      });
    },
    select: function (id, open) {
      S.items.forEach(function (it) {
        if (it.m.num != null) {
          var sel = it.m.id === id;
          it.layer.setIcon(L.divIcon({ className: "", html: pinHtml(it.m, sel), iconSize: sel ? [36, 36] : [28, 28],
                                       iconAnchor: sel ? [18, 18] : [14, 14] }));
          it.layer.setZIndexOffset(sel ? 2000 : 1000);
          if (sel && open) { it.layer.openPopup(); }      // Leaflet pans so the whole popup is visible
        }
      });
    },
    setPath: function (pts) {
      if (S.path) { S.map.removeLayer(S.path); S.path = null; }
      if (pts && pts.length > 1) {
        S.path = L.polyline(pts, { color: "#23305E", weight: 3, opacity: 0.75, dashArray: "7 7" }).addTo(S.map);
      }
    },
    fit: function (pts) {
      if (pts.length === 1) { S.map.setView(pts[0], 15); }
      else if (pts.length > 1) { S.map.fitBounds(L.latLngBounds(pts), { padding: [40, 40], maxZoom: 16 }); }
    },
    panTo: function (lat, lng) { S.map.panTo([lat, lng]); }
  };

  // ---------------------------------------------------------------- Google Maps
  var google_ = {
    build: function (a, onFail) {
      S.engine = "google";
      window.gm_authFailure = onFail;                     // invalid / restricted key
      window.__fsGoogleReady = function () {
        var g = window.google.maps;
        S.map = new g.Map(document.getElementById("map"), { center: { lat: a.center[0], lng: a.center[1] }, zoom: a.zoom,
                                                            streetViewControl: false, mapTypeControl: true });
        S.info = new g.InfoWindow();
        if (a.mode === "pick") {
          S.map.addListener("click", function (e) { google_.setPin(e.latLng.lat(), e.latLng.lng()); sendPick(e.latLng.lat(), e.latLng.lng()); });
        }
        S.built = true;
        render(S.args);
      };
      var s = document.createElement("script");
      s.src = "https://maps.googleapis.com/maps/api/js?key=" + encodeURIComponent(a.api_key) + "&callback=__fsGoogleReady&loading=async";
      s.async = true;
      s.onerror = onFail;                                 // offline or blocked
      document.head.appendChild(s);
    },
    icon: function (color, scale) {
      return { path: window.google.maps.SymbolPath.CIRCLE, scale: scale, fillColor: color, fillOpacity: 1,
               strokeColor: "#ffffff", strokeWeight: 2 };
    },
    setPin: function (lat, lng) {
      if (!S.pin) { S.pin = new window.google.maps.Marker({ position: { lat: lat, lng: lng }, map: S.map, icon: google_.icon(PIN_COLOR, 10) }); }
      else { S.pin.setPosition({ lat: lat, lng: lng }); }
    },
    clearPin: function () { if (S.pin) { S.pin.setMap(null); S.pin = null; } },
    tagOverlay: function (m) {             // an HTML text tag under a marker (google.maps.OverlayView)
      var g = window.google.maps, ov = new g.OverlayView(), div = null;
      ov.onAdd = function () {
        div = document.createElement("div");
        div.className = "tag-anchor";
        div.style.position = "absolute";
        div.innerHTML = tagHtml(m);
        this.getPanes().markerLayer.appendChild(div);
      };
      ov.draw = function () {
        var pt = this.getProjection().fromLatLngToDivPixel(new g.LatLng(m.lat, m.lng));
        if (pt && div) { div.style.left = pt.x + "px"; div.style.top = pt.y + "px"; }
      };
      ov.onRemove = function () { if (div && div.parentNode) { div.parentNode.removeChild(div); } div = null; };
      ov.setMap(S.map);
      return ov;
    },
    setMarkers: function (list) {
      S.items.forEach(function (it) { it.layer.setMap(null); if (it.tag) { it.tag.setMap(null); } });
      S.items = list.map(function (m) {
        var opts = { position: { lat: m.lat, lng: m.lng }, map: S.map, title: (m.tip || m.label || "").replace(/<[^>]*>/g, ""),
                     icon: google_.icon(m.color, m.num != null ? 13 : (m.radius || 9)) };
        if (m.num != null) { opts.label = { text: String(m.num), color: "#ffffff", fontSize: "12px", fontWeight: "700" }; opts.zIndex = 1000; }
        var mk = new window.google.maps.Marker(opts);
        var content = m.popup || m.label;
        mk.addListener("click", function () {
          if (content) { S.info.setContent(content); S.info.open(S.map, mk); }
          if (m.id != null) { sendValue({ id: m.id }); }
        });
        return { m: m, layer: mk, tag: m.tag ? google_.tagOverlay(m) : null };
      });
    },
    select: function (id, open) {
      S.items.forEach(function (it) {
        if (it.m.num == null) { return; }
        var sel = it.m.id === id;
        it.layer.setIcon(google_.icon(it.m.color, sel ? 17 : 13));
        it.layer.setZIndex(sel ? 2000 : 1000);
        if (sel && open && (it.m.popup || it.m.label)) {
          S.info.setContent(it.m.popup || it.m.label); S.info.open(S.map, it.layer);
        }
      });
    },
    setPath: function (pts) {
      if (S.path) { S.path.setMap(null); S.path = null; }
      if (pts && pts.length > 1) {
        S.path = new window.google.maps.Polyline({
          path: pts.map(function (p) { return { lat: p[0], lng: p[1] }; }), map: S.map, strokeOpacity: 0,
          icons: [{ icon: { path: "M 0,-1 0,1", strokeOpacity: 0.8, strokeColor: "#23305E", scale: 3 }, offset: "0", repeat: "14px" }]
        });
      }
    },
    fit: function (pts) {
      if (pts.length === 1) { S.map.setCenter({ lat: pts[0][0], lng: pts[0][1] }); S.map.setZoom(15); }
      else if (pts.length > 1) {
        var b = new window.google.maps.LatLngBounds();
        pts.forEach(function (p) { b.extend({ lat: p[0], lng: p[1] }); });
        S.map.fitBounds(b, 50);
      }
    },
    panTo: function (lat, lng) { S.map.panTo({ lat: lat, lng: lng }); }
  };

  function api() { return S.engine === "google" ? google_ : osm; }

  function fallbackToOsm() {   // Google failed: rebuild the map with OpenStreetMap
    var el = document.getElementById("map");
    el.innerHTML = ""; el.className = "";
    S.pin = null; S.items = []; S.path = null; S.fitted = ""; S.markerSig = ""; S.selected = null;
    osm.build(S.args);
    S.built = true;
    render(S.args);
  }

  // ---------------------------------------------------------------- render (called on every Streamlit rerun)
  function render(a) {
    S.args = a;
    setHeight(a.height);
    document.getElementById("hint").textContent = a.hint || "";
    if (!S.built) {
      if (S.engine) { return; }            // Google script is still loading
      if (a.provider === "google" && a.api_key) { google_.build(a, fallbackToOsm); return; }
      osm.build(a);
      S.built = true;
    }
    var m = api();
    if (a.mode === "pick") {
      if (a.value) {
        m.setPin(a.value[0], a.value[1]);
        var key = a.value.join(",");
        if (S.fitted !== key) { m.panTo(a.value[0], a.value[1]); S.fitted = key; }
      } else { m.clearPin(); }
      return;
    }
    var list = a.markers || [];
    var sig = markerSig(list);
    if (sig !== S.markerSig) {             // markers changed: draw them again (keeps popups otherwise)
      m.setMarkers(list);
      S.markerSig = sig;
      S.selected = null;
    }
    m.setPath(a.path || []);
    var pts = list.map(function (p) { return [p.lat, p.lng]; });
    var fitSig = JSON.stringify(pts);
    if (S.fitted !== fitSig) { m.fit(pts); S.fitted = fitSig; }
    var selId = null;
    list.forEach(function (p) { if (p.selected) { selId = p.id; } });
    if (selId !== S.selected) { m.select(selId, selId != null && S.selected != null); S.selected = selId; }
  }

  window.addEventListener("message", function (ev) {
    var d = ev.data;
    if (d && d.type === "streamlit:render") { render(d.args); }
  });
  send("streamlit:componentReady", { apiVersion: 1 });
})();
