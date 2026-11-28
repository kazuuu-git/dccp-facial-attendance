/* Registers the service worker and manages the optional "Install app" card. */
(function () {
  "use strict";

  if ("serviceWorker" in navigator) {
    window.addEventListener("load", function () {
      navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(function () {
        /* Service worker registration requires HTTPS or localhost; fail quietly on plain LAN HTTP. */
      });
    });
  }

  var section = document.getElementById("pwa-install-section");
  var installBtn = document.getElementById("pwa-install-btn");
  var iosHint = document.getElementById("pwa-ios-hint");
  var installedNote = document.getElementById("pwa-installed-note");
  var deferredPrompt = null;

  function isStandalone() {
    return (
      (window.matchMedia && window.matchMedia("(display-mode: standalone)").matches) ||
      window.navigator.standalone === true
    );
  }

  function isIosSafari() {
    var ua = window.navigator.userAgent || "";
    var isIOS = /iPad|iPhone|iPod/.test(ua) ||
      (window.navigator.platform === "MacIntel" && window.navigator.maxTouchPoints > 1);
    var isWebkit = /WebKit/.test(ua) && !/CriOS|FxiOS|EdgiOS/.test(ua);
    return isIOS && isWebkit;
  }

  if (section) {
    if (isStandalone()) {
      section.hidden = false;
      if (installedNote) installedNote.hidden = false;
    } else if (isIosSafari()) {
      section.hidden = false;
      if (iosHint) iosHint.hidden = false;
    }
  }

  window.addEventListener("beforeinstallprompt", function (e) {
    e.preventDefault();
    deferredPrompt = e;
    if (section && !isStandalone()) {
      section.hidden = false;
      if (installBtn) installBtn.hidden = false;
    }
  });

  if (installBtn) {
    installBtn.addEventListener("click", function () {
      if (!deferredPrompt) return;
      installBtn.disabled = true;
      deferredPrompt.prompt();
      deferredPrompt.userChoice.finally(function () {
        deferredPrompt = null;
        installBtn.disabled = false;
        installBtn.hidden = true;
      });
    });
  }

  window.addEventListener("appinstalled", function () {
    deferredPrompt = null;
    if (installBtn) installBtn.hidden = true;
    if (iosHint) iosHint.hidden = true;
    if (section) section.hidden = false;
    if (installedNote) installedNote.hidden = false;
  });
})();
