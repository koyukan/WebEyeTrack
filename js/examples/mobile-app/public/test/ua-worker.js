// Test-only wrapper around the real worker. It changes the user agent the
// worker sees, so an iOS browser can be imitated from a desktop browser.
// Used by ?ua=crios or ?ua=safari in the app.
(function () {
  var agents = {
    crios: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/143.0.7499.92 Mobile/15E148 Safari/604.1',
    fxios: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) FxiOS/146.0 Mobile/15E148 Safari/605.1.15',
    safari: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.5 Mobile/15E148 Safari/604.1'
  };
  var key = new URL(self.location.href).searchParams.get('ua');
  var ua = agents[key];
  if (ua) {
    Object.defineProperty(Object.getPrototypeOf(self.navigator), 'userAgent', { get: function () { return ua; } });
  }
  importScripts(new URL('/webeyetrack.worker.js', self.location.href).href);
})();
