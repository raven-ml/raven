// The helper of an island's frame, which runs before the island's scripts.
// quill.data() is the cell's data, parsed: an array, in display order.
// quill.ready resolves on the frame's first animation frame, once its colour
// scheme is the page's: an island reads its colours from the tokens after it.
// A frame after it, the helper reports the frame's height to the page, which
// then shows the frame in the place of the still, unless the island raised
// an uncaught error, left a promise rejected or did what the frame's policy
// blocks, such as a script it does not allow, which raises no error. A failure
// the browser reports after the first height takes the frame back: it reports
// -1, and the page shows the still again.

"use strict";

{
  const data = document.getElementById("quill-data").textContent;
  const root = document.documentElement;
  let failed = false;
  let reported = false;
  const fail = () => {
    failed = true;
    if (reported) parent.postMessage(-1, "*");
  };

  // An exception the island's scripts raise reaches "error" with the value
  // thrown as its error (HTML 8.1.4.6, "report an exception"), a syntax error
  // as a SyntaxError; the scripts are inline, never muted. A resize observer
  // that resizes what it observes leaves notifications for the next frame,
  // which the browser reports with an ErrorEvent whose error it never sets
  // (Resize Observer 3.4.6, "deliver resize loop error notification"). That
  // is no failure. Its error is null, or undefined in an engine that keeps
  // the IDL's default. A script that throws null or undefined raises such an
  // error too: the message, which 3.4.6 fixes, tells the two apart.
  const loop = "ResizeObserver loop completed with undelivered notifications.";
  const raised = (event) => event.error != null || event.message !== loop;
  addEventListener("error", (event) => {
    if (raised(event)) fail();
  });
  addEventListener("unhandledrejection", fail);
  addEventListener("securitypolicyviolation", fail);
  const ready = new Promise((resolve) => requestAnimationFrame(() => resolve()));
  window.quill = Object.freeze({ data: () => JSON.parse(data), ready });

  const report = () => {
    if (failed) return;
    reported = true;
    parent.postMessage(Math.ceil(root.getBoundingClientRect().height), "*");
  };
  ready.then(() => requestAnimationFrame(() => new ResizeObserver(report).observe(root)));
}
