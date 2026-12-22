"use strict";

function check(name, passed, detail = "") {
  console.log(`${passed ? "PASS" : "FAIL"} ${name} ${detail}`);
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/// Resolves with the event, or fails when it does not come in time.
function event(target, type, ms = 8000) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`no ${type}`)), ms);
    target.addEventListener(type, (event) => {
      clearTimeout(timer);
      resolve(event);
    }, { once: true });
  });
}

async function run(tests) {
  const only = new URLSearchParams(location.search).get("only");
  for (const [name, test] of Object.entries(tests)) {
    if (only && only !== name) continue;
    try {
      await test(name);
    } catch (error) {
      check(name, false, error);
    }
  }
  console.log("DONE");
}
