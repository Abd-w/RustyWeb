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

function show(stream) {
  const video = document.createElement("video");
  video.srcObject = stream;
  video.muted = true;
  document.body.append(video);
  return video;
}

/// The colour of a corner, where the square never comes.
function corner(video) {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const context = canvas.getContext("2d");
  context.drawImage(video, 0, 0);
  return [...context.getImageData(2, 2, 1, 1).data];
}

const isGreen = ([red, green, blue]) => green > red + 30 && green > blue + 30;
const isBlack = ([red, green, blue]) => red + green + blue < 30;

/// The loudest frequency of a stream.
async function hear(stream) {
  const context = new AudioContext();
  const analyser = new AnalyserNode(context, { fftSize: 4096, smoothingTimeConstant: 0 });
  context.createMediaStreamSource(stream).connect(analyser);
  await context.resume();
  await wait(700);
  const bins = new Float32Array(analyser.frequencyBinCount);
  analyser.getFloatFrequencyData(bins);
  const loudest = bins.indexOf(Math.max(...bins));
  const result = { hertz: loudest * context.sampleRate / analyser.fftSize, level: bins[loudest] };
  await context.close();
  return result;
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
