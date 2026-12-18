// Offline regression of the residual echo reducer with two speech recordings.
// Arguments are mono 48 kHz float32 little-endian raw files.
const fs = require("node:fs"),
  vm = require("node:vm"),
  assert = require("node:assert/strict");
const source = fs
  .readFileSync("apps/avatar_web/chat.js", "utf8")
  .split("(() => {")[0];
const PlaybackEcho = vm.runInNewContext(source + "\nPlaybackEcho");
function read(path) {
  const b = fs.readFileSync(path);
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
const far = read(process.argv[2]),
  near = read(process.argv[3]);
for (const delay of [1691, 4464, 11663]) {
  for (const mode of ["echo", "double", "near"]) {
    const reducer = new PlaybackEcho(48000);
    let err = 0,
      refPower = 0,
      signal = 0,
      projection = 0;
    for (let i = 0; i + 960 <= Math.min(far.length, near.length); i += 960) {
      const block = new Float32Array(960);
      for (let j = 0; j < 960; j++) {
        const k = i + j - delay;
        const y = mode === "echo" ? 0 : near[i + j];
        const echo =
          mode === "near"
            ? 0
            : 0.55 * (far[k] ?? 0) + 0.08 * (far[k - 503] ?? 0);
        block[j] = y + echo;
        refPower += echo ** 2;
      }
      const out = reducer.clean(block, far.subarray(i, i + 960));
      for (let j = 0; j < 960; j++) {
        const y = mode === "echo" ? 0 : near[i + j];
        signal += y * y;
        projection += out[j] * y;
        err += (out[j] - y) ** 2;
      }
    }
    const suppression = 10 * Math.log10(refPower / err);
    const retained = projection / signal;
    console.log(
      mode,
      delay,
      "samples",
      mode === "near" ? "" : suppression.toFixed(2) + " dB",
      mode === "echo" ? "" : retained.toFixed(3) + " speech projection",
    );
    if (mode === "echo") assert(suppression > 10);
    else assert(retained > 0.9 && retained < 1.1);
  }
}
