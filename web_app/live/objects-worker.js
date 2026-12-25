// Finds phones and books with YOLOv8 away from the page, so the video stays smooth.
importScripts("lib/ort.wasm.min.js");
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("lib/", self.location.href).href;
const WANTED = { 67: ["phone", 0.35], 73: ["book", 0.5] };
const ready = ort.InferenceSession.create("lib/yolov8n.onnx", { executionProviders: ["wasm"] });
ready.then(() => postMessage({ ready: true }), e => postMessage({ error: String(e) }));

onmessage = async ({ data: { pixels, scale } }) => {
  try {
    const session = await ready, n = 640 * 640, input = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) input[c * n + i] = pixels[i * 4 + c] / 255;
    const result = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, 640, 640]) });
    const { data: out, dims } = result[session.outputNames[0]], count = dims[2], found = [];
    for (const id in WANTED) {
      const [label, least] = WANTED[id];
      for (let i = 0; i < count; i++) {
        const score = out[(4 + +id) * count + i];
        // Keep one box for each area, so two phones in different places are both found.
        if (score >= least && !found.some(f => f.label === label && Math.hypot(f.x - out[i] / scale, f.y - out[count + i] / scale) < f.w + f.h))
          found.push({ label, x: out[i] / scale, y: out[count + i] / scale, w: out[2 * count + i] / scale, h: out[3 * count + i] / scale });
      }
    }
    postMessage({ found });
  } catch (e) { postMessage({ error: String(e) }); }
};
