// Behaviour rules for the live camera. No camera or page code here, so it can be tested on its own.
(function (root) {
  const clamp = (v, lo = 0, hi = 100) => Math.max(lo, Math.min(hi, v));
  const DEG = 180 / Math.PI;

  // ---------- Light blue ID card ----------
  const LIGHT_BLUE = { hue: 202, hueRange: 24, satMin: 0.18, satMax: 0.8, valMin: 0.5 };

  function toHsv(r, g, b) {
    r /= 255; g /= 255; b /= 255;
    const max = Math.max(r, g, b), d = max - Math.min(r, g, b);
    let h = 0;
    if (d) h = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
    return [(h * 60 + 360) % 360, max ? d / max : 0, max];
  }

  // Build a colour range around a card that the user clicked.
  function colourFrom(r, g, b) {
    const [h, s, v] = toHsv(r, g, b);
    return { hue: h, hueRange: 18, satMin: Math.max(0.12, s - 0.25), satMax: Math.min(1, s + 0.25), valMin: Math.max(0.2, v - 0.3) };
  }

  // Look for one card-shaped patch of the right colour. faceWidth is in pixels of this image.
  function findCard(data, width, height, faceWidth, colour = LIGHT_BLUE) {
    const match = new Uint8Array(width * height);
    for (let i = 0; i < match.length; i++) {
      const [h, s, v] = toHsv(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]);
      const gap = Math.abs(((h - colour.hue + 540) % 360) - 180);
      if (gap <= colour.hueRange && s >= colour.satMin && s <= colour.satMax && v >= colour.valMin) match[i] = 1;
    }
    let best = null;
    const stack = [];
    for (let start = 0; start < match.length; start++) {
      if (match[start] !== 1) continue;
      let count = 0, x1 = width, x2 = 0, y1 = height, y2 = 0;
      stack.push(start); match[start] = 2;
      while (stack.length) {
        const i = stack.pop(), x = i % width, y = (i / width) | 0;
        count++; x1 = Math.min(x1, x); x2 = Math.max(x2, x); y1 = Math.min(y1, y); y2 = Math.max(y2, y);
        // A step of 2 joins parts of a card that are split by printed text.
        for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
          const n = ny * width + nx;
          if (match[n] === 1) { match[n] = 2; stack.push(n); }
        }
      }
      const w = (x2 - x1 + 1) / faceWidth, h = (y2 - y1 + 1) / faceWidth;
      const fill = count / ((x2 - x1 + 1) * (y2 - y1 + 1));
      const cutOff = x1 === 0 || x2 === width - 1; // shirts and walls run off the sides
      if (cutOff || w < 0.15 || w > 1.2 || h < 0.15 || h > 1.6 || fill < 0.45) continue;
      if (!best || count > best.count) best = { count, x: x1, y: y1, w: x2 - x1 + 1, h: y2 - y1 + 1 };
    }
    return best;
  }

  // ---------- Face measurements ----------
  // p is a list of MediaPipe points {x, y, z}, from 0 to 1.
  function measure(p, W, H) {
    const at = i => [p[i].x * W, p[i].y * H, p[i].z * W];
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const left = at(234), right = at(454), top = at(10), chin = at(152), nose = at(1);
    const tall = dist(top, chin) || 1, wide = Math.hypot(...left.map((v, i) => v - right[i])) || 1;
    const toLeft = Math.abs(nose[0] - left[0]), toRight = Math.abs(right[0] - nose[0]);
    let x1 = 1e9, y1 = 1e9, x2 = 0, y2 = 0;
    for (const q of p) { x1 = Math.min(x1, q.x * W); x2 = Math.max(x2, q.x * W); y1 = Math.min(y1, q.y * H); y2 = Math.max(y2, q.y * H); }
    const eye = (up, low, a, b) => dist(at(up), at(low)) / (dist(at(a), at(b)) || 1);
    return {
      box: [x1, y1, x2, y2],
      offset: Math.abs(toLeft - toRight) / (2 * (toLeft + toRight) || 1),       // 0 = facing the camera
      pitch: Math.atan2(chin[2] - top[2], Math.abs(chin[1] - top[1])) * DEG,    // larger = looking down
      mouth: dist(at(13), at(14)) / Math.hypot(tall, chin[2] - top[2]),
      eyes: (eye(159, 145, 33, 133) + eye(386, 374, 362, 263)) / 2,
      width: wide,
    };
  }

  const median = list => [...list].sort((a, b) => a - b)[list.length >> 1];

  // Points that grow the longer a behaviour lasts.
  const ramp = (seconds, from, to, most) => clamp((seconds - from) / (to - from), 0, 1) * most;

  class Student {
    constructor(number) {
      this.number = number;
      this.seconds = { away: 0, down: 0, talk: 0, yawn: 0, eyes: 0, move: 0 };
      this.pitches = []; this.mouths = []; this.speed = 0; this.centre = null;
      this.lastCard = -1e9; this.score = null; this.alerting = 0;
    }

    update(m, now, mode, objects = {}) {
      const dt = this.time === undefined ? 0 : clamp(now - this.time, 0, 0.5);
      this.time = now;
      const centre = [(m.box[0] + m.box[2]) / 2, (m.box[1] + m.box[3]) / 2];
      if (this.centre && dt > 0) {
        const speed = Math.hypot(centre[0] - this.centre[0], centre[1] - this.centre[1]) / m.width / dt;
        this.speed += (speed - this.speed) * Math.min(1, dt / 0.4);
      }
      this.centre = centre;

      // The first 2 seconds teach the app this student's normal head tilt.
      if (this.pitches.length < 200 && (this.started ??= now) > now - 2) this.pitches.push(m.pitch);
      const normalTilt = clamp(median(this.pitches), -20, 20);
      this.mouths.push([now, m.mouth]);
      while (now - this.mouths[0][0] > 1.5) this.mouths.shift();
      const values = this.mouths.map(v => v[1]), mean = values.reduce((a, b) => a + b, 0) / values.length;
      const wobble = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length);

      const down = m.pitch - normalTilt > 16;
      const yawning = m.mouth > 0.17;
      const is = {
        away: m.offset > 0.25, // about 25 degrees
        down, yawn: yawning,
        talk: !yawning && wobble > 0.012 && Math.max(...values) > 0.03,
        eyes: !down && m.eyes < 0.15, move: this.speed > 0.8,
      };
      for (const k in is) this.seconds[k] = is[k] ? Math.min(60, this.seconds[k] + dt) : Math.max(0, this.seconds[k] - 5 * dt);
      const s = this.seconds;

      const found = [];
      if (s.eyes > 1) found.push("Eyes closed");
      if (s.yawn > 1) found.push("Yawning");
      if (s.talk > 1) found.push("Talking");
      if (s.away > 0.7) found.push("Looking away");
      if (s.down > 0.7) found.push("Looking down");
      if (s.move > 0.7) found.push("Moving a lot");

      let score;
      if (mode === "exam") {
        // Risk score from the project report. Behaviour must last before it counts.
        if (objects.phone) found.unshift("Phone");
        if (objects.book) found.push("Book");
        score = clamp(ramp(s.talk, 1, 5, 30) + ramp(s.down, 5, 15, 25) + ramp(s.away, 1, 6, 20) +
          ramp(s.move, 1, 5, 20) + ramp(s.eyes, 2, 6, 25) + (objects.phone ? 40 : 0) + (objects.book ? 30 : 0));
      } else {
        // Focus score from the project report, minus penalties for behaviour that lasts.
        const interaction = clamp(m.mouth * 600), movement = clamp(this.speed * 50);
        score = 0.6 * (100 - m.offset * 100) + 0.25 * (100 - interaction) + 0.15 * (100 - movement);
        if (s.eyes > 1) score -= 40;
        if (s.talk > 1) score -= 20;
        if (s.yawn > 1) score -= 20;
        if (s.away > 0.7) score -= 25;
        score = clamp(score);
      }
      this.score = this.score === null ? score : this.score + (score - this.score) * Math.min(1, dt / 0.5);
      this.behaviour = found.length ? found.join(", ") : mode === "exam" ? "Normal" : "Focused";
      this.alerting = mode === "exam" && this.score >= 38 ? this.alerting + dt : 0;
      return this;
    }
  }

  // Give each face the number of the closest student from the last frames.
  function matchStudent(students, m, now, taken) {
    const x = (m.box[0] + m.box[2]) / 2, y = (m.box[1] + m.box[3]) / 2;
    let best = null, limit = 1.2 * (m.box[2] - m.box[0]);
    for (const s of students) {
      if (taken.has(s) || !s.place || now - s.seen > 3) continue;
      const d = Math.hypot(x - s.place[0], y - s.place[1]);
      if (d < limit) { best = s; limit = d; }
    }
    if (!best) { best = new Student(null); students.push(best); }
    best.place = [x, y]; best.seen = now; taken.add(best);
    return best;
  }

  root.Engine = { LIGHT_BLUE, colourFrom, findCard, measure, matchStudent, Student, toHsv };
})(typeof module === "undefined" ? self : module.exports);
