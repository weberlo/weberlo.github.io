const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const script = readFileSync(join(__dirname, "../assets/avatar-morph.js"), "utf8");

function browser({ reduced = false } = {}) {
  let now = 0;
  let nextId = 1;
  const timers = new Map();
  const animations = new Map();
  const images = [];
  const events = {};
  const canvas = {
    hidden: true,
    frame: null,
    getContext: () => ({ drawImage: (_image, x, y) => {
      canvas.frame = y / 140 * 14 + x / 140;
    } }),
  };
  const avatar = {
    dataset: { avatarMorph: "/images/avatar-morph.webp", morphFrames: "193",
      morphColumns: "14", morphSize: "140", morphDelay: "5000", morphDuration: "8000" },
    querySelector: () => canvas,
    addEventListener: (name, callback) => { events[name] = callback; },
  };
  const document = { hidden: false, querySelectorAll: () => [avatar],
    addEventListener: (name, callback) => { events[name] = callback; } };
  vm.runInNewContext(script, {
    document,
    window: { matchMedia: () => ({ matches: reduced }),
      addEventListener: (name, callback) => { events[name] = callback; } },
    Image: class {
      constructor() { images.push(this); this.naturalWidth = this.naturalHeight = 1960; }
      decode() { return Promise.resolve(); }
    },
    performance: { now: () => now },
    setTimeout: (callback, delay) => {
      const id = nextId++; timers.set(id, { callback, at: now + delay }); return id;
    },
    clearTimeout: (id) => timers.delete(id),
    requestAnimationFrame: (callback) => {
      const id = nextId++; animations.set(id, callback); return id;
    },
    cancelAnimationFrame: (id) => animations.delete(id),
  });
  async function flush() { for (let i = 0; i < 6; i++) await Promise.resolve(); }
  return {
    canvas, images, document,
    event: (name, data = { pointerType: "mouse" }) => events[name](data),
    async load(success = true) { images.at(-1)[success ? "onload" : "onerror"](); await flush(); },
    async advance(ms) {
      now += ms;
      for (const [id, timer] of timers) {
        if (timer.at <= now) { timers.delete(id); timer.callback(); }
      }
      await flush();
      const pending = [...animations]; animations.clear();
      for (const [, callback] of pending) callback(now);
      await flush();
    },
    pending: () => ({ timers: timers.size, animations: animations.size }),
  };
}

test("loads lazily and waits five full seconds before morphing", async () => {
  const b = browser();
  assert.equal(b.images.length, 0);
  b.event("pointerenter"); await b.load();
  await b.advance(4999);
  assert.equal(b.canvas.hidden, true);
  await b.advance(1);
  assert.equal(b.canvas.hidden, true);
  await b.advance(4000);
  assert.equal(b.canvas.hidden, false);
  assert.equal(b.canvas.frame, 96);
  await b.advance(4000);
  assert.equal(b.canvas.frame, 192);
  assert.equal(b.pending().animations, 0);
});

test("leaving before five seconds cancels the morph", async () => {
  const b = browser();
  b.event("pointerenter"); await b.load();
  await b.advance(4999); b.event("pointerleave");
  await b.advance(10000);
  assert.equal(b.canvas.hidden, true);
  assert.equal(b.pending().timers, 0);
  assert.equal(b.pending().animations, 0);
});

test("mouseleave reverses from the currently visible intermediate frame", async () => {
  const b = browser();
  b.event("pointerenter"); await b.load();
  await b.advance(5000); await b.advance(4000);
  const midpoint = b.canvas.frame;
  b.event("pointerleave");
  assert.equal(b.canvas.frame, midpoint);
  await b.advance(1000);
  assert.ok(b.canvas.frame < midpoint);
  assert.equal(b.canvas.hidden, false);
  await b.advance(3000);
  assert.equal(b.canvas.hidden, true);
});

test("a new hover has its own five-second delay while the return continues", async () => {
  const b = browser();
  b.event("pointerenter"); await b.load();
  await b.advance(5000); await b.advance(8000);
  b.event("pointerleave"); await b.advance(1000);
  b.event("pointerenter"); await b.advance(4000);
  assert.ok(b.canvas.frame < 100);
  await b.advance(1000); const turn = b.canvas.frame;
  await b.advance(1000);
  assert.ok(b.canvas.frame > turn);
  assert.equal(b.images.length, 1);
});

test("late loading cannot activate a hover that already ended", async () => {
  const b = browser();
  b.event("pointerenter"); await b.advance(5000);
  b.event("pointerleave"); await b.load(); await b.advance(8000);
  assert.equal(b.canvas.hidden, true);
  assert.equal(b.pending().animations, 0);
});

test("reduced motion switches endpoints after the delay without animation", async () => {
  const b = browser({ reduced: true });
  b.event("pointerenter"); await b.load(); await b.advance(4999);
  assert.equal(b.canvas.hidden, true);
  await b.advance(1);
  assert.equal(b.canvas.frame, 192);
  assert.equal(b.pending().animations, 0);
  b.event("pointerleave");
  assert.equal(b.canvas.hidden, true);
});

test("touch and a failed asset load keep the static avatar usable", async () => {
  const b = browser();
  b.event("pointerenter", { pointerType: "touch" });
  assert.equal(b.images.length, 0);
  b.event("pointerenter"); await b.load(false);
  b.event("pointerleave"); await b.advance(6000);
  assert.equal(b.canvas.hidden, true);
});

test("leaving the tab cancels the waiting hover", async () => {
  const b = browser();
  b.event("pointerenter"); await b.load(); await b.advance(1000);
  b.document.hidden = true; b.event("visibilitychange"); await b.advance(10000);
  assert.equal(b.canvas.hidden, true);
});
