(() => {
  "use strict";

  document.querySelectorAll("[data-avatar-morph]").forEach((avatar) => {
    const canvas = avatar.querySelector("canvas");
    const context = canvas && canvas.getContext("2d");
    if (!context) return;

    const frames = Number(avatar.dataset.morphFrames);
    const columns = Number(avatar.dataset.morphColumns);
    const size = Number(avatar.dataset.morphSize);
    const delay = Number(avatar.dataset.morphDelay);
    const duration = Number(avatar.dataset.morphDuration);
    if (![frames, columns, size, duration].every((value) => value > 0) || delay < 0) return;
    canvas.width = canvas.height = size;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    let sprite = null;
    let loading = null;
    let hovered = false;
    let delayElapsed = false;
    let hoverTimer = null;
    let animation = null;
    let position = 0;
    let target = 0;
    let lastTime = null;
    let lastFrame = -1;

    function loadSprite() {
      if (loading) return loading;
      loading = new Promise((resolve) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => resolve(null);
        image.src = avatar.dataset.avatarMorph;
      }).then(async (image) => {
        if (image && image.decode) {
          try {
            await image.decode();
          } catch {
            image = null;
          }
        }
        if (!image || image.naturalWidth !== columns * size ||
            image.naturalHeight !== Math.ceil(frames / columns) * size) {
          loading = null;
          return false;
        }
        sprite = image;
        return true;
      });
      return loading;
    }

    function draw() {
      // The ordinary image remains the fallback and the exact resting endpoint.
      canvas.hidden = position === 0;
      if (!sprite || canvas.hidden) return;
      const frame = Math.round(position * (frames - 1));
      if (frame === lastFrame) return;
      context.drawImage(sprite, (frame % columns) * size,
        Math.floor(frame / columns) * size, size, size, 0, 0, size, size);
      lastFrame = frame;
    }

    function advance(now) {
      if (reducedMotion.matches) {
        position = target;
      } else if (lastTime !== null) {
        const step = Math.max(0, now - lastTime) / duration;
        position = target === 1 ? Math.min(1, position + step) : Math.max(0, position - step);
      }
      lastTime = now;
    }

    function tick(now) {
      animation = null;
      advance(now);
      draw();
      if (position !== target) animation = requestAnimationFrame(tick);
    }

    function moveTo(nextTarget) {
      const now = performance.now();
      // Account for the partial frame before changing direction, avoiding jumps.
      advance(now);
      target = nextTarget;
      lastTime = now;
      if (reducedMotion.matches) position = target;
      draw();
      if (position !== target && animation === null) {
        animation = requestAnimationFrame(tick);
      } else if (position === target && animation !== null) {
        cancelAnimationFrame(animation);
        animation = null;
      }
    }

    function startHover(event) {
      if (event.pointerType === "touch" || hovered) return;
      hovered = true;
      delayElapsed = false;
      loadSprite(); // Decode during the five-second wait, rather than at page load.
      hoverTimer = setTimeout(() => {
        hoverTimer = null;
        delayElapsed = true;
        loadSprite().then((ready) => {
          if (ready && hovered && delayElapsed) moveTo(1);
        });
      }, delay);
    }

    function stopHover() {
      hovered = false;
      delayElapsed = false;
      clearTimeout(hoverTimer);
      hoverTimer = null;
      moveTo(0);
    }

    avatar.addEventListener("pointerenter", startHover);
    avatar.addEventListener("pointermove", startHover);
    avatar.addEventListener("pointerleave", stopHover);
    window.addEventListener("blur", stopHover);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) stopHover();
    });
  });
})();
