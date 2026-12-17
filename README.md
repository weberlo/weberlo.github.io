# Personal Website

Powered by [Jekyll](https://jekyllrb.com/) and the [Jekyll Now](https://www.jekyllnow.com/) template.

Run `jekyll serve` to test.

## Writing blog posts

Create a Markdown file in `_drafts/` with `layout: post`, a title, an excerpt,
and a unique permalink in its front matter.

Run `jekyll serve --drafts` to preview drafts at <http://localhost:4000/blog/>.
Drafts are excluded from normal builds.

To mark an open editorial question in a draft, add:

```liquid
{% include post-todo.html text="Verify the reported latency." %}
```

When ready to publish, create `_posts/` if needed, move a draft there, and name it
`YYYY-MM-DD-post-slug.md`, using its publication date. Keep `layout: post` and a
permalink such as `/blog/post-slug/` in its front matter. Posts appear on the
blog index automatically.

## Header avatar

The header avatar waits for five seconds of continuous mouse hover, then plays
the tuned DiffMorpher sequence from SpongeBob to the portrait over eight seconds.
Leaving the image reverses from the current frame; leaving during the delay
cancels it. A new hover starts a new five-second delay. The original image remains
the fallback, touch input keeps it static, and reduced-motion mode switches
endpoints without animation after the same delay.

The delay and animation duration are in `_layouts/default.html`, as
`data-morph-delay` and `data-morph-duration` (milliseconds). The WebP sprite loads
on the first hover and contains 193 frames at twice the displayed resolution.
To rebuild it from the tuned PNG frames, run
`python _scripts/build-avatar-morph.py /path/to/diffmorpher_timing_smooth_retimed`
with Pillow installed. `_scripts/avatar-morph.json` records its provenance.

Run `node --test _tests/avatar-morph.test.cjs` for the hover-delay, reversal,
loading, and reduced-motion checks.
