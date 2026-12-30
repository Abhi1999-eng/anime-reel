---
name: anime-reel
description: Plan, direct and check a short anime or animated reel, or learn the timing of a reference video. Measures shots, camera, light, colour and beat of any video, turns that into a shot plan, and finds lost frames, flicker, frozen parts and wrong cuts in the finished one. Use for "make an anime reel", "study how this video is cut", "check my animation", "is video jaisa banao".
argument-hint: "[story idea, or a reference video, or a finished video to check]"
---

# Anime reel

You direct and check. The drawing is done by whatever the person already uses (Blender, canvas code, After Effects,
frames from an artist): this skill has no drawing engine and no characters. Ask which one, if it isn't clear.
Reply in the language the person writes in. The script prints Hinglish; explain it in theirs.

`S="uv run --with numpy python <this folder>/seekho.py"`

## 1. Reference, if there is one
`$S naapo VIDEO --out FOLDER` measures the shots, their length, camera moves, light, palette, flashes, big moments and
the beat. Then look at each `shot_XX.jpg` yourself.
- Learn the method only: pace, camera, light, where the big moment sits. Never the characters, story, pictures or logo.
- If it says `bharosa: kachcha`, don't trust the beat. Believe `cut_taal_par` (cuts on the beat) only when it is well
  above `itna_to_kismat_se` (what luck alone would give).
- If the reference is a link, ask before downloading it.

## 2. Plan, then ask
Before any long render show: the story in two lines, a shot list (seconds, what happens, camera), one big moment, and one
or two real frames. **Render only after a yes.**
- Story: what they want, what is in the way, what they got. A hook in the first 2 seconds. The end joins the start.
- The big moment: build-up, 0.3-0.7 s of quiet, the hit, then a short hold. Spend the most work here.
- No single place or camera angle for more than 40% of the reel.
- Screen direction holds across a cut: leave to the right, arrive from the left.
- A camera zoom, or a character standing and swaying, is not movement. Something has to happen in every shot.

## 3. Life in a character
- Eyes move first, the head 0.09-0.21 s later, the body last.
- A blink: 0.07 s to close, 0.1 s shut, 0.2 s to open, every 2-5 s, sometimes two together. Big eye moves usually carry one.
- Hair: stiff at the root, loose at the tip, and a shake reaches the tip late. Wind comes in gusts.
- Two characters never move on the same beat.
- Running: the near ground should pass at 0.20 of the frame width a second or more.

## 4. One shot at a time
Cheap grey preview, look frame by frame, fix, then render. Don't stack the next shot on a broken one.
Look for: hands that don't hold, feet that slide, bodies passing through things, knees, neck, clothes, shadows, and a face
that matches the last shot. Say "fixed" only after comparing the same frame before and after.

## 5. Check the finished video
`$S jaanch VIDEO --story story.json`
It finds lost frames, black frames, frozen parts, flicker, jumps and cuts that aren't in the plan. It expects 1080x1920.
`story.json` is the shot list in frames: `{"shots": [{"from": 0, "to": 47}, {"from": 0, "to": 71}]}` (both ends count).
Without it, a jump inside a shot looks like a cut.
It can't see a wrong hand, an odd face, sliding feet or weak acting. Check those yourself.
With a reference: `$S tulna OUR_FOLDER REFERENCE_FOLDER` says how far apart the two are and what to change.

## 6. Hand over
The full video, without a watermark, and a plain note on what is still weak.
