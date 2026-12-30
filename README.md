# anime-reel

A Claude Code skill for people making short animated reels. It plans the shots with you, studies how a reference video
is cut, and checks your finished video for faults before you post it.

```
/anime-reel study how this video is cut: reference.mp4
/anime-reel check my animation: final.mp4
```

- **Study:** every shot and its length, camera moves, light, colours, flashes, the beat, and whether the cuts land on it.
- **Plan:** a shot list with one big moment. It waits for your yes before anything long is rendered.
- **Check:** lost frames, black frames, frozen parts, flicker, sudden jumps, and cuts you didn't plan.

## What it won't do

**It does not draw.** There is no animation engine and there are no characters in this repo. You bring the pictures, from
Blender, code, After Effects or an artist. If you want a finished anime from one line of text, this is not that tool.

It learns timing, camera and light from a reference. It won't copy its characters, story or artwork.

## Install

You need [Claude Code](https://claude.com/claude-code). It has been tested on a Mac only.

```bash
git clone https://github.com/Abhi1999-eng/anime-reel ~/.claude/skills/anime-reel
```

```bash
brew install ffmpeg uv
```

Open a new Claude Code chat and type `/anime-reel`.

The measuring script prints its results in Hinglish (`naapo` = measure, `tulna` = compare, `jaanch` = check). Claude explains
them in your language.

Built with Claude by Abhishek Chaubey, [Scaleqode](https://scaleqode.com). MIT licence.
